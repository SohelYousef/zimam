"""Bounded local playback on a monotonic clock, synchronized to analysis samples."""
from collections import deque
from queue import Queue, Empty, Full
from threading import Event, Thread
import math
import time

from PyQt5.QtCore import Qt, QObject, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap


def decode(path, output, cancelled):
    """A separate local reader keeps decoding off both Qt and the inference loop."""
    def push(item):
        while not cancelled.is_set():
            try:
                output.put(item, timeout=.1)
                return True
            except Full:
                continue
        return False

    cap = None
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            push("open")
            return
        index = 0
        while not cancelled.is_set():
            ok, frame = cap.read()
            if not ok:
                push("end" if index else "broken")
                return
            h, w = frame.shape[:2]
            scale = min(1., 1600/w, 1000/h)
            if scale < 1:
                frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                                   interpolation=cv2.INTER_LINEAR)
            # QImage.copy owns its buffer even after OpenCV releases the array.
            image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                           QImage.Format_BGR888).copy()
            if image.isNull() or not push((index, image)):
                return
            index += 1
    except ImportError:
        push("packages")
    except Exception:
        push("broken")
    finally:
        if cap is not None:
            cap.release()


class Playback(QObject):
    sample = pyqtSignal(dict, QPixmap)
    picture = pyqtSignal(int, float, QPixmap)
    space = pyqtSignal()
    failed = pyqtSignal(str)
    finished = pyqtSignal()
    capacity = 3

    def __init__(self, parent):
        super().__init__(parent)
        self.images = Queue(maxsize=7)
        self.stop_event = Event()
        self.samples = deque()
        self.rate = self.stride = self.total = None
        self.next_index = 0
        self.next_sample = 0
        self.paused = self.complete = False
        self.deadline = self.clock_start = None
        self.speed = 1.
        self.display_fps = 0.
        self.count = 0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.tick)

    def start(self, path):
        Thread(target=decode, args=(path, self.images, self.stop_event), daemon=True).start()

    def add(self, item):
        rate, stride = item["rate"], item["stride"]
        if (not .67 <= rate <= 1000 or not isinstance(stride, int) or stride < 1
                or item["frame"] != self.next_sample or len(self.samples) >= self.capacity
                or abs(item["at"] - item["frame"]/rate) > .0001):
            raise ValueError("Inconsistent sample clock")
        if self.rate is None:
            self.rate, self.stride, self.total = rate, stride, item["total"]
        elif (rate, stride, item["total"]) != (self.rate, self.stride, self.total):
            raise ValueError("Source changed during playback")
        self.next_sample += stride
        self.samples.append(item)
        if not self.timer.isActive() and not self.paused:
            self.timer.start(0)

    def set_speed(self, speed):
        if speed not in (1,1.5,2,4):
            raise ValueError("Invalid playback rate")
        self.speed = speed
        self.deadline = self.clock_start = None
        self.count = 0

    def pause(self, value):
        self.paused = value
        self.timer.stop()
        self.deadline = self.clock_start = None
        self.count = 0
        if not value and self.rate:
            self.timer.start(0)

    def close(self):
        self.stop_event.set()
        self.timer.stop()
        self.samples.clear()

    def tick(self):
        if self.paused or self.stop_event.is_set():
            return
        boundary = self.next_index % self.stride == 0
        # Do not let the picture pass an unanalysed sample or show future events.
        if boundary and not self.samples and not self.complete:
            self.timer.start(5)
            return
        try:
            item = self.images.get_nowait()
        except Empty:
            self.timer.start(5)
            return
        if isinstance(item, str):
            if item != "end":
                self.failed.emit(item)
            elif self.samples or (self.total and self.next_index < self.total):
                self.failed.emit("broken")
            elif self.complete:
                self.finished.emit()
            else:
                self.eof = True
            return
        idx, image = item
        if idx != self.next_index or (boundary and not self.samples):
            self.failed.emit("broken")
            return
        now = time.monotonic()
        if self.deadline is None or now-self.deadline > .12:
            self.deadline = now
        if self.clock_start is None:
            self.clock_start = now
        if now-self.clock_start >= 1:
            self.display_fps = self.count/(now-self.clock_start)
            self.clock_start, self.count = now, 0
        self.count += 1
        self.next_index += 1
        self.deadline += 1/(self.rate*self.speed)
        pix = QPixmap.fromImage(image)
        if boundary:
            data = self.samples.popleft()
            self.space.emit()
            self.sample.emit(data, pix)
        else:
            self.picture.emit(idx, idx/self.rate, pix)
        if not self.paused and not self.stop_event.is_set():
            self.timer.start(max(0, math.ceil((self.deadline-time.monotonic())*1000)))

    def end(self):
        self.complete = True
        if getattr(self, "eof", False):
            self.finished.emit()
