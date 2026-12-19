"""Asynchronous, cancellable desktop session with bounded IPC."""
import base64
from .playback import Playback
import json
from pathlib import Path
import sys
import math

from PyQt5.QtCore import QProcess, QProcessEnvironment, QTimer, QObject, pyqtSignal
from PyQt5.QtGui import QPixmap

from .common import BASE, CACHE, EXAMPLES, digest, check_sample, check_events, ERRORS


def interpreter():
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").is_file():
        return str(exe.with_name("python.exe"))
    return str(exe)


def example(module, version="S12"):
    """Use only the self-contained cache for the authenticated example file."""
    path = CACHE / ("s13" if module=="sadeem" and version=="S13" else module)
    try:
        with (path / "preview.json").open("rb") as fp:
            raw = fp.read(8_388_609)
        if len(raw) > 8_388_608:
            return []
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            return []
        if module=="athar" and doc.get("version")!="A02":
            return []
        if module=="yamm" and doc.get("version")!="Y11":
            return []
        if module=="sadeem" and doc.get("version","S12")!=version:
            return []
        if (doc["module"] != module or not isinstance(doc["samples"], list)
                or not 2 <= len(doc["samples"]) <= 60 or digest(EXAMPLES[module]) != doc["sha"]):
            return []
        rows = []
        for i, sample in enumerate(doc["samples"]):
            file = path / f"{i}.jpg"
            check_sample(sample)
            if rows and not 0 < sample["at"]-rows[-1][0]["at"] <= 10:
                return []
            if file.stat().st_size > 16_777_216 or digest(file) != sample["preview_sha"]:
                return []
            im = QPixmap(str(file))
            if im.isNull() or [im.width(), im.height()] != sample["shape"]:
                return []
            rows.append((sample, im))
        return rows
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError, AttributeError):
        return []


class Session(QObject):
    loading = pyqtSignal(str)
    prepared = pyqtSignal(dict, dict)
    picture = pyqtSignal(int, float, QPixmap)
    status = pyqtSignal(str)
    frame = pyqtSignal(dict, QPixmap)
    done = pyqtSignal(str, list)

    def __init__(self, parent):
        super().__init__(parent)
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(BASE))
        env = QProcessEnvironment.systemEnvironment()
        for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
            env.insert(key, "3")
        env.insert("PYTHONUTF8","1")
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT"):
            env.remove(key)
        env.insert("PYTHONNOUSERSITE","1")
        self.proc.setProcessEnvironment(env)
        self.proc.setStandardErrorFile(QProcess.nullDevice())
        self.proc.readyReadStandardOutput.connect(self.read)
        self.proc.finished.connect(self.exited)
        self.proc.errorOccurred.connect(self.error)
        self.watch = QTimer(self)
        self.watch.setSingleShot(True)
        self.watch.timeout.connect(lambda: self.stop("timeout"))
        self.paused = self.waiting = self.sent = False
        self.warming = self.closing = False
        self.stopping = None
        self.player = None
        self.end_events = []

    def write(self, op, **config):
        packet = json.dumps(dict(op=op, **config)).encode("utf-8")
        self.proc.write(packet+b"\n")

    def begin(self, warming):
        self.sent = self.paused = self.waiting = False
        self.stopping = None
        self.warming = warming
        self.end_events = []
        self.watch.start(120000)
        if self.proc.state() == QProcess.NotRunning:
            self.proc.start(interpreter(), ["-B","-u","-m","zimam_v2.display.worker"])

    def warmup(self):
        self.begin(True)
        self.write("warmup")

    def launch(self, config):
        self.begin(False)
        if config["kind"] == "file":
            self.player = Playback(self)
            self.player.sample.connect(self.display)
            self.player.picture.connect(self.picture)
            self.player.space.connect(self.advance)
            self.player.failed.connect(self.stop)
            self.player.finished.connect(lambda: self.finish("done"))
            self.player.start(config["source"])
        self.write("run", **config)

    def pause(self, value):
        if not self.player or self.stopping:
            return
        self.paused = value
        self.player.pause(value)
        if value:
            self.watch.stop()
        else:
            self.watch.start(30000)
            self.advance()

    def advance(self):
        if not self.waiting or self.paused or self.stopping or self.sent:
            return
        if self.player and len(self.player.samples) >= self.player.capacity:
            return
        self.waiting = False
        self.write("next")

    def display(self, data, image):
        if not self.stopping and not self.sent:
            self.watch.start(30000)
            self.frame.emit(data, image)

    def receive(self, obj):
        kind = obj["type"]
        if self.stopping:
            if kind in ("done", "stopped", "error", "ready"):
                self.finish(self.stopping)
            return
        if kind == "loading":
            self.watch.start(120000)
            self.loading.emit(obj["module"])
        elif kind == "ready" and self.warming:
            self.watch.stop()
            self.warming = False
            self.sent = True
            self.prepared.emit(obj["devices"], obj["errors"])
        elif kind == "opening":
            self.watch.start(45000)
            self.status.emit(obj["device"])
        elif kind == "frame":
            check_sample(obj)
            if (not isinstance(obj["total"], int) or obj["total"] < 0
                    or not math.isfinite(obj["elapsed"]) or obj["elapsed"] < 0
                    or (obj["duration"] is not None and not math.isfinite(obj["duration"]))):
                raise ValueError()
            self.waiting = True
            if self.player:
                self.player.add(obj)
            else:
                image = QPixmap()
                data = base64.b64decode(obj.pop("data"), validate=True)
                if not image.loadFromData(data, "JPG"):
                    raise ValueError()
                self.display(obj, image)
            self.advance()
        elif kind == "done":
            self.end_events = check_events(obj["events"])
            if self.player:
                self.player.end()
            else:
                self.finish("done")
        elif kind == "error" and obj["code"] in ERRORS:
            self.finish(obj["code"])
        else:
            raise ValueError()

    def read(self):
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine())
            if not line.startswith(b"Z2 ") or self.sent or self.closing:
                continue
            try:
                self.receive(json.loads(line[3:]))
            except (TypeError, KeyError, ValueError, OverflowError):
                self.stop("format")
        if self.proc.bytesAvailable() > 10_000_000:
            self.stop("format")

    def error(self, code):
        if code == QProcess.FailedToStart:
            self.finish("viewer")

    def stop(self, reason="stopped"):
        if self.sent:
            return
        if self.player:
            self.player.close()
        if self.proc.state() == QProcess.NotRunning or (self.player and self.player.complete):
            self.finish(reason)
        elif self.stopping or self.warming or reason in ("timeout", "format"):
            self.stopping = self.stopping or reason
            self.proc.kill()
        else:
            self.stopping = reason
            self.write("stop")
            self.watch.start(3500)

    def exited(self, *_):
        self.read()
        if not self.closing:
            self.finish(self.stopping or "analysis")

    def finish(self, status):
        if self.sent or self.closing:
            return
        self.watch.stop()
        self.sent = True
        if self.player:
            self.player.close()
            self.player.deleteLater()
            self.player = None
        if self.warming:
            self.warming = False
            self.prepared.emit({}, dict(sadeem=status, yamm=status, athar=status))
        else:
            self.done.emit(status, self.end_events if status == "done" else [])

    def shutdown(self):
        self.closing = True
        self.watch.stop()
        if self.player:
            self.player.close()
        if self.proc.state() != QProcess.NotRunning:
            self.write("exit")
            if not self.proc.waitForFinished(600):
                self.proc.kill()
                self.proc.waitForFinished(2000)
