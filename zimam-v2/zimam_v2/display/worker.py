"""Resident model process. Files send timed analysis, live sources also send pixels."""
import base64
import json
import math
import os
import sys
import time
from threading import Condition, Event, Thread

from .common import LEGACY, S12, Problem, compact, overlay, source

WIRE = getattr(sys.stdout, "buffer", None)


def send(kind, **values):
    msg = json.dumps(dict(type=kind, **values), allow_nan=False, separators=(",", ":"))
    WIRE.write(b"Z2 " + msg.encode() + b"\n")
    WIRE.flush()


class Pipeline:
    """Use the verified model loaders and the same per-sample steps as video.replay."""
    def __init__(self, module, device):
        from ..core import Policy, ReviewEngine
        from ..video import load_model
        from ..sadeem_s11 import select_device
        import torch
        torch.set_num_threads(3)
        self.device = select_device(device)
        self.module = module
        self.engine = ReviewEngine(module, "desktop", Policy(score=.20 if module == "yamm" else .35))
        if module == "sadeem":
            from ..sadeem_s08 import Fusion
            from ..sadeem_s09 import PlumeReplay
            from ..sadeem_s13 import Motion
            from ..sadeem_motion import Assisted
            bundle = S12 / "selected"
            self.model = load_model(module, bundle / "detector.pt", s07=True)
            fusion = Fusion(bundle, self.engine.policy, self.device)
            self.plumes = PlumeReplay(bundle, fusion, self.device)
            self.moving = Motion(bundle, self.engine, fusion, self.device)
            self.review13 = None
            self.assisted = Assisted(self.engine)
        else:
            self.model = load_model(module, LEGACY / "models/yamm.pt")

    def reset(self):
        """Keep verified networks, recreate every source-specific temporal state."""
        from ..core import ReviewEngine
        self.engine = ReviewEngine(self.module, "desktop", self.engine.policy)
        if self.module == "sadeem":
            from ..sadeem_s08 import Gate
            from ..sadeem_s11 import Camera, StableReview
            from ..sadeem_s12 import Recovery
            from ..sadeem_motion import Assisted
            self.plumes.fusion.gate = Gate(self.engine.policy)
            self.moving.camera = Camera()
            self.moving.review = StableReview(self.engine, self.moving.quality.cut)
            self.moving.recovery = Recovery(self.engine)
            self.moving.trace = None
            self.assisted = Assisted(self.engine)

    def select_version(self, version):
        if self.module == "sadeem":
            from ..sadeem_s13 import Review, Incidents
            self.moving.use_grid = version == "S13"
            if self.moving.use_grid and self.review13 is None:
                self.review13 = Review(S12.parent/"S13/regions.npz")
            if self.review13:
                self.review13.cases = Incidents()

    def step(self, frame, stamp):
        from ..video import predict
        from ..sadeem_materials import regions
        threshold = self.engine.policy.score
        if self.module == "yamm":
            det = predict(self.model, frame, threshold, device=self.device)
            return regions(det, threshold), self.engine.step(stamp, det)
        from ..sadeem_motion import WEAK, remap, crop
        full = predict(self.model, frame, min(WEAK, threshold), device=self.device)
        self.assisted.motion.update(frame, stamp)
        window = self.assisted.motion.window()
        detail = []
        if window is not None:
            tile, extent = crop(frame, window)
            detail = [remap(d, extent) for d in predict(self.model, tile, .23, device=self.device)]
        events, _, _, extra, _ = self.plumes.step(
            self.assisted, stamp, frame, full, detail, moving=self.moving)
        boxes = overlay(regions(full, threshold), extra, self.moving.trace["regions"])
        if getattr(self.moving,"use_grid",False):
            return self.review13.step(stamp,frame,self.moving,boxes,events)
        return boxes, events

    def finish(self):
        if self.module == "yamm":
            return self.engine.finish()
        return (self.moving.recovery.finish() + self.moving.review.finish()
                + self.assisted.finish())


def open_source(cv, kind, value):
    if kind == "rtsp":
        cap = cv.VideoCapture(value, cv.CAP_FFMPEG, [
            cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv.CAP_PROP_READ_TIMEOUT_MSEC, 7000])
    else:
        cap = cv.VideoCapture(value)
    if not cap.isOpened():
        cap.release()
        raise Problem("open")
    return cap


class Latest:
    """For live inputs avoid processing a growing queue of stale frames."""
    def __init__(self, cap):
        self.cv = Condition()
        self.frame = None
        self.done = False
        self.start = time.monotonic()
        self.cancel = Event()
        self.thread = Thread(target=self._read, args=(cap,), daemon=True)
        self.thread.start()

    def close(self):
        self.cancel.set()
        self.thread.join(1)
        if self.thread.is_alive():
            # Never keep a blocked capture thread or an open camera in an idle worker.
            os._exit(2)

    def _read(self, cap):
        count = 0
        try:
            while not self.cancel.is_set():
                ok, im = cap.read()
                if not ok:
                    break
                with self.cv:
                    self.frame = (count, time.monotonic() - self.start, im)
                    count += 1
                    self.cv.notify()
        finally:
            cap.release()
            with self.cv:
                self.done = True
                self.cv.notify()

    def take(self):
        with self.cv:
            self.cv.wait_for(lambda: self.frame is not None or self.done, 10)
            if self.done or self.frame is None:
                raise Problem("lost")
            frame, self.frame = self.frame, None
            return frame

    def samples(self):
        while True:
            yield (*self.take(), 0, 0., None)


def frames(cv, cap, module):
    rate = cap.get(cv.CAP_PROP_FPS)
    if not math.isfinite(rate) or not .67 <= rate <= 1000:
        raise Problem("fps")
    total = cap.get(cv.CAP_PROP_FRAME_COUNT)
    total = round(total) if math.isfinite(total) and total > 0 else 0
    stride = max(1, round(rate/3)) if module == "sadeem" else min(10, max(1, round(rate/3)))
    idx = 0
    while cap.grab():
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                raise Problem("broken")
            yield idx, idx/rate, frame, total, stride/rate, total/rate if total else None
        idx += 1
    if not idx or (total and idx < total):
        raise Problem("broken")


class Models:
    """One GPU/CPU placement per module, shared across sequential requests."""
    def __init__(self):
        self.loaded = {}

    def acquire(self, module, choice, version="S13"):
        from ..sadeem_s11 import select_device
        device = select_device(choice)
        current = self.loaded.get(module)
        if current is None or current.device != device:
            import numpy as np
            send("loading", module=module, device=device)
            current = Pipeline(module, device)
            # Exercise the lazy kernels before the first real frame.
            current.step(np.zeros((360, 640, 3), dtype=np.uint8), 0.)
            self.loaded[module] = current
        current.reset()
        current.select_version(version)
        return current


def command():
    line = sys.stdin.buffer.readline()
    return json.loads(line) if line else {"op": "exit"}


def live_image(cv, frame):
    h, w = frame.shape[:2]
    scale = min(1., 1600/w, 1000/h)
    if scale < 1:
        frame = cv.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv.INTER_AREA)
    ok, encoded = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise Problem("broken")
    return base64.b64encode(encoded).decode("ascii")


def capture(cv, config, pipe):
    kind = config["kind"]
    send("opening", device=pipe.device)
    cap = open_source(cv, kind, source(kind, config["source"]))
    feed = None
    try:
        if kind == "file":
            images = frames(cv, cap, pipe.module)
            rate = cap.get(cv.CAP_PROP_FPS)
        else:
            feed = Latest(cap)
            images = feed.samples()
        for idx, stamp, frame, total, interval, duration in images:
            started = time.monotonic()
            boxes, events = pipe.step(frame, stamp)
            payload = (dict(rate=rate, stride=round(interval*rate)) if feed is None else
                       dict(data=live_image(cv, frame)))
            send("frame", frame=idx, at=stamp, total=total, duration=duration,
                 shape=list(frame.shape[1::-1]), boxes=boxes, events=compact(events),
                 elapsed=time.monotonic()-started, **payload)
            # The GUI grants another sample only when there is room in its queue.
            action = command()["op"]
            if action != "next":
                return action, []
        return "done", compact(pipe.finish())
    finally:
        if feed is not None:
            feed.close()
        else:
            cap.release()


def error_code(ex, loading):
    if isinstance(ex, Problem):
        return str(ex)
    if isinstance(ex, ImportError):
        return "packages"
    if isinstance(ex, MemoryError):
        return "memory"
    msg = str(ex).lower()
    if "cuda" in msg or "cudnn" in msg:
        return "gpu"
    if "memory" in msg:
        return "memory"
    return "weights" if loading else "analysis"


def main():
    sys.stdout = sys.stderr
    os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
    os.environ["YOLO_VERBOSE"] = "False"
    models = Models()
    while True:
        cfg = command()
        op = cfg["op"]
        if op == "exit":
            return 0
        if op == "warmup":
            errors = {}
            for module in ("sadeem", "yamm"):
                try:
                    models.acquire(module, "auto")
                except Exception as ex:
                    errors[module] = error_code(ex, True)
            send("ready", errors=errors,
                 devices={k: p.device for k, p in models.loaded.items()})
        elif op == "run":
            loading = True
            try:
                source(cfg["kind"], cfg["source"])
                import cv2
                cv2.setNumThreads(2)
                pipe = models.acquire(cfg["module"], cfg["device"], cfg.get("version","S13"))
                loading = False
                result, events = capture(cv2, cfg, pipe)
                if result == "exit":
                    return 0
                send("stopped" if result == "stop" else "done", events=events)
            except Exception as ex:
                code = error_code(ex, loading)
                if not loading and code in ("analysis", "gpu", "memory"):
                    models.loaded.pop(cfg["module"], None)
                send("error", code=code)


if __name__ == "__main__":
    sys.exit(main())
