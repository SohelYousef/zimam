"""Pure per-stream review logic. No camera, flight, GUI or ML dependencies."""
from dataclasses import dataclass
from math import isfinite
import re
from uuid import uuid4

LABELS = {
    "sadeem": ("Fire-Smoke",),
    "yamm": ("Boat", "Person drowning", "Person in water", "Person out of water"),
}
SIGNALS = {"sadeem": "Fire-Smoke", "yamm": "Person drowning"}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box   # normalized x1, y1, x2, y2

    def __post_init__(self):
        x1, y1, x2, y2 = self.box
        if not (0 <= self.score <= 1 and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Invalid score or normalized bounding box")


@dataclass(frozen=True)
class Policy:
    # Illustrative replay parameters only, pending independent calibration.
    score: float = 0.35
    hits: int = 3
    overlap: float = 0.20
    max_gap_s: float = 1.5
    forget_s: float = 2.0

    def __post_init__(self):
        if not (0 < self.score <= 1 and 0 < self.overlap <= 1):
            raise ValueError("Thresholds must be in (0, 1]")
        if type(self.hits) is not int or self.hits < 1:
            raise ValueError("hits must be a positive integer")
        if not 0 < self.max_gap_s <= self.forget_s < float("inf"):
            raise ValueError("Invalid time limits")


def iou(a: Box, b: Box) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    common = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return common / (area_a + area_b - common)


@dataclass
class _Track:
    number: int
    first: float
    last: float
    detection: Detection
    count: int = 1


class ReviewEngine:
    """One instance per source and model. All times are seconds in the source."""

    def __init__(self, module: str, source: str, policy: Policy = Policy()):
        if module not in SIGNALS:
            raise ValueError("Unsupported module")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", source):
            raise ValueError("Provide a short source ID without paths or credentials")
        self.module, self.source, self.policy = module, source, policy
        self.session = uuid4().hex
        self._tracks: list[_Track] = []
        self._number = 0
        self._time = None
        self._closed = False

    def _event(self, track, kind):
        return {
            "event": kind, "case_id": f"{self.session}-{track.number}",
            "source": self.source, "module": self.module, "label": track.detection.label,
            "time_s": round(self._time, 4), "first_seen_s": round(track.first, 4),
            "last_seen_s": round(track.last, 4), "score": round(track.detection.score, 5),
            "box_xyxy": [round(v, 6) for v in track.detection.box],
        }

    def step(self, time_s: float, detections: list[Detection]) -> list[dict]:
        if self._closed:
            raise RuntimeError("Source already closed")
        if not isfinite(time_s) or time_s < 0 or (self._time is not None and time_s <= self._time):
            raise ValueError("Frame timestamps must be finite, non-negative and increasing")
        if any(d.label not in LABELS[self.module] for d in detections):
            raise ValueError("Unexpected class for this model")
        p = self.policy
        gap = self._time is not None and time_s - self._time > p.max_gap_s
        self._time = time_s
        events, available = [], []
        for tr in self._tracks:
            if gap or time_s - tr.last > p.forget_s:
                if tr.count >= p.hits:
                    events.append(self._event(tr, "source_gap" if gap else "evidence_lost"))
            else:
                available.append(tr)

        # One detection may update at most one track, once per sampled frame.
        current = []
        candidates = (d for d in detections if d.label == SIGNALS[self.module] and d.score >= p.score)
        for det in sorted(candidates, key=lambda d: d.score, reverse=True):
            best = max(available, key=lambda t: iou(t.detection.box, det.box), default=None)
            if best is not None and iou(best.detection.box, det.box) >= p.overlap:
                available.remove(best)
                best.last = time_s
                best.detection = det
                best.count += 1
            else:
                self._number += 1
                best = _Track(self._number, time_s, time_s, det)
            current.append(best)
            if best.count == p.hits:
                events.append(self._event(best, "review_requested"))

        # A missed sample resets tentative tracks. Open cases tolerate brief misses.
        self._tracks = current + [tr for tr in available if tr.count >= p.hits]
        return events

    def finish(self, *, failed=False) -> list[dict]:
        """End observation without inferring safety or acknowledging any incident."""
        kind = "source_error" if failed else "source_ended"
        events = [self._event(t, kind) for t in self._tracks if t.count >= self.policy.hits]
        self._tracks.clear()
        self._closed = True
        return events
