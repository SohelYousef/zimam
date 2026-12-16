"""Independent S06 and S07 boxes with a separate path for fire review."""
from .core import Detection

NAMES = ("smoke", "fog", "steam", "dust", "flame")
S07_NAMES = (*NAMES, "cloud")
S07_SHA = "b6b94ffb77467bc40740d8b011b756b20467b13d04411da6d2810cc23a69f5a0"
S06_SHA = "17a63ac2902395a068c32501afc3c47eebd9c4fe79885ed96180dc4ff721cd5b"


def fire_candidates(detections):
    """A fog box must never veto a separate plume in the same frame."""
    return [Detection("Fire-Smoke", d.score, d.box)
            for d in detections if d.label in ("smoke", "flame")]


def regions(detections, threshold):
    return [dict(label=d.label, score=d.score, box_xyxy=list(d.box))
            for d in detections if d.score >= threshold]
