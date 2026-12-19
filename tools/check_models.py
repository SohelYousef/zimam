"""Exercise the installed offline desktop pipelines on synthetic input."""
import os
from pathlib import Path
import sys


def main():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zimam-v2"))
    import numpy as np
    from zimam_v2.display.worker import Pipeline
    from zimam_v2.display.common import check_events, check_row
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for name, version in (("athar", "A02"), ("sadeem", "S13"), ("yamm", "Y11")):
        pipe = Pipeline(name, "auto")
        pipe.select_version(version)
        for t in (0., .2):
            rows, events = pipe.step(frame, t)
            for box in rows:
                check_row(box)
            check_events(events)
        check_events(pipe.finish())
        pipe.reset()
        print(name, version, pipe.device, "OK")
        del pipe


if __name__ == "__main__":
    main()
