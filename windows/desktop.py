"""Private Windows application entry point and offline smoke tests."""
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", HF_HUB_OFFLINE="1",
                  OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3",
                  YOLO_CONFIG_DIR=str(ROOT / "user" / "yolo"), MPLCONFIGDIR=str(ROOT / "user" / "plots"))
(ROOT / "user" / "yolo").mkdir(parents=True, exist_ok=True)
os.chdir(ROOT / "app")
if not sys.flags.isolated or not all(Path(i).resolve().is_relative_to(ROOT) for i in sys.path):
    raise RuntimeError("The private runtime path has changed.")


def check():
    from importlib.metadata import version
    import torch  # Load its native libraries before Qt on Windows.
    import cv2
    from pymavlink import mavutil
    from zimam_v2.display import window, i18n
    if torch.version.cuda is not None or len(i18n.LANGUAGES) != 7:
        raise RuntimeError("Unexpected configuration")
    for line in (ROOT / "packages.tsv").read_text("ascii").splitlines():
        kind, name, *_, url = line.split("\t")
        if kind == "wheel" and version(name) != url.split("/")[-1].split("-")[1]:
            raise RuntimeError("Package version mismatch for " + name)
    print("CPU", sys.version.split()[0], torch.__version__, cv2.__version__, flush=True)
    runpy.run_path(str(ROOT / "app" / "tools" / "check_models.py"), run_name="__main__")


def gui_test():
    from PyQt5.QtCore import QTimer
    from zimam_v2.display import window
    app = window.QApplication([])
    app.setApplicationName("ZIMAM-setup-test")
    w = window.Window(initial_module="athar")
    w.show()
    w.sound.setChecked(False)
    started = time.monotonic()
    def finish(devices, errors):
        print(json.dumps({"devices": devices, "errors": errors,
                          "seconds": round(time.monotonic() - started, 2),
                          "pid": int(w.runtime.proc.processId())}), flush=True)
        ok = not errors and set(devices) == {"athar", "yamm", "sadeem"}
        w.close()
        app.exit(0 if ok else 1)
    w.runtime.prepared.connect(finish)
    QTimer.singleShot(210000, lambda: app.exit(2))
    w.prepare()
    sys.exit(app.exec_())


def launch():
    import ctypes
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ZIMAM.Desktop")
    from zimam_v2.display import window
    sys.exit(window.main())


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--test-window"]:
        gui_test()
    else:
        try:
            launch()
        except Exception as exc:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                0, "ZIMAM could not start. Run setup again.\n" + type(exc).__name__, "ZIMAM", 16)
            sys.exit(1)
