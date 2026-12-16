"""Launch the updated ZIMAM console from Windows Explorer."""
import sys
from pathlib import Path

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "zimam-v2"
    sys.path.insert(0, str(base))
    sys.dont_write_bytecode = True
    try:
        from zimam_v2.display.window import main
        raise SystemExit(main())
    except Exception as error:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            0, "تعذّر فتح زمام. تأكد من تثبيت متطلبات الواجهة في بيئة بايثون.\n"
               "zimam-v2 / requirements-display.txt\n" + type(error).__name__,
            "ZIMAM", 16)
