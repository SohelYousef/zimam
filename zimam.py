"""Compatibility entry point for the unified ZIMAM desktop."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parent/"zimam-v2"))
    from zimam_v2.display.window import main
    raise SystemExit(main())
