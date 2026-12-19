"""Install the locked desktop in a new private staging directory. Standard library only."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
CACHE = Path(sys.argv[1])
LIB = ROOT / "rt" / "Lib" / "site-packages"
APP = ROOT / "app"
entries = [line.split("\t") for line in (ROOT / "packages.tsv").read_text("ascii").splitlines()]


def unpack(pkg, is_wheel):
    total = 0
    with zipfile.ZipFile(pkg) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            total += item.file_size
            if total > 1_500_000_000:
                raise ValueError("Unexpected extraction size")
            path = PurePosixPath(item.filename)
            if path.is_absolute() or any(p in (".", "..") or ":" in p or "\\" in p or
                                         p.endswith((" ", ".")) for p in path.parts):
                raise ValueError("Invalid archive entry")
            if is_wheel:
                base = LIB
                if path.parts[0].endswith(".data"):
                    category = path.parts[1]
                    if category in ("scripts", "headers"):
                        continue
                    if category == "data":
                        base = ROOT / "rt"
                    elif category not in ("purelib", "platlib"):
                        raise ValueError("Unknown wheel layout")
                    path = PurePosixPath(*path.parts[2:])
            else:
                base = APP
                path = path.relative_to("ZIMAM-2.2.0")
            dest = base / path
            if not dest.resolve().is_relative_to(base):
                raise ValueError("Unsafe destination")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


def stage():
    if not sys.flags.isolated or Path(sys.prefix).resolve() != ROOT / "rt":
        raise RuntimeError("Private runtime is required")
    LIB.mkdir(parents=True)
    for i, (kind, name, size, sha, url) in enumerate(entries):
        if kind in ("runtime", "vcredist"):
            continue
        print("PACK", i, name, flush=True)
        pkg = CACHE / sha
        with pkg.open("rb") as f:
            if os.fstat(f.fileno()).st_size != int(size) or hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Bad digest for " + name)
            if kind == "weights":
                dino = pkg
            elif kind in ("desktop", "wheel"):
                unpack(f, kind == "wheel")
            else:
                raise ValueError("Unknown package")
    # Keep the runtime independent of global Python, user site and the current directory.
    (ROOT / "rt" / "python313._pth").write_text(
        "python313.zip\n.\nLib/site-packages\n../app/zimam-v2\n", "ascii")
    print("MODELS", flush=True)
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "setup_models.py",
                    "--dino", str(dino)], cwd=APP, check=True)
    print("TEST", flush=True)
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "desktop.py"), "--check"],
                   cwd=APP, check=True)


if __name__ == "__main__":
    stage()
