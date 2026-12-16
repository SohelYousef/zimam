"""Install the public ZIMAM v2 model layout with SHA-256 verification. Python 3.11+."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "zimam-v2/.local/sadeem"
BACKBONE = "https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors"
DINO_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
V1 = {"yamm": "81712b51e2101ce8aa3d46f46ce18cc69a0be92ab80220c282e71e9b8ca03ea2",
      "sadeem": "7a2657b184899233a7158cf1b840868d19d2266ee6a6f9a79442fc3978f74c3f"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(source, target, expected):
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Different file at {target}. Preserve it and use a clean checkout.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "download"
        if source is None:
            print("Downloading DINOv2 Small from Hugging Face (88 MB)")
            with urllib.request.urlopen(BACKBONE, timeout=100) as response, tmp.open("wb") as dst:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Unexpected download location")
                shutil.copyfileobj(response, dst)
        else:
            shutil.copyfile(source, tmp)
        if digest(tmp) != expected:
            raise ValueError(f"Checksum mismatch for {target.name}")
        tmp.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dino", type=Path, help="Local copy of the exact DINOv2 Small model.safetensors")
    args = parser.parse_args()
    checks = json.loads((ROOT / "checkpoints/sha256.json").read_bytes())
    for name, value in checks.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.drive or relative.root:
            raise ValueError("Invalid checkpoint path")
        install(ROOT / "checkpoints" / relative, MODELS / relative, value)
    for model, value in V1.items():
        install(ROOT / f"{model}.pt", ROOT / "zimam/models" / f"{model}.pt", value)
    water = ROOT / "checkpoints/Y11"
    for name,value in json.loads((water / "sha256.json").read_bytes()).items():
        if Path(name).name != name or Path(name).suffix not in (".pt",".npz") or ":" in name or "\\" in name:
            raise ValueError("Invalid Y11 checkpoint")
        install(water / name, ROOT / "zimam/models" / name, value)
    install(args.dino, MODELS / "S12/selected/dino/model.safetensors", DINO_SHA)
    print("ZIMAM v2 | Sadeem S13, S12 and Yamm Y11 verified")


if __name__ == "__main__":
    main()
