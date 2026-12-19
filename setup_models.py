"""Install the public ZIMAM v2 model layout with SHA-256 verification. Python 3.11+."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import re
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


MANIFESTS = {
    "": "8b6c0ea6d31cdf84c2e97b7753a3c31caae8bf540f3f4fffbbf98396e5b1eb6f",
    "Y11": "7a4c34c16f142d797f50da740ad99e02e1af577db5ac3f9c18514f643c947625",
    "Athar": "734eb9fbef564d568a3aa27f37d46b3097da1f185d0ec767a9a993d8ade4ea89",
}
DINO_BYTES = 88_249_960


def manifest(group):
    path = ROOT / "checkpoints" / group / "sha256.json"
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Oversized model manifest")
    checks = json.loads(raw)
    canonical = json.dumps(checks, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != MANIFESTS[group]:
        raise ValueError("Unexpected checkpoint list. Use a clean release.")
    for name in checks:
        if not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+[.](?:pt|npz)", name):
            raise ValueError("Invalid checkpoint path")
    return checks


def download(response, dst):
    if not response.geturl().startswith("https://"):
        raise ValueError("Unexpected download location")
    remaining = DINO_BYTES
    while remaining:
        data = response.read(min(remaining, 1024 * 1024))
        if not data:
            raise ValueError("Truncated model download")
        dst.write(data)
        remaining -= len(data)
    if response.read(1):
        raise ValueError("Oversized model download")


def install(source, target, expected):
    if target.resolve() != target.absolute():
        raise ValueError("Use a clean install directory without redirected model paths")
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
                download(response, dst)
        else:
            shutil.copyfile(source, tmp)
        if digest(tmp) != expected:
            raise ValueError(f"Checksum mismatch for {target.name}")
        tmp.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dino", type=Path, help="Local copy of the exact DINOv2 Small model.safetensors")
    args = parser.parse_args()
    manifests = {group: manifest(group) for group in MANIFESTS}
    checks = manifests[""]
    for name, value in checks.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.drive or relative.root:
            raise ValueError("Invalid checkpoint path")
        install(ROOT / "checkpoints" / relative, MODELS / relative, value)
    for model, value in V1.items():
        install(ROOT / f"{model}.pt", ROOT / "zimam/models" / f"{model}.pt", value)
    for group in ("Y11", "Athar"):
        for name, value in manifests[group].items():
            install(ROOT / "checkpoints" / group / name, ROOT / "zimam/models" / name, value)
    install(args.dino, MODELS / "S12/selected/dino/model.safetensors", DINO_SHA)
    print("ZIMAM v2 | Sadeem S13, S12, Yamm Y11 and Athar A02 + A01 verified")


if __name__ == "__main__":
    main()
