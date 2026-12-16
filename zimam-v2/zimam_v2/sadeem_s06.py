"""Train the five-class local S06 detector from a verified copy of S05."""
import argparse
import csv
import json
from pathlib import Path

from .sadeem_compare import read, write, sha
from .sadeem_scene import SCENE_SHA, S05_SHA
from .sadeem_s05 import PREVIOUS
from .sadeem_train import offline_yolo
from .sadeem_materials import NAMES, S06_SHA


def protect(work, full=False):
    for key, fingerprint in {**PREVIOUS, "S05": S05_SHA, "S05-scene": SCENE_SHA}.items():
        if sha(work / "backups" / (key + ".pt")) != fingerprint:
            raise ValueError("Invalid backup " + key)
    if full:
        for path, fingerprint in read(work / "previous.json").items():
            if sha(Path(path)) != fingerprint:
                raise ValueError("Changed prior file " + path)


def verify(root, *, classes=NAMES):
    manifest = root / "manifest.csv"
    config = read(root / "data.yaml")
    if config != dict(path=root.resolve().as_posix(), train="train/images", val="valid/images",
                      test="test/images", names=list(classes), nc=len(classes)):
        raise ValueError("Unexpected dataset config")
    with manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    images, sources, hashes, labels = set(), {}, set(), set()
    for row in rows:
        part, name = row["split"], row["name"]
        if part not in ("train", "test", "valid") or Path(name).name != name:
            raise ValueError("Invalid sample path")
        image = root / part / "images" / (name + ".jpg")
        label = root / part / "labels" / (name + ".txt")
        if sources.setdefault(row["source_id"], part) != part or row["sha256"] in hashes:
            raise ValueError("Source or frame overlap")
        if sha(image) != row["sha256"] or sha(label) != row["label_sha256"]:
            raise ValueError("Changed sample " + name)
        lines = label.read_text(encoding="ascii").splitlines()
        if len(lines) != int(row["boxes"]):
            raise ValueError("Wrong box count")
        for line in lines:
            index, *coords = line.split()
            x, y, w, h = map(float, coords)
            if int(index) not in range(len(classes)) or not (
                0 < w <= 1 and 0 < h <= 1 and w/2-1e-6 <= x <= 1-w/2+1e-6
                and h/2-1e-6 <= y <= 1-h/2+1e-6
            ):
                raise ValueError("Invalid annotation " + name)
        hashes.add(row["sha256"])
        images.add(image)
        labels.add(label)
    for kind, expected in [("images", images), ("labels", labels)]:
        if set(root.glob("*/" + kind + "/*")) != expected or not expected:
            raise ValueError("Sample inventory changed")
    return sha(manifest)


def seed_heads(model, initial):
    """Reuse shared weights exactly and seed all five class rows from Fire-Smoke."""
    import torch
    current = dict(model.named_parameters())
    if current.keys() != initial.keys():
        raise RuntimeError("Unexpected YOLO architecture")
    heads = []
    with torch.no_grad():
        for key, tensor in current.items():
            old = initial[key]
            if tensor.shape != old.shape:
                if not (".cv3." in key and old.shape[0] == 1 and
                        tensor.shape == (len(NAMES), *old.shape[1:])):
                    raise RuntimeError("Unexpected parameter mismatch " + key)
                old = old.expand_as(tensor)
                tensor.copy_(old)
                heads.append(key)
            if not torch.equal(tensor.detach().cpu(), old):
                raise RuntimeError("Parent weight not preserved " + key)
    if len(heads) != 6:
        raise RuntimeError("Expected three prediction scales")
    return heads


def fit(work, device, *, head_only=False):
    run = work / ("head" if head_only else "finetune")
    root = work / "data"
    if run.exists():
        raise FileExistsError(run)
    protect(work)
    digest = verify(root)
    parent = work / "backups/S05.pt"
    model = offline_yolo()(parent.resolve(), task="detect")
    if model.names != {0: "Fire-Smoke"}:
        raise ValueError("Unexpected S05 classes")
    initial = {k: t.detach().cpu().clone() for k, t in model.model.named_parameters()}

    def start(trainer):
        heads = seed_heads(trainer.model, initial)
        if trainer.ema is not None:
            seed_heads(trainer.ema.ema, initial)
        write(run / "initial.json", dict(parent=S05_SHA, checked=len(initial), expanded=heads))
        print("Verified S05 transfer", len(initial), heads, flush=True)
        initial.clear()

    model.add_callback("on_train_start", start)
    lr = .00032 if head_only else .00065
    model.train(data=str((root / "data.yaml").resolve()), project=str(work.resolve()),
                name=run.name, exist_ok=False, resume=False, device=device, workers=0,
                batch=4, imgsz=640, epochs=16 if head_only else 22, patience=12,
                freeze=22 if head_only else 10, optimizer="AdamW",
                lr0=lr, lrf=.08, warmup_epochs=1, warmup_bias_lr=lr,
                mosaic=.12 if head_only else .22, close_mosaic=5, scale=.22, translate=.07, fliplr=.5,
                seed=41, deterministic=True, amp=False, cache=False, plots=False,
                verbose=False, save=True)
    protect(work)
    if not (run / "initial.json").exists() or digest != verify(root):
        raise RuntimeError("Startup verification missing or dataset changed")
    result = dict(parent_sha256=S05_SHA, manifest_sha256=digest, classes=NAMES,
                  candidate_sha256=sha(run / "weights/best.pt"), conf=.35, iou=.5, size=640)
    write(run / "provenance.json", result)
    return result


def verify_finished(work):
    from .sadeem_regions import REGION_SHA
    protect(work, full=True)
    selected = work / "selected"
    info = read(selected / "provenance.json")
    selection = read(selected / "selection.json")
    chosen = selection["chosen"]
    if chosen not in ("head", "finetune") or selection["candidates"][chosen]["sha256"] != S06_SHA:
        raise ValueError("Selection mismatch")
    if (info["candidate_sha256"] != S06_SHA or info["parent_sha256"] != S05_SHA
            or tuple(info["classes"]) != NAMES or info["manifest_sha256"] != verify(work / "data")
            or sha(selected / "weights/best.pt") != S06_SHA
            or sha(work / chosen / "weights/best.pt") != S06_SHA):
        raise ValueError("Invalid S06 checkpoint or data")
    region = read(work / "regions/selection.json")
    if (region["manifest"] != info["manifest_sha256"] or region["sha256"] != REGION_SHA
            or sha(work / "regions/boxes.pt") != REGION_SHA):
        raise ValueError("Region experiment mismatch")
    return dict(**info, run=chosen, previous_files=len(read(work / "previous.json")),
                region_sha256=REGION_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--device", default="cpu", choices=("0", "cpu"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--head-only", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify_finished(args.work) if args.verify else fit(
        args.work, args.device, head_only=args.head_only)
    print(json.dumps(result, indent=2))
