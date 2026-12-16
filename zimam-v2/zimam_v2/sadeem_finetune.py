"""S02: fine-tune an isolated v1 copy, using video-level splits and old examples."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from .sadeem_data import PARTS, export_csv, sha, verify
from .sadeem_train import offline_yolo
from .check_split import validate
from .video import WEIGHTS


def yolo_text(boxes):
    rows = []
    for box in boxes:
        x, y, r, b = box
        if not 0 <= x < r <= 100 or not 0 <= y < b <= 100:
            raise ValueError(f"Invalid xyxy percentages: {box}")
        rows.append(f"0 {(x+r)/200:.8f} {(y+b)/200:.8f} {(r-x)/100:.8f} {(b-y)/100:.8f}\n")
    return "".join(rows)


def check_sources(index, marks):
    if set(index) != set(marks) or len({v["sha256"] for v in index.values()}) != len(index):
        raise ValueError("Source mismatch or duplicate video")
    for key, meta in index.items():
        if marks[key]["split"] not in PARTS or not marks[key]["frames"]:
            raise ValueError("Unassigned source")
        for path in [meta["path"], *meta["copies"]]:
            if sha(Path(path)) != meta["sha256"]:
                raise ValueError(f"Video changed: {path}")


def prepare(work, archive):
    """Use visual annotations at 12 equally spaced bin centers per source."""
    import cv2
    import numpy as np

    old = verify(archive)
    index = json.loads((work/"sources.json").read_text(encoding="utf-8"))
    marks = json.loads((work/"annotations.json").read_text(encoding="utf-8"))
    check_sources(index, marks)
    root = work / "data"
    root.mkdir()
    for part in PARTS:
        for folder in ("images", "labels"):
            (root / part / folder).mkdir(parents=True)
    rows, features = [], []

    def add(part, source, name, image, text, original, frame):
        folder = root / part
        target = folder / "images" / (name + ".jpg")
        label = folder / "labels" / (name + ".txt")
        with label.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(text)
        shutil.copyfile(image, target)
        rows.append(dict(split=part, source_id=source, sha256=sha(target), name=name,
                         label_sha256=sha(label), boxes=len(text.splitlines()),
                         original=original, frame=frame))
        decoded = cv2.imdecode(np.frombuffer(target.read_bytes(), dtype=np.uint8), 0)
        a = cv2.resize(decoded, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
        features.append((a-a.mean()) / (a.std()+1e-8))

    for source, entry in marks.items():
        n = index[source]["frames"]
        for i, boxes in entry["frames"].items():
            if not 0 <= int(i) < 12:
                raise ValueError("Invalid sample")
            name = f"{source}_{int(i):02d}"
            image = work / "frames" / source / (name + ".jpg")
            frame = int((int(i)+0.5) * n / 12)
            add(entry["split"], source, name, image, yolo_text(boxes), index[source]["path"], frame)
    fresh = len(rows)
    # S01's verified training manifest orders triplets by estimated impulse noise.
    # Reuse the cleanest image in each group with its v1 label, never S01 weights.
    with (archive/"manifest.csv").open(encoding="utf-8", newline="") as stream:
        legacy = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    if len(legacy) != 186:
        raise ValueError("Expected the S01 archive manifest")
    for i in range(0, len(legacy), 3):
        group = legacy[i:i+3]
        if len({(r["original"].partition(".rf.")[0], r["boxes"]) for r in group}) != 1:
            raise ValueError("Unexpected legacy group order")
        row = group[0]
        old_name = row["name"]
        add("train", "old-" + row["source_id"], "old_" + old_name,
            archive/"train/images"/(old_name+".jpg"),
            (archive/"train/labels"/(old_name+".txt")).read_text(encoding="ascii"),
            row["original"], "")
    counts = validate(rows)
    nearest = 0
    for i, x in enumerate(features):
        for j, y in enumerate(features[:i]):
            if rows[i]["split"] != rows[j]["split"]:
                nearest = max(nearest, (x*y).mean(), (x*y[:, ::-1]).mean())
    if nearest >= .985:
        raise ValueError("Potential cross-partition duplicate, inspect visually")
    export_csv(root/"manifest.csv", rows)
    meta = dict(manifest_sha256=sha(root/"manifest.csv"), samples=fresh, replay=len(rows)-fresh,
                annotations_sha256=sha(work/"annotations.json"), sources_sha256=sha(work/"sources.json"),
                legacy_manifest=old["manifest_sha256"], max_cross_correlation=float(nearest))
    for part in PARTS:
        records = [r for r in rows if r["split"] == part]
        meta[part] = dict(images=counts[part], boxes=sum(r["boxes"] for r in records),
                          positive=sum(r["boxes"] > 0 for r in records),
                          videos=[k for k, entry in marks.items() if entry["split"] == part])
    spec = dict(path=root.resolve().as_posix(), train="train/images", val="valid/images",
                test="test/images", names=["Fire-Smoke"], nc=1)
    (root/"data.yaml").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (root/"summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return verify(root)


def fit(work, device):
    return train_from_copy(work, device, work / "original-sadeem-v1.pt", WEIGHTS["sadeem"])


def train_from_copy(work, device, backup, expected_sha, *, epochs=24, lr=0.00015):
    """Keep the source checkpoint immutable and check initialization before updates."""
    root, run = work / "data", work / "finetune"
    if run.exists():
        raise FileExistsError("This experiment already has a training run")
    meta = verify(root)
    if sha(backup) != expected_sha:
        raise ValueError("Require an exact copy of the parent weight")
    model = offline_yolo()(backup.resolve(), task="detect")
    if model.names != {0: "Fire-Smoke"}:
        raise ValueError("Unexpected model class")
    # Reject a reset head or a fresh model before the very first optimizer step.
    import torch
    initial = {k: t.detach().cpu().clone() for k, t in model.model.named_parameters()}

    def check_start(trainer):
        current = dict(trainer.model.named_parameters())
        if initial.keys() != current.keys() or any(
                not torch.equal(current[k].detach().cpu(), val) for k, val in initial.items()):
            raise RuntimeError("Initial parameters differ from the original checkpoint")
        print(f"Verified {len(initial)} original parameter tensors including detection head", flush=True)
        (run/"initial.json").write_text(json.dumps({"sha256":sha(backup), "parameters_checked":len(initial)}))
        initial.clear()

    model.add_callback("on_train_start", check_start)
    model.train(data=str((root/"data.yaml").resolve()), project=str(work.resolve()), name=run.name,
                exist_ok=False, resume=False, device=device, workers=0, batch=4, imgsz=640,
                epochs=epochs, patience=9, freeze=10, optimizer="AdamW", lr0=lr, lrf=0.1,
                warmup_epochs=1, warmup_bias_lr=lr, mosaic=0.10, close_mosaic=5,
                scale=0.15, translate=0.04, fliplr=0.5, seed=23, deterministic=True,
                amp=False, cache=False, plots=False, verbose=False, save=True)
    if sha(backup) != expected_sha or not (run/"initial.json").is_file():
        raise RuntimeError("Checkpoint verification failed")
    record = dict(parent_sha256=sha(backup), manifest_sha256=meta["manifest_sha256"],
                  candidate_sha256=sha(run/"weights/best.pt"), class_name="Fire-Smoke",
                  primary_confidence=0.35, primary_iou=0.5, image_size=640)
    (run/"provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--archive", type=Path, default=Path(".local/sadeem/pilot01"))
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    args = parser.parse_args()
    result = prepare(args.work, args.archive) if args.action == "prepare" else fit(args.work, args.device)
    print(json.dumps(result, indent=2))
