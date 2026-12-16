"""Prepare the original SADEEM Roboflow v3 snapshot for a clean pilot."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

from .check_split import validate

# Decisions from inspection of this export only, not rules for new footage.
HOLD = {
    "IMG_4429_webp": "uncertain haze over houses",
    "1-4-_webp": "uncertain white plume over trees",
    "-2026-01-31-011105_png": "uncertain glow and haze",
    "25711_803011_webp": "near duplicate of 25711_jpg",
}
VIDEO = re.compile(r"(evoDJI_\d+)_frame(\d+)_jpg")
PARTS = ("train", "valid", "test")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def as_boxes(text):
    """Convert class 0 polygons to tight YOLO boxes. Retain existing boxes."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        label, *raw = line.split()
        xy = list(map(float, raw))
        if label != "0" or len(xy) < 4 or len(xy) % 2 or not all(0 <= x <= 1 for x in xy):
            raise ValueError(f"Invalid annotation on line {number}")
        if len(xy) == 4:
            x, y, w, h = xy
        else:
            xs, ys = xy[::2], xy[1::2]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            x, y = min(xs) + w / 2, min(ys) + h / 2
        if min(w, h) <= 0 or min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < -1e-6:
            raise ValueError(f"Invalid box on line {number}")
        rows.append(f"0 {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n")
    return "".join(rows)


def source_id(stem):
    """Conservatively keep apparent photo series and all video frames together."""
    if VIDEO.fullmatch(stem):
        return "evoDJI-series"
    for prefix in ("-2026-01-31-", "1-", "112", "516", "25711", "gettyimages-129940",
                   "drone-footage-kilpatrick-", "maxresdefault", "-_"):
        if stem.startswith(prefix):
            return f"series-{prefix}"
    return stem


def partition(groups):
    # A fixed reproducible order independent of model scores. Single-scene
    # holdouts keep evaluation from over-counting correlated frames.
    decisions = {key: "train" for key in groups}
    for positive, count in ((False, 4), (True, 8)):
        singles = [k for k, entries in groups.items() if len(entries) == 1
                   and bool(entries[0][1]) == positive and k != "evoDJI-series"]
        singles.sort(key=lambda k: hashlib.sha256(("sadeem-pilot-1/" + k).encode()).digest())
        if len(singles) < count * 2 + 1:
            raise ValueError("Insufficient independent candidate sources")
        for i, key in enumerate(singles[:count * 2]):
            decisions[key] = ("valid", "test")[i % 2]
    return decisions


def subset(frames, limit):
    ordered = sorted(frames)
    if len(ordered) <= limit:
        return set(ordered)
    return {ordered[round(i * (len(ordered)-1) / (limit-1))] for i in range(limit)}


def export_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(source, out):
    import cv2
    import numpy as np

    if out.exists():
        raise FileExistsError("Choose a fresh output directory")
    images = sorted((source / "images").glob("*.jpg"))
    if len(images) != 585 or {f.stem for f in images} != {f.stem for f in (source/"labels").glob("*.txt")}:
        raise ValueError("Expected the original 585 paired v3 images and labels")
    items, video_frames = defaultdict(list), defaultdict(set)
    for path in images:
        stem, sep, _ = path.stem.partition(".rf.")
        if not sep:
            raise ValueError("Expected Roboflow export names")
        labels = as_boxes((source / "labels" / (path.stem+".txt")).read_text(encoding="utf-8"))
        # One sanitized name corresponds to four sources with distinct label counts.
        key = (stem, len(labels.splitlines()))
        im = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape != (512, 512):
            raise ValueError(f"Unreadable or unexpected image {path}")
        noise = int((cv2.absdiff(im, cv2.medianBlur(im, 3)) > 80).sum())
        small = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(float)
        signature = (small-small.mean()) / max(float(small.std()), 1e-6)
        items[key].append((noise, path, labels, signature))
        if match := VIDEO.fullmatch(stem):
            video_frames[match[1]].add(int(match[2]))
    if len(items) != 195 or any(len(t) != 3 for t in items.values()):
        raise ValueError("Expected 195 triplets, review any changed export")
    if set(video_frames) != {"evoDJI_0001", "evoDJI_0007"}:
        raise ValueError("Unknown video source")
    selected = {name: subset(frames, 16 if name.endswith("0001") else 2)
                for name, frames in video_frames.items()}
    groups, skipped = defaultdict(list), {}
    for key, variants in items.items():
        stem, _ = key
        variants.sort(key=lambda row: (row[0], row[1].name))
        ref = variants[0][-1]
        if any(max(float((ref*b).mean()), float((ref*b[:, ::-1]).mean())) < .85
               for *_, b in variants):
            raise ValueError(f"Unrelated images grouped under {stem}")
        match = VIDEO.fullmatch(stem)
        if stem in HOLD:
            skipped[key] = HOLD[stem]
        elif match and int(match[2]) not in selected[match[1]]:
            skipped[key] = "video downsampling"
        else:
            groups[source_id(stem)].append(key)
    splits = partition(groups)
    manifest, excluded, signatures = [], [], []
    for part in PARTS:
        for folder in ("images", "labels"):
            (out / part / folder).mkdir(parents=True)
    for key, variants in items.items():
        group = source_id(key[0])
        for index, (_, image, labels, sig) in enumerate(variants):
            if key in skipped or (splits[group] != "train" and index):
                excluded.append({"original": image.name, "reason": skipped.get(key, "evaluation variant")})
                continue
            split = splits[group]
            digest = sha(image)
            name = digest[:20]
            dest = out / split
            label = dest / "labels" / f"{name}.txt"
            with label.open("x", encoding="ascii", newline="\n") as stream:
                stream.write(labels)
            shutil.copyfile(image, dest / "images" / f"{name}.jpg")
            signatures.append((split, sig))
            manifest.append({"split": split, "source_id": group, "sha256": digest, "name": name,
                             "label_sha256": sha(label), "boxes": len(labels.splitlines()),
                             "original": image.name})
    counts = validate(manifest)
    # A second check for near-duplicates, including horizontally flipped versions.
    for i, (split, a) in enumerate(signatures):
        for other, b in signatures[:i]:
            if split != other and max((a*b).mean(), (a*b[:, ::-1]).mean()) >= .985:
                raise ValueError("Possible cross-split duplicate, inspect before training")
    export_csv(out / "manifest.csv", manifest)
    export_csv(out / "excluded.csv", excluded)
    details = {}
    for split in PARTS:
        records = [r for r in manifest if r["split"] == split]
        details[split] = dict(images=counts[split], groups=len({r["source_id"] for r in records}),
                              empty=sum(r["boxes"] == 0 for r in records), boxes=sum(r["boxes"] for r in records))
    spec = {"path": out.resolve().as_posix(), "train": "train/images", "val": "valid/images",
            "test": "test/images", "names": ["Fire-Smoke"], "nc": 1}
    (out / "data.yaml").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    details["excluded"] = dict(Counter(r["reason"] for r in excluded))
    details["manifest_sha256"] = sha(out / "manifest.csv")
    (out / "summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return details


def verify(root):
    """Check the actual training input again, not only the CSV group names."""
    meta = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if sha(root / "manifest.csv") != meta["manifest_sha256"]:
        raise ValueError("Dataset manifest has changed")
    spec = json.loads((root / "data.yaml").read_text(encoding="utf-8"))
    if spec != {"path": root.resolve().as_posix(), "train": "train/images", "val": "valid/images",
                "test": "test/images", "names": ["Fire-Smoke"], "nc": 1}:
        raise ValueError("Configuration mismatch, prepare the split again")
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    for part in PARTS:
        records = [r for r in rows if r["split"] == part]
        for folder, ext, field in (("images", ".jpg", "sha256"), ("labels", ".txt", "label_sha256")):
            base = root / part / folder
            expected = {r["name"] + ext: r[field] for r in records}
            if len(expected) != len(records) or {p.name for p in base.iterdir()} != expected.keys():
                raise ValueError(f"File list mismatch in {base}")
            for name, digest in expected.items():
                if sha(base / name) != digest:
                    raise ValueError(f"Modified file {name}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out)
    print(json.dumps(verify(args.out), indent=2))
