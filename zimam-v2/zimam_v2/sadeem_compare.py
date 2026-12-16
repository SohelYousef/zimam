"""S02 paired evaluation. Never modify either checkpoint or tune on these samples."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .core import ReviewEngine, Detection
from .sadeem_data import sha, verify
from .sadeem_eval import reference, match
from .sadeem_train import offline_yolo
from .video import WEIGHTS, complete_video


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update(match(row["reference"], row["predictions"]))
    totals["images"] = len(rows)
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    totals["precision"] = tp / (tp+fp) if tp+fp else None
    totals["recall"] = tp / (tp+fn) if tp+fn else None
    totals["f1"] = 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else None
    return dict(totals)


def evaluate_images(model, files, device):
    rows = []
    for file in files:
        refs = reference(file.parent.parent/"labels"/(file.stem+".txt"))
        result = model.predict(str(file.resolve()), conf=0.35, imgsz=640, verbose=False, save=False,
                               device=device, half=False, iou=0.7, augment=False)[0]
        preds = [{"box": xy, "score": conf} for xy, conf in
                 zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), strict=True)]
        rows.append(dict(file=file.name, reference=refs, predictions=preds, **match(refs, preds)))
    return rows


def images(model, root, archive, out, device, name):
    holdout = model.val(data=str((root/"data.yaml").resolve()), split="test",
                        project=str(out.resolve()), name=name+"-validation", plots=False,
                        imgsz=640, batch=4, half=False, device=device, workers=0,
                        save_json=False, verbose=False, augment=False)
    rows = evaluate_images(model, sorted((root/"test/images").glob("*.jpg")), device)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["file"].split("_")[0]].append(row)
    old = [p for split in ("valid", "test") for p in sorted((archive/split/"images").glob("*.jpg"))]
    legacy = evaluate_images(model, old, device)
    summary = dict(**summarize(rows), map50=float(holdout.box.map50), map50_95=float(holdout.box.map))
    return dict(summary=summary, by_source={k:summarize(v) for k,v in grouped.items()},
                rows=rows, legacy_summary=summarize(legacy), legacy_rows=legacy)


def timeline(model, source, item, device):
    """Run full clips with the identical policy at approximately 3 samples/second."""
    import cv2
    cap = cv2.VideoCapture(item["path"])
    fps = item["fps"]
    stride = max(1, round(fps/3))
    engine = ReviewEngine("sadeem", source)
    events, samples, queue = [], [], []

    def infer():
        results = model.predict([im for _, im in queue], imgsz=640, device=device, conf=.35,
                                iou=.7, half=False, verbose=False, save=False, augment=False)
        for (n, _), r in zip(queue, results, strict=True):
            dets = [Detection("Fire-Smoke", conf, tuple(xy)) for xy,conf in
                    zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), strict=True)]
            events.extend(engine.step(n/fps, dets))
            samples.append([n, len(dets), max((round(d.score, 4) for d in dets), default=0)])
        queue.clear()

    total = 0
    try:
        while cap.grab():
            if total % stride == 0:
                ok, im = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"Decode failure: {source} {total}")
                queue.append((total, im))
                if len(queue) == 6:
                    infer()
            total += 1
        if queue:
            infer()
        if not complete_video(item["path"], total, item["frames"]):
            raise RuntimeError(f"Incomplete video: {source} {total}/{item['frames']}")
    finally:
        cap.release()
    events.extend(engine.finish())
    requests = [e["time_s"] for e in events if e["event"] == "review_requested"]
    return dict(duration=total/fps, frames=total, stride=stride, sampled=len(samples),
                flagged=sum(n > 0 for _,n,_ in samples), request_times=requests,
                events=events, samples=samples)


def compare(work, archive, device, section):
    root = work / "data"
    run = work / "finetune"
    meta = verify(root)
    verify(archive)
    record = read(run/"provenance.json")
    if (record["manifest_sha256"] != meta["manifest_sha256"] or
        record["parent_sha256"] != WEIGHTS["sadeem"] or
        sha(work/"sources.json") != meta["sources_sha256"]):
        raise ValueError("Input record mismatch")
    sources = read(work/"sources.json")
    for key in meta["test"]["videos"]:
        if sha(Path(sources[key]["path"])) != sources[key]["sha256"]:
            raise ValueError(f"Changed video: {key}")
    out = work / "comparison"
    out.mkdir(exist_ok=True)
    yolo = offline_yolo()
    for name, weight, digest in (("original", work/"original-sadeem-v1.pt", WEIGHTS["sadeem"]),
                                ("s02", run/"weights/best.pt", record["candidate_sha256"])):
        if sha(weight) != digest:
            raise ValueError("Checkpoint digest mismatch")
        dest = out / f"{name}-{section}.json"
        if dest.exists():
            raise FileExistsError(dest)
        model = yolo(weight.resolve(), task="detect")
        if model.names != {0:"Fire-Smoke"}:
            raise ValueError("Wrong label map")
        if section == "images":
            result = images(model, root, archive, out, device, name)
            if result["summary"]["images"] != meta["test"]["images"]:
                raise ValueError("Evaluation incomplete")
            print(name, result["summary"], "legacy",result["legacy_summary"], flush=True)
        else:
            result = {}
            for key in meta["test"]["videos"]:
                v = timeline(model, key, sources[key], device)
                result[key] = v
                print(name, key, v["sampled"], v["flagged"], len(v["request_times"]),
                      v["request_times"][:3], flush=True)
        write(dest, dict(sha256=digest, device=device, **result))
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("section", choices=("images", "video"))
    p.add_argument("work", type=Path)
    p.add_argument("--archive", type=Path, default=Path(".local/sadeem/pilot01"))
    p.add_argument("--device", default="cpu", choices=["cpu", "0"])
    args = p.parse_args()
    compare(args.work, args.archive, args.device, args.section)
