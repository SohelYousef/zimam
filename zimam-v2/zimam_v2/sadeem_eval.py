"""Measure the preselected best pilot checkpoint on the untouched internal holdout."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .core import iou
from .sadeem_data import sha, verify
from .sadeem_train import BASE_SHA, offline_yolo

SCORE = 0.35


def match(refs, predictions):
    remaining = list(range(len(refs)))
    hits = []
    for d in sorted(predictions, key=lambda r: r["score"], reverse=True):
        best = max(remaining, key=lambda i: iou(refs[i], d["box"]), default=None)
        if best is not None and iou(refs[best], d["box"]) >= 0.50:
            remaining.remove(best)
            hits.append(best)
    return Counter(tp=len(hits), fp=len(predictions)-len(hits), fn=len(remaining),
                   positive_images=int(bool(refs)), negative_images=int(not refs),
                   localized_images=int(bool(hits)), flagged_positive=int(bool(refs and predictions)),
                   flagged_negative=int(bool(predictions and not refs)))


def reference(path):
    boxes = []
    for row in path.read_text(encoding="ascii").splitlines():
        _, x, y, w, h = map(float, row.split())
        boxes.append([x-w/2, y-h/2, x+w/2, y+h/2])
    return boxes


def evaluate(data, run, device):
    meta = verify(data)
    provenance = json.loads((run/"pilot.json").read_text(encoding="utf-8"))
    weights = run / "weights/best.pt"
    if (provenance["base_sha256"] != BASE_SHA or provenance["best_sha256"] != sha(weights)
            or provenance["manifest_sha256"] != meta["manifest_sha256"]):
        raise ValueError("The checkpoint or split does not match the training record")
    dest = run / "test.json"
    if dest.exists():
        raise FileExistsError("This run already has a test report")
    model = offline_yolo()(weights.resolve(), task="detect")
    if model.names != {0: "Fire-Smoke"}:
        raise ValueError("Wrong model classes")
    metrics = model.val(data=str((data / "data.yaml").resolve()), split="test", device=device,
                        project=str(run.resolve()), name="holdout", batch=4, workers=0, imgsz=512,
                        plots=False, save_json=False, verbose=False, half=False)
    summary = {"sha256": sha(weights), "score": SCORE, "iou": 0.5,
               "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}
    totals, rows = Counter(), []
    for path in sorted((data / "test/images").glob("*.jpg")):
        refs = reference(data / "test/labels" / (path.stem + ".txt"))
        result = model.predict(str(path.resolve()), device=device, conf=SCORE, imgsz=512,
                               save=False, verbose=False, half=False)[0]
        detections = [{"box": box, "score": score} for box, score in
                      zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), strict=True)]
        counts = match(refs, detections)
        totals.update(counts)
        rows.append({"file": path.name, "reference": refs, "predictions": detections, **counts})
    summary.update(totals)
    if len(rows) != meta["test"]["images"] or totals["tp"] + totals["fn"] != meta["test"]["boxes"]:
        raise ValueError("Incomplete test")
    with dest.open("x", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.run, args.device), indent=2))
