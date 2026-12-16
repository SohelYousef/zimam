"""Generate a local Arabic S01 report with ground truth, predictions and an intake shortlist."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote


def local_url(file, folder):
    return quote(Path(os.path.relpath(file, folder)).as_posix())


def shortlist(train, raw, folder):
    import numpy as np
    from PIL import Image, ImageOps

    def signature(p):
        with Image.open(p) as im:
            pixels = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((64, 64)), float)
        return (pixels - pixels.mean()) / (pixels.std() + 1e-9)

    refs = sorted(train.glob("*.jpg"))
    if len(refs) != 585:
        raise ValueError("Expected the complete original export")
    array = np.array([signature(p) for p in refs])
    pool = np.concatenate((array, array[:, :, ::-1])).reshape(-1, 4096) / 64
    files = [p for p in sorted(raw.iterdir()) if p.suffix.lower() in
             (".jpg", ".jpeg", ".jfif", ".png", ".webp")]
    if not files:
        raise ValueError("Missing original photos")
    features = np.array([signature(p) for p in files]).reshape(-1, 4096) / 64
    scores = (features @ pool.T).max(axis=1)
    return {"all": len(files), "items": [
        {"url": local_url(files[i], folder), "similarity": round(float(scores[i]), 4)}
        for i in scores.argsort() if scores[i] < .97
    ]}


def build(data, run, archive, output):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    summary = read(data / "summary.json")
    test = read(run / "test.json")
    info = read(run / "pilot.json")
    if (summary["manifest_sha256"] != info["manifest_sha256"]
            or test["summary"]["sha256"] != info["best_sha256"]):
        raise ValueError("Report sources differ")
    for row in test["rows"]:
        row["url"] = local_url(data / "test/images" / row["file"], output.parent)
    payload = {"test": test, "split": summary,
               "raw": shortlist(archive / "dataset_v2/train/images",
                                archive / "dataset/raw_images", output.parent)}
    template = Path(__file__).with_name("sadeem_report.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    output.write_text(template.replace("/*DATA*/null", encoded), encoding="utf-8")
    print(f"{len(test['rows'])} test images, {len(payload['raw']['items'])} candidates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.data, args.run, args.archive, args.output)
