"""Train a separate pilot from the audited generic v8s weight, never the v1 specialist."""
import argparse
import json
import os
from pathlib import Path

from .sadeem_data import sha, verify


BASE_SHA = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"


def offline_yolo():
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    config = Path.cwd() / ".local" / "sadeem"
    config.mkdir(exist_ok=True, parents=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    from ultralytics import YOLO, settings

    settings.update({key: False for key in ("sync", "clearml", "comet", "dvc", "hub", "mlflow",
                     "neptune", "raytune", "tensorboard", "wandb") if key in settings})
    return YOLO


def train(data, base, run, device, epochs):
    data, base, run = data.resolve(), base.resolve(), run.resolve()
    if run.exists():
        raise FileExistsError("Run directory already exists. Use a fresh name.")
    if base.suffix != ".pt" or sha(base) != BASE_SHA:
        raise ValueError("Expected the trusted generic YOLOv8s checkpoint")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    meta = verify(data)
    model = offline_yolo()(base, task="detect")
    if len(model.names) != 80:
        raise ValueError("Expected the generic 80-class checkpoint")
    run.parent.mkdir(parents=True, exist_ok=True)
    model.train(
        data=str(data / "data.yaml"), project=str(run.parent), name=run.name,
        exist_ok=False, epochs=epochs, patience=12, imgsz=512, batch=6, device=device,
        workers=0, freeze=10, amp=False, seed=17, deterministic=True,
        optimizer="AdamW", lr0=0.001, lrf=0.05, warmup_epochs=2,
        mosaic=0.25, close_mosaic=5 if epochs > 5 else 0, scale=0.2,
        translate=0.05, fliplr=0.5, plots=False, cache=False, verbose=False, save=True,
    )
    actual = Path(model.trainer.save_dir).resolve()
    if actual != run:
        raise RuntimeError(f"Unexpected training output {actual}")
    best = run / "weights" / "best.pt"
    provenance = {
        "base_sha256": BASE_SHA, "manifest_sha256": meta["manifest_sha256"],
        "best_sha256": sha(best), "requested_epochs": epochs, "status": "experimental",
        "validation": "valid", "class": "Fire-Smoke",
    }
    (run/"pilot.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=["cpu", "0"])
    args = parser.parse_args()
    train(args.data, args.base, args.run, args.device, args.epochs)
