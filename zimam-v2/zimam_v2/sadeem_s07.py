"""Local S07 training from the exact five-class S06 checkpoint."""
import argparse
import json
from pathlib import Path

from .sadeem_compare import read, write, sha
from .sadeem_materials import NAMES as BASE, S06_SHA, S07_NAMES as NAMES, S07_SHA
from .sadeem_s06 import protect as protect_s06, verify as validate
from .sadeem_regions import REGION_SHA
from .sadeem_train import offline_yolo

def protect(work, full=False):
    protect_s06(work, full=full)
    for k, expected in [("S06", S06_SHA), ("S06-regions", REGION_SHA)]:
        if sha(work / "backups" / (k+".pt")) != expected:
            raise ValueError("S06 backup changed")


def verify(root):
    return validate(root, classes=NAMES)


def transfer(model, initial):
    """Keep every old output. Initialize only the new cloud row from fog."""
    import torch
    current = dict(model.named_parameters())
    if current.keys() != initial.keys():
        raise RuntimeError("Architecture changed")
    expanded = []
    with torch.no_grad():
        for key, target in current.items():
            source = initial[key]
            if target.shape != source.shape:
                if (".cv3." not in key or source.shape[0] != len(BASE)
                        or target.shape != (len(NAMES), *source.shape[1:])):
                    raise RuntimeError("Unexpected change " + key)
                source = torch.cat((source, source[BASE.index("fog")].unsqueeze(0)))
                target.copy_(source)
                expanded.append(key)
            if not torch.equal(target.detach().cpu(), source):
                raise RuntimeError("Transfer check failed " + key)
    if len(expanded) != 6:
        raise RuntimeError("Expected three YOLO output scales")
    return expanded


def fit(work, device):
    root = work / "data"
    run = work / "finetune"
    if run.exists():
        raise FileExistsError(run)
    protect(work)
    digest = verify(root)
    model = offline_yolo()((work / "backups/S06.pt").resolve(), task="detect")
    if model.names != dict(enumerate(BASE)):
        raise ValueError("Wrong parent class order")
    initial = {k: t.detach().cpu().clone() for k,t in model.model.named_parameters()}

    def start(trainer):
        heads = transfer(trainer.model, initial)
        if trainer.ema is not None:
            transfer(trainer.ema.ema, initial)
        write(run / "initial.json", dict(parent=S06_SHA, checked=len(initial), expanded=heads))
        print("Verified S06 transfer", len(initial), heads, flush=True)
        initial.clear()

    model.add_callback("on_train_start", start)
    model.train(data=str((root / "data.yaml").resolve()), project=str(work.resolve()),
                name=run.name, exist_ok=False, resume=False, device=device, workers=0,
                batch=4, imgsz=640, epochs=15, patience=10, freeze=18, optimizer="AdamW",
                lr0=.00022, lrf=.10, warmup_epochs=1, warmup_bias_lr=.00022,
                mosaic=.10, close_mosaic=4, scale=.18, translate=.06, fliplr=.5,
                seed=47, deterministic=True, amp=False, cache=False, plots=False,
                verbose=False, save=True)
    protect(work)
    if digest != verify(root) or not (run / "initial.json").exists():
        raise RuntimeError("Unverified experiment")
    result = dict(parent_sha256=S06_SHA, manifest_sha256=digest, classes=NAMES,
                  candidate_sha256=sha(run / "weights/best.pt"), conf=.35, iou=.5, size=640)
    write(run / "provenance.json", result)
    return result


def verify_finished(work):
    from .sadeem_patches import PATCH_SHA, DINO_SHA
    from .sadeem_dense import DENSE_SHA
    protect(work, full=True)
    manifest = verify(work / "data")
    run = work / "finetune"
    meta = read(run / "provenance.json")
    if (meta["parent_sha256"] != S06_SHA or meta["candidate_sha256"] != S07_SHA
            or sha(run / "weights/best.pt") != S07_SHA or tuple(meta["classes"]) != NAMES
            or meta["manifest_sha256"] != manifest):
        raise ValueError("S07 detector mismatch")
    extra = work / "regions"
    if sha(extra / "dino/model.safetensors") != DINO_SHA:
        raise ValueError("Feature extractor changed")
    for name, spec, expected in (("boxes", "selection", PATCH_SHA), ("dense", "dense", DENSE_SHA)):
        record = read(extra / (spec + ".json"))
        if (record["manifest"] != manifest or record["sha256"] != expected
                or sha(extra / (name + ".pt")) != expected):
            raise ValueError("Region detector changed")
    return dict(**meta, previous_files=len(read(work / "previous.json")),
                region_sha256=PATCH_SHA, dense_sha256=DENSE_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--device", default="cpu", choices=("0", "cpu"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_finished(args.work) if args.verify else fit(args.work, args.device), indent=2))
