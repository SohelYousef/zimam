"""Build S05 offline data from isolated recordings and fine-tune the S04 detector."""
from pathlib import Path
import argparse
import csv
import shutil

from .sadeem_four import PARENTS
from .sadeem_finetune import train_from_copy
from .sadeem_compare import read, write
from .sadeem_data import export_csv, verify, sha, PARTS
from .video import S04_SHA

PREVIOUS = {**PARENTS, "S04": S04_SHA}
# IDs are local to S05. The three Oct 2019 Kilauea videos stay together.
TRAIN = {
    "S1": ("smoke", list(range(0,60,4))),
    "F1": ("fog", list(range(0,60,3))),
    "D1": ("dust", [0,19,21,23,25,27,29,31]),
    "D2": ("dust", [1,4,7,9,13,15,18,21,24,27,33,36,39,42]),
    "T4": ("steam", [7,9,12,15,18,20,25,28,31,34,36,38]),
    "T5": ("steam", [9,10,12,14,16,18,20,22,24,26]),
    "T7": ("steam", [12,14,16,18,35,36,45,46,48]),
    "N1": ("clear", [1,4,6,12,15,19,22,25,28,31,34,37,40,44,47,51,54,57])
}


def protect(root, full=False):
    for key,digest in PREVIOUS.items():
        old = Path("../zimam/models/sadeem.pt") if key=="v1" else root.parent/key/"finetune/weights/best.pt"
        if sha(root/"backups"/(key+".pt"))!=digest or sha(old)!=digest:
            raise ValueError("Parent mismatch "+key)
    if full:
        for name,digest in read(root/"previous.json").items():
            if sha(Path(name))!=digest:
                raise ValueError("Prior file changed "+name)


def prepare(p):
    import cv2
    import numpy as np
    prev=p.parent/"S04/data"
    parent=verify(prev)
    root=p/"data"
    root.mkdir()
    for group in PARTS:
        for folder in ["images","labels"]:
            (root/group/folder).mkdir(parents=True)
    with (prev/"manifest.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for folder,suffix in [("images",".jpg"),("labels",".txt")]:
            rel=Path(row["split"])/folder/(row["name"]+suffix)
            shutil.copyfile(prev/rel,root/rel)
    index={}
    for key,(label,numbers) in TRAIN.items():
        record=read(p/"media"/(key+".json"))
        if sha(Path(record["path"]))!=record["sha256"]:
            raise ValueError("Modified input "+key)
        index[key]=dict(**record,scene=label,split="train",selected=numbers)
        frames=read(p/"scan"/key/"selected.json")
        for n in numbers:
            name=f"uav_{key}_{n:02}"
            img=root/"train/images"/(name+".jpg")
            txt=root/"train/labels"/(name+".txt")
            original=p/"scan"/key/f"{n:02}.jpg"
            im=cv2.imread(str(original))
            if key=="T4":
                # Only the visible spectrum, omit the thermal inset and caption.
                im=im[:int(.94*len(im)),int(.35*im.shape[1]):]
            elif key in ("T5","T7"):
                im=im[:int(.91*len(im))]
            if not cv2.imwrite(str(img),im,[cv2.IMWRITE_JPEG_QUALITY,96]):
                raise OSError(img)
            boxes=""
            if label=="smoke":
                # Approximate extent of the continuous dark plume, interpolated
                # from reviewed anchor frames of the single smooth pan.
                x2=np.interp(n,[0,15,30,45,56],[.93,.86,.81,.76,.715])
                y1=np.interp(n,[0,30,56],[.225,.22,.21])
                y2=np.interp(n,[0,30,56],[.635,.599,.573])
                boxes=f"0 {x2/2:.8f} {(y1+y2)/2:.8f} {x2:.8f} {y2-y1:.8f}\n"
            txt.write_text(boxes,encoding="ascii",newline="\n")
            rows.append(dict(split="train",source_id="uav-"+key,sha256=sha(img),name=name,
                             label_sha256=sha(txt),boxes=int(bool(boxes)),original=original.as_posix(),
                             frame=frames[n],transform="uav"))
    write(p/"training_sources.json",index)
    export_csv(root/"manifest.csv",rows)
    spec=read(prev/"data.yaml")
    spec["path"]=root.resolve().as_posix()
    write(root/"data.yaml",spec)
    summary=dict(manifest_sha256=sha(root/"manifest.csv"),parent=parent["manifest_sha256"],
                 sources=sha(p/"training_sources.json"))
    for part in PARTS:
        group=[r for r in rows if r["split"]==part]
        summary[part]=dict(images=len(group),boxes=sum(int(r["boxes"]) for r in group))
    write(root/"summary.json",summary)
    return verify(root)


def check(p):
    meta=verify(p/"data")
    if (meta["sources"]!=sha(p/"training_sources.json")
            or verify(p.parent/"S04/data")["manifest_sha256"]!=meta["parent"]):
        raise ValueError("Source mismatch")
    for rec in read(p/"training_sources.json").values():
        if sha(Path(rec["path"]))!=rec["sha256"]:
            raise ValueError("Changed recording")
    return meta


def verify_finished(p):
    from .sadeem_scene import S05_SHA, SCENE_SHA, LABELS
    protect(p,full=True)
    meta=check(p)
    fit=read(p/"scene/fit.json")
    detector=read(p/"finetune/provenance.json")
    init=read(p/"finetune/initial.json")
    if (sha(p/"finetune/weights/best.pt")!=S05_SHA or detector["candidate_sha256"]!=S05_SHA
            or sha(p/"scene/classes.pt")!=SCENE_SHA or fit["scene"]!=SCENE_SHA
            or sha(p/"scene/train.json")!=fit["samples"] or fit["parent"]!=S05_SHA
            or detector["parent_sha256"]!=S04_SHA or init["sha256"]!=S04_SHA
            or detector["manifest_sha256"]!=meta["manifest_sha256"]
            or fit["manifest"]!=meta["manifest_sha256"] or set(fit["counts"])!=set(LABELS)):
        raise ValueError("Inconsistent S05 training artifacts")
    for item in read(p/"scene/train.json"):
        if sha(p/"data/train/images"/item["file"])!=item["sha256"]:
            raise ValueError("Changed scene training sample")
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","fit","verify"])
    parser.add_argument("work",type=Path)
    parser.add_argument("--device",choices=["cpu","0"],default="cpu")
    args=parser.parse_args()
    protect(args.work)
    if args.action=="prepare":
        print(prepare(args.work))
    elif args.action=="verify":
        print(verify_finished(args.work))
    else:
        print(check(args.work),flush=True)
        if args.action=="fit":
            print(train_from_copy(args.work,args.device,args.work/"backups/S04.pt",S04_SHA,
                                  epochs=12,lr=.00012),flush=True)
            protect(args.work,full=True)
