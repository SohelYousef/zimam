"""S04 data and training for an offline, single-class detector."""
import argparse
import csv
from pathlib import Path
import shutil

from .sadeem_s03 import boxes_for, detail_crop, verify_inputs
from .sadeem_finetune import train_from_copy, yolo_text
from .sadeem_compare import read, write
from .sadeem_data import PARTS, sha, export_csv, verify
from .video import WEIGHTS, S02_SHA, S03_SHA

PARENTS = {"v1": WEIGHTS["sadeem"], "S02": S02_SHA, "S03": S03_SHA}


def check_previous(work, full=False):
    for name, digest in PARENTS.items():
        original = (Path("../zimam/models/sadeem.pt") if name == "v1"
                    else work.parent/name/"finetune/weights/best.pt")
        if digest != sha(work/"backups"/(name+".pt")) or digest != sha(original):
            raise ValueError("Changed parent " + name)
    if full:
        for path, digest in read(work/"previous.json").items():
            if sha(Path(path)) != digest:
                raise ValueError(f"Previous experiment changed: {path}")


def check_sources(work):
    sources = {}
    used = set()
    assigned = {}
    for run in ("S02", "S03"):
        for k, v in read(work.parent/run/"sources.json").items():
            if "sha256" in v:
                used.add(v["sha256"])
            if "event" in v:
                assigned[v["event"]] = v["split"]
    for key, (part, kind, items) in read(work/"annotations.json").items():
        meta = read(work/"frames"/(key+".json"))
        if part not in PARTS or not items or meta["id"] != key or not set(map(int,items)) <= set(meta["samples"]):
            raise ValueError("Invalid annotation assignment "+key)
        if meta["sha256"] in used or sha(Path(meta["path"])) != meta["sha256"]:
            raise ValueError("Duplicate or changed source "+key)
        if assigned.setdefault(meta["event"],part) != part:
            raise ValueError("Event split across partitions")
        if kind != "smoke" and any(items.values()):
            raise ValueError("A negative example has a box")
        used.add(meta["sha256"])
        sources[key] = dict(**meta, split=part, kind=kind)
    return sources


def prepare(work):
    import cv2
    import numpy as np
    prev = work.parent/"S03"
    parent = verify_inputs(prev)
    sources = check_sources(work)
    annotations = read(work/"annotations.json")
    root = work/"data"
    root.mkdir()
    for part in PARTS:
        for sub in ("images","labels"):
            (root/part/sub).mkdir(parents=True)
    rows = []
    def add(part, key, name, file, text, frame, transform, image=None):
        output = root/part/"images"/(name+".jpg")
        label = root/part/"labels"/(name+".txt")
        if image is None:
            shutil.copyfile(file,output)
        elif not cv2.imwrite(str(output),image,[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise IOError(output)
        with label.open("x",encoding="ascii",newline="\n") as f:
            f.write(text)
        rows.append(dict(split=part,source_id=key,sha256=sha(output),name=name,label_sha256=sha(label),
                         boxes=len(text.splitlines()),original=file.as_posix(),frame=frame,transform=transform))
    with (prev/"data/manifest.csv").open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            part, name, key = r["split"], r["name"], r["source_id"]
            if part=="test":
                continue
            file=prev/"data"/part/"images"/(name+".jpg")
            text=(prev/"data"/part/"labels"/(name+".txt")).read_text(encoding="ascii")
            add(part,key,name,file,text,r["frame"],"replay")
            if part=="train" and key.startswith("W") and name.endswith("_crop"):
                # Add a low-contrast version of already localized small plumes.
                img=cv2.imread(str(file))
                haze=cv2.addWeighted(img,.72,np.full_like(img,190),.28,0)
                add(part,key,name+"_haze",file,text,r["frame"],"contrast",haze)
    for key,(part,kind,samples) in annotations.items():
        for num, raw in samples.items():
            name=f"{key}_{int(num):04d}"
            file=work/"frames"/(name+".jpg")
            boxes=boxes_for(720,raw)
            add(part,key,name,file,yolo_text(boxes),num,"original")
            if part!="train":
                continue
            img=cv2.imread(str(file))
            h,w=img.shape[:2]
            if boxes:
                crop,b=detail_crop(img,boxes,int(num))
                add(part,key,name+"_detail",file,yolo_text(b),num,"detail",crop)
            elif kind in {"steam","dust","fog"}:
                # Preserve background-only examples at the same range of scales.
                for index,(x,y,length) in enumerate(((.16,0,.62),(.38,.18,.61))):
                    crop=img[int(h*y):int(h*(y+length)),int(w*x):int(w*(x+length))]
                    add(part,key,name+"_bg"+str(index),file,"",num,"background",crop)
    def feature(f):
        a=cv2.resize(cv2.imread(str(f),0),(64,64),interpolation=cv2.INTER_AREA).astype(np.float32)
        return (a-a.mean())/(a.std()+1e-8)
    paths=[root/r["split"]/"images"/(r["name"]+".jpg") for r in rows]
    old=[f for run in ("S02","S03") for f in (work.parent/run/"data/test/images").glob("*.jpg")]
    if {sha(f) for f in old} & {r["sha256"] for r in rows}:
        raise ValueError("Repeated prior holdout")
    splits=np.array([r["split"] for r in rows]+["test"]*len(old))
    files=paths+old
    a=np.array([feature(f) for f in files])
    z=a.reshape(len(a),-1)
    sim=np.maximum(z@z.T,z@a[:,:,::-1].reshape(len(a),-1).T)/4096
    cross=np.where(splits[:,None]!=splits[None,:],sim,-1)
    i,j=np.unravel_index(cross.argmax(),cross.shape)
    if cross[i,j]>=.985:
        raise ValueError(f"Similar images: {files[i]} {files[j]} {cross[i,j]}")
    export_csv(root/"manifest.csv",rows)
    write(root/"data.yaml",dict(path=root.resolve().as_posix(),train="train/images",val="valid/images",
                                test="test/images",names=["Fire-Smoke"],nc=1))
    write(work/"sources.json",sources)
    summary=dict(manifest_sha256=sha(root/"manifest.csv"),parent=parent["manifest_sha256"],
                 sources=sha(work/"sources.json"),annotations=sha(work/"annotations.json"),
                 max_cross_correlation=float(cross[i,j]))
    for part in PARTS:
        a=[r for r in rows if r["split"]==part]
        summary[part]=dict(images=len(a),boxes=sum(r["boxes"] for r in a),positive=sum(r["boxes"]>0 for r in a),
                           transforms={s:sum(r["transform"]==s for r in a) for s in sorted(set(r["transform"] for r in a))},
                           sources=[k for k,v in sources.items() if v["split"]==part])
    write(root/"summary.json",summary)
    return verify(root)


def validate_run(work):
    check_previous(work)
    meta=verify(work/"data")
    if (sha(work/"sources.json")!=meta["sources"] or sha(work/"annotations.json")!=meta["annotations"]
            or verify_inputs(work.parent/"S03")["manifest_sha256"]!=meta["parent"]
            or read(work/"sources.json")!=check_sources(work)):
        raise ValueError("Changed training inputs")
    return meta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["prepare","fit","verify"])
    p.add_argument("work", type=Path)
    p.add_argument("--device",choices=["0","cpu"],default="cpu")
    args=p.parse_args()
    check_previous(args.work,full=args.task=="verify")
    if args.task=="prepare":
        print(prepare(args.work))
    else:
        print(validate_run(args.work))
        if args.task=="fit":
            print(train_from_copy(args.work,args.device,args.work/"backups/S03.pt",S03_SHA,epochs=16,lr=.00017))
            check_previous(args.work,full=True)
