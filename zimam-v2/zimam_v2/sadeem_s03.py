"""S03, an offline continuation of S02. Separate web and S02 holdouts."""
import argparse
import csv
from pathlib import Path
import json
import shutil

from .sadeem_compare import read, write
from .sadeem_finetune import train_from_copy, yolo_text
from .sadeem_data import PARTS, export_csv, sha, verify
from .video import WEIGHTS, S02_SHA


def check_parents(work):
    for parent, source, expected in (
        ("v1", Path("../zimam/models/sadeem.pt"), WEIGHTS["sadeem"]),
        ("S02", work.parent/"S02/finetune/weights/best.pt", S02_SHA),
    ):
        if sha(work/"backups"/(parent+".pt")) != expected or sha(source) != expected:
            raise ValueError(f"Modified weight for {parent}")


def check_media(work, entries):
    sources, digests, events = {}, set(), {}
    for key, (split, width, frames) in entries.items():
        if split not in PARTS or width not in (360, 720) or not frames:
            raise ValueError(f"Missing samples or incorrect split for {key}")
        meta = read(work/"media"/(key+".json"))
        if key.startswith("D"):
            if split != "train":
                raise ValueError("Keep the FireMan sequences together")
            files = {sha(f) for f in (work/"media"/key).glob("*.jpg")}
            if not files or files != set(meta["files"].values()):
                raise ValueError(f"Changed frame sequence {key}")
        else:
            video = read(work/"frames"/(key+".json"))
            digest = sha(Path(video["path"]))
            expected = [meta["sha256"]] if "sha256" in meta else list(meta["files"].values())
            if digest != video["sha256"] or [digest] != expected:
                raise ValueError(f"Changed video {key}")
            files = {digest}
            meta.update(video)
        if files & digests or events.setdefault(meta["event"],split) != split:
            raise ValueError("Duplicate media or event overlap")
        digests.update(files)
        sources[key] = dict(**meta, split=split)
    return sources


def boxes_for(width, boxes):
    if not boxes:
        return []
    if isinstance(boxes[0], (int,float)):
        boxes = [boxes]
    return [[100*v/(width if i%2 == 0 else width*5/9) for i,v in enumerate(b)] for b in boxes]


def detail_crop(img, boxes, n):
    # One training-only crop for small plumes. Vary the position without clipping the box.
    h,w = img.shape[:2]
    x,y,r,b = boxes[0]
    frac = max(.33, (r-x)/65, (b-y)/65)
    cw,ch = int(w*frac), int(h*frac)
    def offset(u,v,size,window,shift):
        return max(0,min(int((u+v)*size/200-window*shift),size-window))
    left = offset(x,r,w,cw,[.4,.5,.6][n%3])
    top = offset(y,b,h,ch,[.58,.42,.5][n%3])
    box = [(x*w-100*left)/cw,(y*h-100*top)/ch,(r*w-100*left)/cw,(b*h-100*top)/ch]
    return img[top:top+ch,left:left+cw], [[min(100,max(0,v)) for v in box]]


def prepare(work):
    import cv2
    import numpy as np
    parent = work.parent/"S02/data"
    previous = verify(parent)
    marks = read(work/"annotations.json")
    sources = check_media(work, marks)
    root = work/"data"
    root.mkdir()
    for part in PARTS:
        for folder in ("images", "labels"):
            (root/part/folder).mkdir(parents=True)
    records, arrays, held = [], [], []
    def add(part, src, name, frame, file, label, img=None):
        dest = root/part/"images"/(name+".jpg")
        path = root/part/"labels"/(name+".txt")
        if img is None:
            shutil.copyfile(file,dest)
        elif not cv2.imwrite(str(dest),img,[cv2.IMWRITE_JPEG_QUALITY,95]):
            raise IOError(dest)
        with path.open("x",encoding="ascii",newline="\n") as f:
            f.write(label)
        records.append(dict(split=part,source_id=src,sha256=sha(dest),name=name,label_sha256=sha(path),
                            boxes=len(label.splitlines()),original=file.as_posix(),frame=frame))
        arrays.append(feature(dest))
    def feature(file):
        im=cv2.imread(str(file),0)
        a=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA).astype(np.float32)
        return (a-a.mean())/(a.std()+1e-8)
    with (parent/"manifest.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            part,name = r["split"],r["name"]
            file = parent/part/"images"/(name+".jpg")
            if part=="test":
                held.append(feature(file))
                continue
            label=(parent/part/"labels"/(name+".txt")).read_text(encoding="ascii")
            add(part,"s02-"+r["source_id"],"s02_"+name,r["frame"],file,label)
    replay = len(records)
    for key,(part,width,frames) in marks.items():
        for num,raw in frames.items():
            name = f"{key}_{int(num):03d}"
            file = work/"frames"/(name+".jpg")
            boxes = boxes_for(width,raw)
            add(part,key,name,num,file,yolo_text(boxes))
            if part=="train" and key.startswith("W") and len(boxes)==1:
                x,y,r,b=boxes[0]
                if max(r-x,b-y)<32:
                    crop,labels=detail_crop(cv2.imread(str(file)),boxes,int(num))
                    add(part,key,name+"_crop",num,file,yolo_text(labels),crop)
    arrays=np.array(arrays+held)
    splits=np.array([r["split"] for r in records]+["test"]*len(held))
    x=arrays.reshape(len(arrays),-1)
    f=arrays[:,:,::-1].reshape(len(arrays),-1)
    scores=np.maximum(x@x.T,x@f.T)/x.shape[1]
    cross = splits[:,None]!=splits[None,:]
    highest = float(scores[cross].max())
    if highest>=.985:
        i,j=np.unravel_index(np.where(cross,scores,-1).argmax(),scores.shape)
        names=[r["name"] for r in records]+["S02 holdout"]*len(held)
        raise ValueError(f"Check {names[i]} / {names[j]}: {highest}")
    export_csv(root/"manifest.csv", records)
    write(root/"data.yaml",dict(path=root.resolve().as_posix(), train="train/images", val="valid/images",
                                test="test/images", names=["Fire-Smoke"],nc=1))
    write(work/"sources.json",sources)
    result=dict(manifest_sha256=sha(root/"manifest.csv"),parent_manifest=previous["manifest_sha256"],
                annotations=sha(work/"annotations.json"),sources=sha(work/"sources.json"),
                replay_and_validation=replay,max_cross_correlation=highest)
    for part in PARTS:
        rr=[r for r in records if r["split"]==part]
        result[part]=dict(images=len(rr),positive=sum(r["boxes"]>0 for r in rr),
                          boxes=sum(r["boxes"] for r in rr),
                          new_frames=sum(not r["name"].endswith("_crop") and r["source_id"] in sources for r in rr),
                          extra_crops=sum(r["name"].endswith("_crop") for r in rr),
                          web_sources=[k for k,v in sources.items() if v["split"]==part])
    write(root/"summary.json",result)
    return verify(root)


def verify_inputs(work):
    check_parents(work)
    meta=verify(work/"data")
    if (meta["sources"]!=sha(work/"sources.json") or meta["annotations"]!=sha(work/"annotations.json")
            or verify(work.parent/"S02/data")["manifest_sha256"]!=meta["parent_manifest"]):
        raise ValueError("Experiment inputs changed")
    if check_media(work,read(work/"annotations.json"))!=read(work/"sources.json"):
        raise ValueError("Source metadata mismatch")
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","fit","verify"])
    parser.add_argument("work",type=Path)
    parser.add_argument("--device",default="cpu",choices=["cpu","0"])
    args=parser.parse_args()
    w=args.work
    check_parents(w)
    if args.action=="prepare":
        print(json.dumps(prepare(w),indent=2))
    elif args.action=="fit":
        verify_inputs(w)
        print(train_from_copy(w,args.device,w/"backups/S02.pt",S02_SHA,epochs=22,lr=.0003))
        check_parents(w)
    else:
        print(json.dumps(verify_inputs(w),indent=2))
