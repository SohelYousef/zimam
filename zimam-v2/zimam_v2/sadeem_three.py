"""Evaluate the three frozen, verified checkpoints on paired frames and timelines."""
import argparse
from pathlib import Path
import shutil

from .sadeem_s03 import verify_inputs, check_parents
from .sadeem_compare import images, read, write, timeline
from .sadeem_data import sha, verify
from .sadeem_train import offline_yolo
from .video import WEIGHTS, S02_SHA, S03_SHA


def stage_test(original, output):
    # Ultralytics may write label caches next to images. Keep them away from S02.
    output.mkdir()
    for sub in ("images", "labels"):
        shutil.copytree(original/"test"/sub,output/"test"/sub)
    spec=read(original/"data.yaml")
    spec.update(path=output.resolve().as_posix(),train="test/images",val="test/images")
    write(output/"data.yaml",spec)


def paired(work,out,device):
    meta=verify_inputs(work)
    previous=work.parent/"S02"
    archive=work.parent/"pilot01"
    verify(archive)
    parent=verify(previous/"data")
    record=read(work/"finetune/provenance.json")
    if (record["candidate_sha256"]!=S03_SHA or record["manifest_sha256"]!=meta["manifest_sha256"] or record["parent_sha256"]!=S02_SHA
            or sha(previous/"sources.json")!=parent["sources_sha256"]):
        raise ValueError("Source record mismatch")
    weights={"v1":(work/"backups/v1.pt",WEIGHTS["sadeem"]),
             "S02":(work/"backups/S02.pt",S02_SHA),
             "S03":(work/"finetune/weights/best.pt",record["candidate_sha256"])}
    videos={}
    for w,keys in [(previous,parent["test"]["videos"]),(work,meta["test"]["web_sources"])]:
        index=read(w/"sources.json")
        for k in keys:
            if k in videos or sha(Path(index[k]["path"]))!=index[k]["sha256"]:
                raise ValueError(f"Changed test video {k}")
            videos[k]=index[k]
    out.mkdir()
    stage_test(previous/"data",out/"prior")
    stage_test(work/"data",out/"web")
    make=offline_yolo()
    def load(name):
        file,digest=weights[name]
        if sha(file)!=digest:
            raise ValueError(name)
        model=make(file.resolve(),task="detect")
        if model.names!={0:"Fire-Smoke"}:
            raise ValueError("Wrong labels")
        return model
    checks={}
    for split,spec in [("prior",parent),("web",meta)]:
        for name,(_,digest) in weights.items():
            ev=images(load(name),out/split,archive,out,"cpu",name+"-"+split)
            signature=[(r["file"],r["reference"]) for r in ev["rows"]]
            s=ev["summary"]
            if (signature!=checks.setdefault(split,signature) or s["images"]!=spec["test"]["images"]
                    or s["tp"]+s["fn"]!=spec["test"]["boxes"]):
                raise ValueError("Incomplete or unpaired evaluation")
            write(out/f"{name}-{split}.json",dict(sha256=digest,device="cpu",**ev))
            print(name,split,s,flush=True)
    for name,(_,digest) in weights.items():
        model=load(name)
        details={}
        for key,info in videos.items():
            result=timeline(model,key,info,device)
            frame_numbers=[s[0] for s in result["samples"]]
            if not frame_numbers or frame_numbers!=checks.setdefault(key,frame_numbers):
                raise ValueError("Frame samples differ")
            details[key]=result
            print(name,key,result["sampled"],len(result["request_times"]),result["request_times"][:1],flush=True)
        write(out/f"{name}-video.json",dict(sha256=digest,device=device,**details))
    check_parents(work)
    write(out/"paired.json",dict(images={s:len(checks[s]) for s in ["prior","web"]},
                                 frames={k:len(checks[k]) for k in videos},
                                 weights={k:w[1] for k,w in weights.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cpu",choices=["cpu","0"],help="Video only. Image metrics run on CPU.")
    args=p.parse_args()
    paired(args.work,args.out,args.device)
