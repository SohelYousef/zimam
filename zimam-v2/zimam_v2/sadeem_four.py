"""Paired S04 evaluations. Separate raw detector, motion and detail modes."""
import argparse
from pathlib import Path

from .core import ReviewEngine,Detection
from .sadeem_compare import images,read,write
from .sadeem_data import sha,verify
from .sadeem_motion import WEAK,Assisted,crop,remap
from .sadeem_s04 import PARENTS,validate_run
from .sadeem_three import stage_test
from .sadeem_train import offline_yolo
from .video import S04_SHA,complete_video


def checkpoints(work, expected):
    meta=validate_run(work)
    info=read(work/"finetune/provenance.json")
    if (info["manifest_sha256"]!=meta["manifest_sha256"] or info["parent_sha256"]!=PARENTS["S03"]
            or expected!=S04_SHA or expected!=info["candidate_sha256"]):
        raise ValueError("Wrong S04 run")
    paths={k:work/"backups"/(k+".pt") for k in PARENTS}
    paths["S04"]=work/"finetune/weights/best.pt"
    digests={**PARENTS,"S04":expected}
    if any(sha(f)!=digests[k] for k,f in paths.items()):
        raise ValueError("Unexpected weights")
    return paths


def image_comparison(work,paths,device):
    out=work/"comparison"
    previous=work.parent/"S03"
    archive=work.parent/"pilot01"
    verify(archive)
    base=read(previous/"comparison/paired.json")
    if base["weights"]!=PARENTS:
        raise ValueError("Earlier run mismatch")
    make=offline_yolo()
    for group,data in [("prior",work.parent/"S02/data"),("web",previous/"data"),("new",work/"data")]:
        spec=verify(data)
        folder=out/group
        if not folder.exists():
            stage_test(data,folder)
        rows=None
        for name,path in paths.items():
            target=out/f"{name}-{group}.json"
            if target.exists():
                result=read(target)
            elif group!="new" and name!="S04":
                # Preserve the published CPU measurements. Verify every reference frame below.
                result=read(previous/"comparison"/target.name)
                write(target,result)
            else:
                model=make(path.resolve(),task="detect")
                if model.names!={0:"Fire-Smoke"}:
                    raise ValueError("Unexpected label map")
                engine=device if group=="new" else "cpu"
                ev=images(model,folder,archive,out,engine,name+"-"+group)
                result=dict(sha256=sha(path),device=engine,**ev)
                write(target,result)
            pairs=[(r["file"],r["reference"]) for r in result["rows"]]
            if rows is None:
                rows=pairs
            if (result["sha256"]!=sha(path) or rows!=pairs or len(rows)!=spec["test"]["images"]
                    or sum(len(r[1]) for r in pairs)!=spec["test"]["boxes"]):
                raise ValueError("Unpaired image results")
            for filename,_ in pairs:
                if sha(folder/"test/images"/filename)!=sha(data/"test/images"/filename):
                    raise ValueError("Different test frame")
            print(group,name,result["summary"],flush=True)
    write(out/"images-complete.json",dict(weights={k:sha(f) for k,f in paths.items()}))


def detect(model,frames,device,threshold):
    results=model.predict(frames,imgsz=640,device=device,conf=threshold,
                          half=False,augment=False,save=False,iou=.7,verbose=False)
    return [[Detection("Fire-Smoke",score,tuple(box)) for score,box in
             zip(r.boxes.conf.tolist(),r.boxes.xyxyn.tolist(),strict=True)] for r in results]


def videos(work):
    output={}
    for w in (work.parent/"S02",work.parent/"S03",work):
        meta=read(w/"data/summary.json")
        keys=meta["test"].get("videos") or meta["test"].get("web_sources") or meta["test"]["sources"]
        index=read(w/"sources.json")
        for k in keys:
            item=index[k]
            if item["fps"]==0:
                continue
            if k in output or sha(Path(item["path"]))!=item["sha256"]:
                raise ValueError("Repeated or changed recording")
            output[k]=item
    return output


def evaluate_clip(models,key,info,device):
    import cv2
    cap=cv2.VideoCapture(info["path"])
    fps=info["fps"]
    stride=max(1,round(fps/3))
    plain={k:ReviewEngine("sadeem",key) for k in models}
    motion=Assisted(ReviewEngine("sadeem",key))
    zoom=Assisted(ReviewEngine("sadeem",key))
    zoom.motion=motion.motion
    modes={**plain,"motion":motion,"detail":zoom}
    events={k:[] for k in modes}
    samples=[]
    batch=[]
    def flush():
        frames=[x[1] for x in batch]
        for name,model in models.items():
            rows=detect(model,frames,device,WEAK if name=="S04" else .35)
            for (i,im,rec),dets in zip(batch,rows,strict=True):
                events[name].extend(plain[name].step(i/fps,dets))
                rec["counts"][name]=sum(d.score>=.35 for d in dets)
                if name=="S04":
                    rec["raw"]=[dict(score=d.score,box=d.box) for d in dets]
        for i,im,rec in batch:
            motion.motion.update(im,i/fps)
            win=motion.motion.window()
            rec["alignment"]=motion.motion.quality
            extra=[]
            if win is not None:
                tile,extent=crop(im,win)
                rec["window"]=extent
                found=detect(models["S04"],[tile],device,.23)[0]
                extra=[remap(d,extent) for d in found]
            dets=[Detection("Fire-Smoke",d["score"],d["box"]) for d in rec["raw"]]
            triggered,trace=motion.step(i/fps,dets)
            events["motion"].extend(triggered)
            rec["motion"]=trace
            triggered,trace=zoom.step(i/fps,dets,extra)
            events["detail"].extend(triggered)
            rec["detail"]=trace
            samples.append(rec)
        batch.clear()
    total=0
    try:
        while cap.grab():
            if total%stride==0:
                ok,im=cap.retrieve()
                if not ok:
                    raise ValueError("Failed to retrieve "+key)
                batch.append((total,im,dict(frame=total,counts={})))
                if len(batch)==6:
                    flush()
            total+=1
        if batch:
            flush()
    finally:
        cap.release()
    if not complete_video(info["path"],total,info["frames"]):
        raise ValueError("Incomplete video "+key)
    results={}
    for name,mode in modes.items():
        events[name].extend(mode.finish())
        requests=[x for x in events[name] if x["event"]=="review_requested"]
        results[name]=dict(requests=requests,events=events[name])
    return dict(frames=total,sampled=len(samples),stride=stride,fps=fps,sha256=info["sha256"],
                samples=samples,results=results)


def video_comparison(work,paths,device):
    import cv2
    cv2.setNumThreads(2)
    index=videos(work)
    output=work/"comparison"
    make=offline_yolo()
    models={k:make(f.resolve(),task="detect") for k,f in paths.items()}
    if any(m.names!={0:"Fire-Smoke"} for m in models.values()):
        raise ValueError("Wrong detection class")
    weights={name:sha(f) for name,f in paths.items()}
    sampled={}
    for key,info in index.items():
        dest=output/f"clip-{key}.json"
        if dest.exists():
            report=read(dest)
        else:
            report=dict(weights=weights,device=device,**evaluate_clip(models,key,info,device))
            write(dest,report)
        if (report["sha256"]!=info["sha256"] or report["weights"]!=weights or report["device"]!=device
                or [r["frame"] for r in report["samples"]]!=list(range(0,report["frames"],report["stride"]))):
            raise ValueError("Unpaired samples")
        sampled[key]=report["sampled"]
        print(key,sampled[key],{k:[len(r["requests"]),r["requests"][0]["time_s"]] if r["requests"] else []
                                  for k,r in report["results"].items()},flush=True)
    write(output/"video-complete.json",dict(weights=weights,counts=sampled,device=device))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=["images","video"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--device",choices=["cpu","0"],default="cpu")
    parser.add_argument("--digest",required=True)
    args=parser.parse_args()
    (args.work/"comparison").mkdir(exist_ok=True)
    paths=checkpoints(args.work,args.digest)
    if args.section=="video":
        video_comparison(args.work,paths,args.device)
    else:
        image_comparison(args.work,paths,args.device)
