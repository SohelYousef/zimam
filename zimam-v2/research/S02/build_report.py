"""Join both fixed runs into a private offline HTML file; no hosted assets."""
from pathlib import Path
import json
import csv

base = Path(__file__).resolve().parent
read = lambda p: json.loads((base/p).read_text(encoding="utf-8"))
sources = read("sources.json")
details = read("data/summary.json")
weights = read("finetune/provenance.json")
labels = read("annotations.json")
payload = {"meta": details, "runs": [], "video": {}, "samples": []}
for key, variant in (("original", "parent_sha256"), ("s02", "candidate_sha256")):
    a = read(f"comparison/{key}-images.json")
    v = read(f"comparison/{key}-video.json")
    assert a["sha256"] == v["sha256"] == weights[variant]
    payload["runs"].append({k:a[k] for k in ("summary","legacy_summary","by_source")})
    for source in details["test"]["videos"]:
        clip=v[source]
        assert len(clip["samples"])==clip["sampled"]
        if source not in payload["video"]:
            payload["video"][source] = {"sampled": clip["sampled"], "frames": clip["frames"],
                                        "stride":clip["stride"],"duration":clip["duration"],"runs":[]}
        row=payload["video"][source]
        assert (row["sampled"],row["frames"],row["stride"]) == (clip["sampled"],clip["frames"],clip["stride"])
        row["runs"].append({"flagged":clip["flagged"],"times":clip["request_times"]})
    for index, res in enumerate(a["rows"]):
        name=res["file"]
        k,i=name[:-4].split("_")
        if key=="original":
            n=int((int(i)+0.5)*sources[k]["frames"]/12)
            payload["samples"].append(dict(file=name, source=k, time=round(n/sources[k]["fps"],2),
                                           refs=res["reference"], runs=[]))
        item=payload["samples"][index]
        assert item["file"]==name and item["refs"]==res["reference"]
        item["runs"].append(dict(boxes=res["predictions"], correct=res["tp"], extra=res["fp"], missed=res["fn"]))
assert len(payload["samples"])==36
html=(base/"comparison-template.html").read_text(encoding="utf-8")
(base/"S02.html").write_text(html.replace("/*DATA*/null",json.dumps(payload,allow_nan=False).replace("<",r"\u003c")),encoding="utf-8")
print("Built S02.html")
