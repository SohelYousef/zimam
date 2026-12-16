"""Extra independent plume boxes over S08. Inspection and review policies are separate."""
from .core import Detection, iou

CLASSES = ("smoke", "steam")
HEIGHT, WIDTH = 22, 36


def make_head():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(768, 96, 1, bias=False), nn.GroupNorm(8, 96), nn.SiLU(),
        nn.Conv2d(96, 96, 3, padding=1, bias=False), nn.GroupNorm(8, 96), nn.SiLU(),
        nn.Conv2d(96, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
        nn.Conv2d(64, 10, 1))


def features(levels):
    import torch
    import torch.nn.functional as F
    return torch.cat([F.normalize(v, dim=1) for v in levels], dim=1)


def decode(outputs, thresholds):
    """Center peak with learned center corrections and width/height in patch units."""
    import torch
    import torch.nn.functional as F
    import numpy as np
    n = len(outputs)
    pred = outputs.reshape(n, 2, 5, HEIGHT, WIDTH)
    prob = pred[:, :, 0].sigmoid()
    peaks = prob * (F.max_pool2d(prob, 3, stride=1, padding=1) == prob)
    scores, inds = peaks.flatten(2).topk(10, dim=2)
    params = pred[:, :, 1:].flatten(3).gather(3, inds[:, :, None].expand(-1, -1, 4, -1))
    output = [[] for _ in range(n)]
    for j, (sc, idx, vec) in enumerate(zip(scores.cpu().numpy(), inds.cpu().numpy(),
                                            params.cpu().numpy(), strict=True)):
        for c, name in enumerate(CLASSES):
            for k, score in enumerate(sc[c]):
                if score < thresholds[c]:
                    break
                y, x = divmod(int(idx[c, k]), WIDTH)
                dx, dy, lw, lh = vec[c, :, k].tolist()
                cx, cy = (x+.5+dx)/WIDTH, (y+.5+dy)/HEIGHT
                w, h = np.exp(np.clip([lw, lh], -3, 4)) / [WIDTH, HEIGHT]
                b = tuple(float(t) for t in np.clip([cx-w/2, cy-h/2, cx+w/2, cy+h/2], 0., 1.))
                if b[2] <= b[0] or b[3] <= b[1]:
                    continue
                if not any(d.label == name and iou(d.box, b) > .35 for d in output[j]):
                    output[j].append(Detection(name, float(score), b))
    return output


def components(z, cutoffs, minimum=2):
    """Connected regions are independent per class, including overlapping plumes."""
    import cv2
    import numpy as np
    out = []
    for i, label in enumerate(CLASSES):
        m = z[i]
        sel = (m >= cutoffs[i]).astype(np.uint8)
        count, ids, stats, _ = cv2.connectedComponentsWithStats(sel, 8)
        for j in range(1, count):
            x, y, w, h, area = map(int, stats[j])
            if area < minimum:
                continue
            score = float(m[ids == j].mean())
            out.append(Detection(label, score, (x/WIDTH, y/HEIGHT, (x+w)/WIDTH, (y+h)/HEIGHT)))
    return sorted(out, key=lambda d: -d.score)


def mask_head():
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(768, 96, 1), nn.GELU(), nn.Dropout2d(.2), nn.Conv2d(96, 2, 1))


CENTER_SHA = "4c994d9bacc8d0f349e9d8f8fe932efc063c3255e0c76ac02179c0b65cf070f2"
MASK_SHA = "328652c1bb9033d630fa095a4f7f0cd6c30560d56d412748e787a8abcf0e7d02"


def load_head(path, digest):
    from .sadeem_data import sha
    from .sadeem_materials import S07_SHA
    from .sadeem_patches import DINO_SHA
    from .sadeem_s08 import FUSION_SHA
    if sha(path) != digest:
        raise ValueError("Unexpected S09 checkpoint")
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (obj["detector"], obj["backbone"], obj["fusion"], tuple(obj["classes"])) != (
            S07_SHA, DINO_SHA, FUSION_SHA, CLASSES):
        raise ValueError("S09 model lineage mismatch")
    return obj


class Inspector:
    """Use S08's frozen feature extractor and spatial classifier to check new proposals."""
    def __init__(self, folder, fusion, device="cpu"):
        self.fusion = fusion
        center = load_head(folder / "plumes.pt", CENTER_SHA)
        masks = load_head(folder / "masks.pt", MASK_SHA)
        self.center = make_head()
        self.center.load_state_dict(center["state"])
        self.center.eval().to(device)
        self.masks = []
        for state in masks["state"]:
            model = mask_head()
            model.load_state_dict(state)
            self.masks.append(model.eval().to(device))
        self.center_cut = center["thresholds"]
        self.mask_cut = masks["thresholds"]

    def predict(self, frames):
        import torch
        from .sadeem_patches import encode
        with torch.inference_mode():
            return self.from_levels(encode(self.fusion.net, frames))

    def from_levels(self, levels):
        import numpy as np
        import torch
        from .sadeem_patches import windows
        from .sadeem_s08 import classify
        with torch.inference_mode():
            x = features(levels)
            centers = decode(self.center(x), self.center_cut)
            masks = torch.stack([head(10*x)[:, i] for i, head in enumerate(self.masks)], 1)
            masks = masks.sigmoid().cpu().numpy()
            groups = []
            for cs, mask in zip(centers, masks, strict=True):
                areas = components(mask, self.mask_cut)
                groups.append([(d, "mask") for d in areas] + [(d, "center") for d in cs])
            count = max(map(len, groups))
            if not count:
                return [[] for _ in groups]
            boxes = [[d.box for d, _ in g] + [(0.,0.,1.,1.)]*(count-len(g)) for g in groups]
            v = windows(levels, np.asarray(boxes)).cpu().numpy()
            prob = classify(self.fusion.params, v, None)[0].reshape(len(groups), count, 3)
            return [[dict(label=d.label, box=list(d.box), origin=kind,
                          spatial=prob[j,k].tolist(), raw=d.score)
                     for k, (d, kind) in enumerate(group)] for j, group in enumerate(groups)]


def rank_regions(rows):
    """Combine local evidence with geometry. Never suppress a different material by IoU."""
    ranked = []
    for row in rows:
        kind, box, v = row["label"], tuple(row["box"]), row["spatial"]
        c = CLASSES.index(kind)
        agreement = any(other["origin"] != row["origin"] and other["label"] == kind
                        and iou(box, other["box"]) >= .25 for other in rows)
        score = .50*row["raw"] + .50*v[c] + (.06 if agreement else 0.)
        ranked.append(Detection(kind, min(score, 1.), box))
    kept = []
    for d in sorted(ranked, key=lambda t: -t.score):
        if not any(k.label == d.label and iou(k.box, d.box) > .32 for k in kept):
            kept.append(d)
    return kept


BOX_THRESHOLD = {"smoke": .75, "steam": .45}
EARLY = .83
MIN_STEAM_AREA = .02


def supported(d):
    x, y, r, b = d.box
    return d.score >= BOX_THRESHOLD[d.label] and (
        d.label != "steam" or (r-x)*(b-y) >= MIN_STEAM_AREA)


def covered_by_primary(d, originals):
    """Keep a secondary steam claim inside existing smoke as a recorded conflict."""
    if d.label != "steam":
        return False
    l, t, r, b = d.box
    for other in originals:
        if other.label not in ("smoke", "flame", "dust"):
            continue
        x, y, u, v = other.box
        common = max(0., min(r, u)-max(l, x)) * max(0., min(b, v)-max(t, y))
        if common >= .65 * (r-l) * (b-t):
            return True
    return False


def separate(rows, originals):
    """Report competing hypotheses separately from independent supplementary boxes."""
    proposed = [d for d in rank_regions(rows) if supported(d)
                and not any(k.label == d.label and iou(k.box, d.box) >= .35 for k in originals)]
    conflicts = [d for d in proposed if covered_by_primary(d, originals)]
    return [d for d in proposed if d not in conflicts], conflicts


def additions(rows, originals):
    return separate(rows, originals)[0]


def extend(baseline, extras, primary, threshold=EARLY):
    """Only high-scoring, small, locally unopposed smoke can enter the persistence rule."""
    out = list(baseline)
    for d in extras:
        if d.label != "smoke" or d.score < threshold:
            continue
        l, t, r, b = d.box
        if (r-l)*(b-t) > .12:
            continue
        if any(iou(k.box, d.box) >= .2 for k in out):
            continue
        if any(k.label in ("steam", "fog", "cloud", "dust") and iou(k.box, d.box) >= .25
               for k in (*primary, *extras)):
            continue
        out.append(Detection("Fire-Smoke", d.score, d.box))
    return out


class PlumeReplay:
    """Reuse one S08 DINO pass per image for local fusion and independent proposals."""
    def __init__(self, folder, fusion, device="cpu"):
        self.fusion = fusion
        self.inspector = Inspector(folder, fusion, device)

    def step(self, mode, now, frame, full, detail, *, moving=None):
        from .sadeem_s08 import select, classify, motion_vector
        from .sadeem_patches import encode, windows
        import torch
        chosen, trace, flames = select(mode, full, detail)
        boxes = [d.box for d in chosen if d.box not in flames]
        with torch.inference_mode():
            levels = encode(self.fusion.net, [frame])
            rows = self.inspector.from_levels(levels)[0]
            vectors = iter(windows(levels, [boxes]).cpu().numpy() if boxes else ())
        evidence = []
        for d in chosen:
            if d.box in flames:
                evidence.append((True, None, None, None))
            else:
                m = motion_vector(mode.motion, d.box)
                a, joint = classify(self.fusion.params, next(vectors), m)
                evidence.append((False, m, a, joint))
        kept, checks = self.fusion.gate.step(now, chosen, evidence)
        primary = [d for d in full if d.score >= mode.threshold]
        extras, conflicts = separate(rows, primary)
        combined = extend(kept, extras, primary + conflicts, threshold=max(EARLY, mode.threshold))
        early = {d.box for d in combined[len(kept):]}
        regions = [dict(label=d.label, score=d.score, box_xyxy=list(d.box),
                        sent_to_review_tracker=d.label == "smoke" and d.box in early)
                   for d in extras]
        events = mode.review.step(now, combined)
        if moving is not None:
            if hasattr(moving, "update_regions"):
                events.extend(moving.update_regions(levels, frame, now, primary, extras, conflicts, events))
            else:
                events.extend(moving.update(levels, frame, now, primary + extras + conflicts, events))
        return events, trace, checks, regions, [
            dict(label=d.label, score=d.score, box_xyxy=list(d.box)) for d in conflicts]


def verify_finished(folder):
    """Verify prior files, model linkage and saved CPU replay timings from the project root."""
    import json
    from pathlib import Path
    from .sadeem_data import sha
    from .sadeem_s08 import FUSION_SHA, load_params
    from .sadeem_patches import DINO_SHA
    from .sadeem_materials import S07_SHA

    def read(path):
        return json.loads(path.read_text("utf8"))

    def check(path, expected):
        if sha(path) != expected:
            raise ValueError(f"Unexpected digest for {path}")

    previous = read(folder / "previous.json")
    copies = read(folder / "backup-hashes.json")
    for name, digest in previous.items():
        check(Path(name), digest)
    for name, digest in copies.items():
        check(folder / "backups" / name, digest)
    chosen = folder / "selected"
    load_head(chosen / "plumes.pt", CENTER_SHA)
    load_head(chosen / "masks.pt", MASK_SHA)
    load_params(chosen / "fusion.npz")
    check(chosen / "dino/model.safetensors", DINO_SHA)
    check(chosen / "detector.pt", S07_SHA)
    for filename in ("summary.json", "masks.json"):
        check(folder / "learn/data.json", read(folder / "head" / filename)["index"])
    data = read(folder / "results.json")
    if (data["heads"] != [CENTER_SHA, MASK_SHA] or data["fusion"] != FUSION_SHA
            or len(data["versions"]) != 9 or len(data["clips"]) != 27):
        raise ValueError("S09 comparison is incomplete or uses a different checkpoint")
    for key, row in data["clips"].items():
        log = read(folder / "final" / (key+".json"))
        check(Path(log["path"]), row["sha256"])
        for name in data["versions"]:
            records = log["results"][name]
            brief = row["versions"][name]
            if len(records) != brief["count"] or records and records[0]["time_s"] != brief["time"]:
                raise ValueError(f"Inconsistent summary for {key} / {name}")
    for key in ("H01", "W12", "IG1", "IG4", "AZ2", "G03"):
        file = folder / f"run-{key}.jsonl"
        replay = [json.loads(s) for s in file.read_text("utf8").splitlines()]
        log = read(folder / "final" / (key+".json"))
        if (replay[-1]["event"] != "replay_finished" or replay[0]["center_sha256"] != CENTER_SHA
                or replay[0]["mask_sha256"] != MASK_SHA
                or replay[-1]["sampled"] != len(log["samples"])
                or [r["time_s"] for r in replay if r["event"] == "review_requested"]
                != [r["time_s"] for r in log["results"]["S09"]]):
            raise ValueError(f"CPU replay mismatch in {key}")
    return dict(previous=len(previous), backups=len(copies), videos=27, versions=9, cpu_replays=6)


if __name__ == "__main__":
    from pathlib import Path
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", required=True, action="store_true")
    print(verify_finished(parser.parse_args().folder))
