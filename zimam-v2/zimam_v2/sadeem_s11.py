"""S11. Consolidated smoke observations and camera-relative tracking for offline replay."""
from dataclasses import dataclass
from math import isfinite
from .core import iou
from .sadeem_s09 import WIDTH, HEIGHT
from .sadeem_s10 import (MIST_SHA, CONTEXT_SHA, Context, Mist, estimate,
                         pale_regions, project, proposals)


def pooled(x, boxes):
    """Same local and image means on cached training patches and live DINO features."""
    import numpy as np
    y, u = np.mgrid[:HEIGHT, :WIDTH] + .5
    def unit(v):
        return v / max(float(np.linalg.norm(v)), 1.e-6)
    avg = x.mean(axis=(1, 2))
    result = []
    for l, t, r, b in boxes:
        cx, cy = WIDTH*(l+r)/2, HEIGHT*(t+b)/2
        mask = ((abs(u-cx) <= max(.51, .5*WIDTH*(r-l))) &
                (abs(y-cy) <= max(.51, .5*HEIGHT*(b-t))))
        local = x[:, mask].mean(axis=1)
        result.append(np.concatenate([unit(local), .4*unit(local-avg), .4*unit(avg)]))
    return np.asarray(result, dtype="float32")


QUALITY_SHA = "0d3f451f9033b5ca4fa981946b82375f1434678b4d3e0e2f68785a74b4253a09"


class Quality:
    """Independent smoke check, reusing features already computed by the parent."""
    def __init__(self, folder):
        from .sadeem_data import sha
        import numpy as np
        file = folder / "quality.npz"
        if sha(file) != QUALITY_SHA:
            raise ValueError("Unexpected S11 verifier")
        with np.load(file, allow_pickle=False) as data:
            if str(data["mist"]) != MIST_SHA or str(data["context"]) != CONTEXT_SHA:
                raise ValueError("S11 training lineage mismatch")
            self.coef = data["coef"]
            self.cut = float(data["cut"])

    def score(self, features, candidates):
        import numpy as np
        if not candidates:
            return []
        rows = pooled(features, [d["box"] for d in candidates])
        z = rows @ self.coef[:-1] + self.coef[-1]
        return [dict(row, quality=float(s)) for row, s in
                zip(candidates, 1/(1+np.exp(-np.clip(z, -60, 60))), strict=True)]


def candidates(observations, materials, extras=()):
    """Preserve provenance while combining S10 tracks and the earlier spatial detectors."""
    out = [dict(box=list(d.box), score=d.score, origin="mask") for d in observations]
    for d in materials:
        if d.label == "smoke":
            out.append(dict(box=list(d.box), score=d.score, origin="detector"))
    for d in extras:
        if d.label == "smoke":
            out.append(dict(box=list(d.box), score=d.score, origin="supplement"))
    return out


def wide_registration(previous, current):
    """Match wide pans with subpixel descriptors. Reject unrelated views and local motion."""
    import cv2
    import numpy as np
    if previous is None:
        return None
    h, w = current.shape
    sift = cv2.SIFT_create(nfeatures=1150, contrastThreshold=.014)
    kp, a = sift.detectAndCompute(previous, None)
    kq, b = sift.detectAndCompute(current, None)
    if a is None or b is None or min(len(a), len(b)) < 14:
        return None
    matcher = cv2.BFMatcher()
    def nearest(x, y):
        return {m.queryIdx:m.trainIdx for m, n in matcher.knnMatch(x, y, k=2)
                if m.distance < .83*n.distance}
    forward, reverse = nearest(a, b), nearest(b, a)
    pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if len(pairs) < 10:
        return None
    u = np.float32([kp[i].pt for i, _ in pairs])
    v = np.float32([kq[j].pt for _, j in pairs])
    mat, good = cv2.estimateAffinePartial2D(u, v, method=cv2.RANSAC,
                                            ransacReprojThreshold=3.5, maxIters=600)
    if mat is None or not np.isfinite(mat).all():
        return None
    src = u[good.ravel() > 0]
    if (len(src) < 10 or len(src) < .42*len(u)
            or min(np.ptp(src, axis=0)/[w, h]) < .16
            or not .72 <= np.linalg.norm(mat[0, :2]) <= 1.36):
        return None
    norm = mat * [w, h, 1] / np.array([[w], [h]])
    shift = float(np.linalg.norm(norm @ [.5, .5, 1] - .5))
    if shift > .68:
        return None
    return dict(matrix=norm.tolist(), support=len(src), shift=shift, method="wide-SIFT")


class Camera:
    def __init__(self):
        self.last = None
        self.large = None

    def update(self, frame):
        import cv2
        small = cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        motion = estimate(self.last, gray)
        large = cv2.cvtColor(cv2.resize(frame, (576, 324), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
        if motion is None and self.large is not None:
            motion = wide_registration(self.large, large)
        self.last, self.large = gray, large
        return motion


def select_device(value):
    if value not in ("auto", "cpu", "cuda"):
        raise ValueError("S11 device must be cpu, cuda or auto")
    if value == "cpu":
        return value
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if value == "cuda":
        raise ValueError("CUDA unavailable. Use --device cpu or --device auto")
    return "cpu"


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def affinity(a, b):
    """Mix overlap with containment when a plume changes apparent size."""
    u = iou(a, b)
    if not u:
        return 0.
    common = u*(area(a)+area(b))/(1+u)
    return .67*u + .33*common/min(area(a), area(b))


def duplicates(a, b):
    return iou(a, b) >= .34 or (affinity(a, b) >= .49 and
                               min(area(a), area(b)) >= .24*max(area(a), area(b)))


@dataclass
class Active:
    number: int
    box: tuple
    first: float
    last: float
    score: float
    hits: int = 1
    missed: int = 0


class StableTracker:
    """Match globally in descending affinity order, once per observation and identity."""
    def __init__(self, policy, cut):
        self.policy = policy
        self.cut = cut
        self.now = None
        self.number = 0
        self.tracks = []

    def step(self, now, motion, rows):
        if not isfinite(now) or now < 0 or self.now is not None and now <= self.now:
            raise ValueError("Invalid S11 timestamp")
        previous = {}
        if motion and self.now is not None and now-self.now <= self.policy.max_gap_s:
            for tr in self.tracks:
                b = project(tr.box, motion["matrix"])
                if b is not None and now-tr.last <= self.policy.forget_s:
                    previous[tr.number] = (tr, b)
        self.now = now
        kept = []
        for r in sorted(rows, key=lambda x: -(.55*x["quality"]+.45*x["score"])):
            if r["score"] < self.policy.score or not should_display(r):
                continue
            if r["quality"] < self.cut and not broad_plume(r) and not (
                    r["quality"] >= .32 and any(affinity(r["box"], b) >= .35
                                               for _, b in previous.values())):
                continue
            if not any(duplicates(r["box"], a["box"]) for a in kept):
                kept.append(r)
        pairs = []
        for j, r in enumerate(kept):
            for number, (tr, predicted) in previous.items():
                ov = affinity(r["box"], predicted)
                if ov >= self.policy.overlap:
                    pairs.append((ov-.04*tr.missed, number, j))
        matched = {}
        for _, number, j in sorted(pairs, reverse=True):
            if number in previous and j not in matched:
                matched[j] = previous.pop(number)
        current, visible = [], []
        for j, r in enumerate(kept):
            box, strength = tuple(map(float, r["box"])), float(r["score"])
            overlap = 0.
            confirmed = False
            if j in matched:
                tr, projected = matched[j]
                overlap = iou(projected, box)
                tr.hits += 1
                # Limit sudden full-frame expansion when a weak mask absorbs the background.
                # The output must still be supported by this frame's observation.
                if (r["origin"] == "mask" and r["quality"] < self.cut and tr.hits >= 3
                        and area(box) > .80 and area(box) > 2*area(projected) and overlap > .20):
                    box = tuple(.30*x+.70*y for x, y in zip(box, projected, strict=True))
                elif overlap > .48:
                    box = tuple(.84*x+.16*y for x, y in zip(box, projected, strict=True))
                confirmed = (not tr.missed and tr.hits >= max(2, self.policy.hits-1)
                             and (strength+tr.score)/2 >= .64)
                tr.box, tr.last, tr.score, tr.missed = box, now, strength, 0
            else:
                self.number += 1
                tr = Active(self.number, box, now, now, strength)
            current.append(tr)
            visible.append(dict(track_id=tr.number, label="smoke", box_xyxy=list(box),
                                score=strength, quality=r["quality"], origin=r["origin"],
                                first_seen_s=round(tr.first, 4), hits=tr.hits,
                                projected_iou=float(overlap), confirmed=bool(confirmed),
                                early_eligible=bool(confirmed and eligible(r, tr))))
        for tr, b in previous.values():
            if tr.missed < 1:
                tr.box, tr.missed = b, tr.missed+1
                current.append(tr)
        self.tracks = current
        return visible

def broad_plume(r):
    # The independent verifier often misses translucent smoke over treetops.
    # S10's contextual mask already passed appearance and material checks.
    l, t, u, v = r["box"]
    return r["origin"] == "mask" and u-l >= .22 and area(r["box"]) >= .07


def should_display(r):
    # Edge fragments are easily confused with visible camera hardware.
    l, t, u, v = r["box"]
    side = l < .01 or u > .99
    if side and u-l < .2 and r["origin"] == "mask":
        return False
    if r["origin"] == "supplement" and r["score"] < .80 and r["quality"] < .88:
        return False
    return True


def eligible(r, track):
    """Accelerate only a verified S10 mask. Baseline review remains independent."""
    l, t, u, v = r["box"]
    if r["origin"] != "mask":
        return False
    if (l < .01 or u > .99) and u-l < .22:
        return False
    return r["quality"] >= .6 or (broad_plume(r) and area(r["box"]) >= .17
                                  and track.hits >= 3 and r["quality"] >= .08)

class StableReview:
    """One optional early case. Existing review requests and non-smoke materials stay intact."""
    def __init__(self, engine, cut):
        self.engine = engine
        self.tracker = StableTracker(engine.policy, cut)
        self.started = False
        self.open = None

    def close(self, reason):
        if not self.open:
            return []
        event = dict(self.open, event=reason, time_s=round(self.tracker.now, 4))
        self.open = None
        return [event]

    def finish(self, failed=False):
        return self.close("source_error" if failed else "source_ended")

    def step(self, now, motion, rows, regular):
        tracks = self.tracker.step(now, motion, rows)
        self.started |= any(e["event"] == "review_requested" for e in regular)
        events = []
        if self.open:
            tr = next((r for r in tracks if r["track_id"] == self.open["track_id"]), None)
            if tr:
                self.open = dict(self.open, last_seen_s=round(now, 4),
                                 box_xyxy=tr["box_xyxy"], score=round(tr["score"], 5))
            elif not any(t.number == self.open["track_id"] for t in self.tracker.tracks):
                events.extend(self.close("evidence_lost"))
        if not self.started:
            tr = next((r for r in tracks if r["early_eligible"]), None)
            if tr:
                engine = self.engine
                self.started = True
                self.open = dict(event="review_requested", route="verified_motion",
                                 case_id=engine.session+"-early", track_id=tr["track_id"],
                                 module=engine.module, source=engine.source, label="Fire-Smoke",
                                 time_s=round(now, 4), first_seen_s=tr["first_seen_s"],
                                 last_seen_s=round(now, 4), score=round(tr["score"], 5),
                                 box_xyxy=tr["box_xyxy"])
                events.append(self.open)
        return tracks, events


class StableSmoke:
    def __init__(self, folder, engine, fusion, device):
        self.camera = Camera()
        self.context = Context(folder, device)
        self.mist = Mist(folder, fusion.params, device)
        self.quality = Quality(folder)
        self.review = StableReview(engine, self.quality.cut)
        self.trace = None

    def update_regions(self, levels, frame, now, primary, extras, conflicts, regular):
        from .sadeem_s09 import features
        import torch
        with torch.inference_mode():
            regions = pale_regions(frame, self.mist.predict(levels)[0])
            context = self.context.compare(levels)[0]
            obs = proposals(regions, context, primary + extras + conflicts, self.review.engine.policy.score)
            rows = candidates(obs, primary, extras)
            if rows:
                rows = self.quality.score(features(levels)[0].cpu().numpy(), rows)
        motion = self.camera.update(frame)
        tracks, events = self.review.step(now, motion, rows, regular)
        self.trace = dict(camera=motion, context=context, regions=tracks,
                          proposals=len(rows), retained=len(tracks))
        return events


def verify_finished(folder):
    """Check all eleven versions, the frozen bundle and paired end-to-end replay timings."""
    import json
    from pathlib import Path
    from .sadeem_compare import read, sha
    from .sadeem_materials import S07_SHA
    from .sadeem_patches import DINO_SHA
    from .sadeem_s08 import load_params
    from .sadeem_s09 import CENTER_SHA, MASK_SHA, load_head

    def check(file, digest):
        if sha(file) != digest:
            raise ValueError(f"Digest mismatch for {file}")

    prior = read(folder / "previous.json")
    copies = read(folder / "backup-hashes.json")
    for f, digest in prior.items():
        check(Path(f), digest)
    for f, digest in copies.items():
        check(folder / "backups" / f, digest)
    chosen = folder / "selected"
    check(chosen / "detector.pt", S07_SHA)
    check(chosen / "dino/model.safetensors", DINO_SHA)
    load_head(chosen / "plumes.pt", CENTER_SHA)
    load_head(chosen / "masks.pt", MASK_SHA)
    Mist(chosen, load_params(chosen / "fusion.npz"))
    Context(chosen)
    Quality(chosen)
    fit = read(folder / "quality.json")
    check(folder.parent / "S10/train/labels.json", fit["extra"])
    check(folder.parent / "S09/learn/data.json", fit["base"])
    d = read(folder / "results.json")
    if (len(d["clips"]) != 40 or len(d["versions"]) != 11 or
            d["quality"] != QUALITY_SHA or fit["sha256"] != QUALITY_SHA):
        raise ValueError("S11 comparison incomplete")
    total = 0
    for key, summary in d["clips"].items():
        log = read(folder / "release" / (key+".json"))
        parent = read(Path(log["origin"]))
        check(Path(log["path"]), summary["sha256"])
        total += len(log["samples"])
        if (log["sha256"] != summary["sha256"] or len(log["samples"]) != summary["n"]
                or parent["sha256"] != summary["sha256"]):
            raise ValueError(f"Bad video metadata for {key}")
        for ver in d["versions"]:
            requests = log["results"][ver]
            brief = summary["versions"][ver]
            if ver != "S11" and requests != parent["results"][ver]:
                raise ValueError(f"Prior requests changed at {key} {ver}")
            if len(requests) != brief["count"] or requests and requests[0]["time_s"] != brief["time"]:
                raise ValueError(f"Inconsistent requests for {key} {ver}")
        for version in ("S10", "S11"):
            n = sum(len(s[version]) for s in log["samples"])
            if summary["metrics"][version]["boxes"] != n:
                raise ValueError(f"Incorrect box count for {key}")
    bench = folder / "bench"
    files = sorted(bench.glob("*-events.jsonl"))
    if len(files) < 10:
        raise ValueError("Missing end-to-end timing runs")
    mismatches = {}
    for f in files:
        rows = [json.loads(line) for line in f.read_text("utf8").splitlines()]
        meta = read(bench / (f.name.removesuffix("-events.jsonl")+".json"))
        k, ver = meta["key"], meta["version"]
        clip = read(folder / "release" / (k+".json"))
        if (rows[-1]["event"] != "replay_finished" or rows[-1]["sampled"] != len(clip["samples"])
                or ver == "S11" and rows[0]["quality_sha256"] != QUALITY_SHA):
            raise ValueError(f"Replay did not complete as expected in {f}")
        times = [e["time_s"] for e in rows if e["event"] == "review_requested"]
        if times != meta["requests"]:
            raise ValueError(f"Timing log mismatch in {f}")
        wanted = [r["time_s"] for r in clip["results"][ver]]
        if times != wanted:
            mismatches[f.name] = dict(reference=wanted, measured=times)
    return dict(versions=len(d["versions"]), clips=len(d["clips"]), samples=total,
                previous=len(prior), backups=len(copies), timed=len(files),
                review_time_differences=mismatches)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true", required=True)
    print(verify_finished(parser.parse_args().folder))
