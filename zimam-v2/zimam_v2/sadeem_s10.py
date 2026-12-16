"""S10 replay-only candidate. Camera compensation and an optional first review."""
from dataclasses import dataclass
from math import isfinite
from .core import Detection, iou
from .sadeem_s09 import MASK_SHA, features, mask_head, WIDTH, HEIGHT

MIST_SHA = "c4f989d3bc56f8a055169a062b75b1205abd05f6f27ec2f05bf5afccfe057bbb"
MIN_PATCHES = 6
CONTEXT_SHA = "f235ea6914ae32d6a73fea9f878496090ea5b2050b4128e733deb492fdf84653"


class Context:
    """Similarity to training images, used only for the early review branch."""
    def __init__(self, folder, device="cpu"):
        import numpy as np
        import torch
        from .sadeem_data import sha
        path = folder / "context.npz"
        if sha(path) != CONTEXT_SHA:
            raise ValueError("Unexpected S10 reference set")
        with np.load(path, allow_pickle=False) as file:
            if str(file["mist"]) != MIST_SHA:
                raise ValueError("Unexpected S10 parent")
            self.refs = [torch.from_numpy(file[k]).to(device) for k in ("positive", "negative")]

    def compare(self, levels):
        import torch.nn.functional as F
        x = F.normalize(features(levels).mean((2, 3)), dim=1)
        a, b = [(x @ refs.T).topk(4).values.mean(1).cpu().tolist() for refs in self.refs]
        return [dict(similarity=u, margin=u-v) for u, v in zip(a, b, strict=True)]


def localize(mask, cut):
    """Detect on the full component. Trim diffuse edges around its high response core."""
    import cv2
    import numpy as np
    count, ids, stats, _ = cv2.connectedComponentsWithStats((mask >= cut).astype("uint8"), 8)
    out = []
    for j in range(1, count):
        x, y, w, h, area = map(int, stats[j])
        if area < MIN_PATCHES:
            continue
        region = ids == j
        score = float(mask[region].mean())
        yy, xx = np.where(region & (mask >= max(.68, score)))
        if len(xx) >= MIN_PATCHES:
            left, top = int(xx.min()), int(yy.min())
            right, bottom = int(xx.max()+1), int(yy.max()+1)
        else:
            left, top, right, bottom = x, y, x+w, y+h
        box = (left/WIDTH, top/HEIGHT, right/WIDTH, bottom/HEIGHT)
        out.append(Detection("smoke", score, box))
    return sorted(out, key=lambda d: -d.score)


class Mist:
    def __init__(self, folder, params, device="cpu", *, ablate=False):
        from .sadeem_data import sha
        from .sadeem_patches import DINO_SHA
        import torch
        path = folder / "mist.pt"
        if sha(path) != MIST_SHA:
            raise ValueError("Unexpected S10 smoke checkpoint")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["parent"] != MASK_SHA or data["backbone"] != DINO_SHA:
            raise ValueError("S10 model lineage mismatch")
        self.cut = data["threshold"]
        self.params = params
        self.model = mask_head()
        if ablate:
            from .sadeem_s09 import load_head
            data["state"] = load_head(folder / "masks.pt", MASK_SHA)["state"][0]
        self.model.load_state_dict(data["state"])
        self.model.eval().to(device)

    def predict(self, levels):
        """Keep the S08 classifier separate from the fine-tuned patch score."""
        import numpy as np
        import torch
        from .sadeem_s08 import classify
        from .sadeem_patches import windows
        with torch.inference_mode():
            prob = self.model(features(levels)*10).sigmoid().cpu().numpy()
            groups = [localize(row[0], self.cut) for row in prob]
            count = max(map(len, groups))
            if not count:
                return groups
            boxes = [[d.box for d in group]+[(0., 0., 1., 1.)]*(count-len(group))
                     for group in groups]
            evidence = windows(levels, np.asarray(boxes)).cpu().numpy()
            scores = classify(self.params, evidence, None)[0].reshape(len(groups), count, 3)
            return [[dict(box=d.box, raw=d.score, spatial=scores[i, j].tolist())
                     for j, d in enumerate(group)] for i, group in enumerate(groups)]


def estimate(previous, current):
    """Try sparse flow, then descriptor matching for large jumps at low frame rates."""
    if previous is None:
        return None
    result = _flow(previous, current)
    if result is not None:
        return dict(**result, method="LK")
    import cv2
    import numpy as np
    sift = cv2.SIFT_create(nfeatures=520, contrastThreshold=.018)
    u, x = sift.detectAndCompute(previous, None)
    v, y = sift.detectAndCompute(current, None)
    if len(u) < 12 or len(v) < 12:
        return None
    pairs = cv2.BFMatcher().knnMatch(x, y, k=2)
    matches = [a for a, b in pairs if a.distance < .74*b.distance]
    if len(matches) < 12:
        return None
    src = np.float32([u[m.queryIdx].pt for m in matches])
    dst = np.float32([v[m.trainIdx].pt for m in matches])
    result = _fit(previous, src, dst)
    return dict(**result, method="SIFT") if result else None


def _flow(previous, current):
    import cv2
    import numpy as np
    if previous is None:
        return None
    pts = cv2.goodFeaturesToTrack(previous, 240, .012, 7, blockSize=5)
    if pts is None or len(pts) < 12:
        return None
    options = dict(winSize=(21, 21), maxLevel=3)
    dest, a, _ = cv2.calcOpticalFlowPyrLK(previous, current, pts, None, **options)
    back, b, _ = cv2.calcOpticalFlowPyrLK(current, previous, dest, None, **options)
    good = (a & b).ravel().astype(bool) & (np.linalg.norm(pts-back, axis=2).ravel() < 1.5)
    src, dst = pts[good, 0], dest[good, 0]
    return _fit(previous, src, dst)


def _fit(previous, src, dst):
    import cv2
    import numpy as np
    if len(src) < 12:
        return None
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                              ransacReprojThreshold=2.5, maxIters=400)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    h, w = previous.shape
    inliers = src[mask.ravel() > 0]
    if (len(inliers) < 12 or len(inliers)/len(src) < .55
            or min(np.ptp(inliers, axis=0) / [w, h]) < .22
            or not .78 < np.linalg.norm(matrix[0, :2]) < 1.28):
        return None
    norm = matrix * np.array([w, h, 1]) / np.array([[w], [h]])
    delta = norm @ [.5, .5, 1] - .5
    if np.linalg.norm(delta) > .42:
        return None
    return dict(matrix=norm.tolist(), support=len(inliers), shift=float(np.linalg.norm(delta)))


class Camera:
    def __init__(self):
        self.previous = None

    def update(self, frame):
        import cv2
        small = cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        motion = estimate(self.previous, gray)
        self.previous = gray
        return motion


def project(box, matrix):
    """Transport all four corners, then clip to the visible image."""
    l, t, r, b = box
    bounds = []
    for a, c, d in matrix:
        coords = [a*x+c*y+d for x in (l, r) for y in (t, b)]
        low, high = max(0., min(coords)), min(1., max(coords))
        if low >= high:
            return None
        bounds.append((low, high))
    return bounds[0][0], bounds[1][0], bounds[0][1], bounds[1][1]


@dataclass
class _Track:
    number: int
    box: tuple
    first: float
    last: float
    hits: int = 1
    missed: int = 0
    strength: float = 0.


def _conflict(box, materials):
    left, top, right, bottom = box
    for other in materials:
        if other.label not in ("steam", "fog", "cloud", "dust"):
            continue
        x, y, r, b = other.box
        common = max(0., min(right, r)-max(left, x))*max(0., min(bottom, b)-max(top, y))
        if common >= .25*(right-left)*(bottom-top):
            return True
    return False


def pale_regions(frame, rows):
    """Restrict broad mask boxes to connected, bright, low-contrast white or cool haze."""
    import cv2
    import numpy as np
    if not rows:
        return []
    grid = (WIDTH, HEIGHT)
    small = cv2.resize(frame, (6*WIDTH, 6*HEIGHT), interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(cv2.resize(small.astype("float32"), grid,
                                            interpolation=cv2.INTER_AREA))
    dark = cv2.erode(small.min(2), np.ones((5, 5), "uint8"))
    floor = cv2.resize(dark.astype("float32"), grid, interpolation=cv2.INTER_AREA)
    haze = floor + 3*(blue-green) + .6*(blue-red)
    pale = ((haze >= 126) & (blue >= green-1) & (blue >= red+1)) | (
        (floor > 165) & (blue >= green-4) & (blue > red-5))
    kernel = np.ones((3, 3), "uint8")
    area = cv2.morphologyEx(pale.astype("uint8"), cv2.MORPH_CLOSE, kernel)
    out = []
    for row in rows:
        l, t, r, b = np.rint(np.array(row["box"])*[WIDTH, HEIGHT, WIDTH, HEIGHT]).astype(int)
        if (r-l)*(b-t) < WIDTH*HEIGHT*.22:
            out.append(row)
            continue
        count, ids, stats, _ = cv2.connectedComponentsWithStats(area[t:b, l:r], 8)
        for j in range(1, count):
            x, y, w, h, size = map(int, stats[j])
            observed = int(np.count_nonzero(pale[t:b, l:r] & (ids == j)))
            if size < 15 or observed < 12 or min(w, h) < 2:
                continue
            box = ((l+x)/WIDTH, (t+y)/HEIGHT, (l+x+w)/WIDTH, (t+y+h)/HEIGHT)
            out.append(dict(row, box=box, support=observed))
    return out


def proposals(rows, context, materials, score):
    """Restrict acceleration to familiar smoke scenes. Keep the normal S09 path independent."""
    if context["similarity"] < .75 or context["margin"] < -.045:
        return []
    out = []
    for row in rows:
        d = Detection("smoke", row["raw"], tuple(row["box"]))
        if d.score < max(score, .54) or _conflict(d.box, materials):
            continue
        if row["spatial"][1] >= (.80 if context["margin"] >= .015 else .60):
            continue
        if context["margin"] < .015 and d.score < .72:
            continue
        if row.get("support", 0) >= 36:
            d = Detection(d.label, min(1., d.score+.07), d.box)
        if not any(iou(d.box, other.box) > .5 for other in out):
            out.append(d)
    return sorted(out, key=lambda d: -d.score)


class Tracker:
    """Each proposal can advance one identity. Predictions alone never count as hits."""
    def __init__(self, policy):
        self.policy = policy
        self.tracks = []
        self.number = 0
        self.now = None

    def step(self, now, motion, detections):
        if not isfinite(now) or now < 0 or (self.now is not None and now <= self.now):
            raise ValueError("Invalid tracker timestamp")
        available = []
        if motion and self.now is not None and now-self.now <= self.policy.max_gap_s:
            for tr in self.tracks:
                box = project(tr.box, motion["matrix"])
                if box is not None and now-tr.last <= self.policy.forget_s:
                    tr.box = box
                    available.append(tr)
        self.now = now
        current, observed = [], []
        for d in detections:
            if d.label != "smoke":
                continue
            best = max(available, key=lambda tr: iou(tr.box, d.box), default=None)
            overlap = iou(best.box, d.box) if best else 0.
            previous = None
            if best is not None and overlap >= self.policy.overlap:
                available.remove(best)
                previous = best.strength
                best.box, best.last = d.box, now
                best.hits += 1
                best.missed = 0
            else:
                self.number += 1
                best = _Track(self.number, d.box, now, now)
                overlap = 0.
            best.strength = d.score
            current.append(best)
            confirmed = (previous is not None and (previous+d.score)/2 >= .64
                         and best.hits >= max(2, self.policy.hits-1))
            observed.append(dict(track_id=best.number, label="smoke", box_xyxy=list(d.box),
                                 score=d.score, first_seen_s=round(best.first, 4), hits=best.hits,
                                 projected_iou=overlap, confirmed=confirmed))
        for tr in available:
            if not tr.missed:
                tr.missed = 1
                current.append(tr)
        self.tracks = current
        return observed


class FirstReview:
    """One accelerated initial request. Preserve and count every ordinary S09 request."""
    def __init__(self, engine):
        self.engine = engine
        self.tracker = Tracker(engine.policy)
        self.started = False
        self.open = None

    def close(self, kind, now):
        if self.open is None:
            return []
        event = dict(self.open, event=kind, time_s=round(now, 4))
        self.open = None
        return [event]

    def step(self, now, motion, rows, context, materials, regular):
        detections = proposals(rows, context, materials, self.engine.policy.score)
        tracks = self.tracker.step(now, motion, detections)
        requested = any(e["event"] == "review_requested" for e in regular)
        self.started |= requested
        events = []
        if self.open:
            tr = next((r for r in tracks if r["track_id"] == self.open["track_id"]), None)
            if tr:
                self.open = dict(self.open, last_seen_s=round(now, 4),
                                 box_xyxy=tr["box_xyxy"], score=round(tr["score"], 5))
            elif not any(t.number == self.open["track_id"] for t in self.tracker.tracks):
                events.extend(self.close("evidence_lost", now))
        if not self.started:
            tr = next((r for r in tracks if r["confirmed"]), None)
            if tr:
                engine = self.engine
                self.started = True
                self.open = dict(event="review_requested", route="motion_first",
                                 case_id=engine.session+"-early", track_id=tr["track_id"],
                                 module=engine.module, source=engine.source, label="Fire-Smoke",
                                 time_s=round(now, 4), first_seen_s=tr["first_seen_s"],
                                 last_seen_s=round(now, 4), score=round(tr["score"], 5),
                                 box_xyxy=tr["box_xyxy"])
                events.append(self.open)
        return tracks, events

    def finish(self, failed=False):
        return self.close("source_error" if failed else "source_ended", self.tracker.now)


class MovingSmoke:
    def __init__(self, folder, engine, fusion):
        self.camera = Camera()
        self.context = Context(folder)
        self.mist = Mist(folder, fusion.params)
        self.review = FirstReview(engine)
        self.trace = None

    def update(self, levels, frame, now, materials, regular):
        import torch
        with torch.inference_mode():
            rows = self.mist.predict(levels)[0]
            context = self.context.compare(levels)[0]
        motion = self.camera.update(frame)
        tracks, events = self.review.step(now, motion, pale_regions(frame, rows),
                                         context, materials, regular)
        self.trace = dict(camera=motion, context=context, regions=tracks)
        return events


def verify_finished(folder):
    """Check immutable earlier files, weights, split, replay timestamps and summaries."""
    from pathlib import Path
    import json
    from .sadeem_compare import read, sha
    from .sadeem_s08 import load_params
    from .sadeem_s09 import load_head, CENTER_SHA
    from .sadeem_patches import DINO_SHA
    from .sadeem_materials import S07_SHA

    def check(path, digest):
        if sha(path) != digest:
            raise ValueError(f"Digest mismatch in {path}")

    previous = read(folder / "previous.json")
    backup = read(folder / "backup-hashes.json")
    for name, digest in previous.items():
        check(Path(name), digest)
    for name, digest in backup.items():
        check(folder / "backups" / name, digest)
    chosen = folder / "selected"
    check(chosen / "detector.pt", S07_SHA)
    check(chosen / "dino/model.safetensors", DINO_SHA)
    load_head(chosen / "plumes.pt", CENTER_SHA)
    load_head(chosen / "masks.pt", MASK_SHA)
    Mist(chosen, load_params(chosen / "fusion.npz"))
    Context(chosen)
    fit = read(folder / "train/fit.json")
    if fit["sha256"] != MIST_SHA or fit["parent"] != MASK_SHA:
        raise ValueError("Unexpected training lineage")
    check(folder / "train/labels.json", fit["new"])
    check(folder.parent / "S09/learn/data.json", fit["index"])
    training = read(folder / "train/manifest.json")
    check(folder / "train/new.npy", training["features"])
    data = read(folder / "results.json")
    if (data["mist"] != MIST_SHA or data["context"] != CONTEXT_SHA
            or len(data["versions"]) != 10 or len(data["clips"]) != 34):
        raise ValueError("Incomplete S10 comparison")
    replays = ("IG4", "S7", "RAW2", "RAW3", "EDGE2", "NX2", "NX3", "MEADOW", "RIVER")
    total, differences = 0, {}
    for key, item in data["clips"].items():
        log = read(folder / "release" / (key+".json"))
        check(Path(log["path"]), item["sha256"])
        if (item["sha256"] in training["sources"].values()) != (item["kind"] == "training"):
            raise ValueError(f"Unexpected training split in {key}")
        if log["sha256"] != item["sha256"] or len(log["samples"]) != item["n"]:
            raise ValueError(f"Unexpected input in {key}")
        total += item["n"]
        parent = read(Path(log["source_log"]))
        for version in data["versions"]:
            requests = log["results"][version]
            if version != "S10" and requests != parent["results"][version]:
                raise ValueError(f"Mismatch for {key} / {version}")
            brief = item["versions"][version]
            if len(requests) != brief["count"] or requests and requests[0]["time_s"] != brief["time"]:
                raise ValueError(f"Summary mismatch for {key} / {version}")
        if key in replays:
            path = folder / "cpu" / (key+".jsonl")
            rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
            times = [r["time_s"] for r in rows if r["event"] == "review_requested"]
            if (rows[-1]["event"] != "replay_finished" or rows[0]["mist_sha256"] != MIST_SHA
                    or rows[0]["references_sha256"] != CONTEXT_SHA
                    or rows[-1]["sampled"] != item["n"]
                    or times != [r["time_s"] for r in log["results"]["S10"]]):
                raise ValueError(f"CPU timing mismatch for {key}")
            tracks = [r for r in rows if r["event"] == "smoke_tracks"]
            # Report numerical differences separately. Track numbering is stream-local.
            diff = [a["frame"] for a, b in zip(tracks, log["samples"], strict=True)
                    if a["frame"] != b["frame"] or len(a["regions"]) != len(b["S10"])]
            if diff:
                differences[key] = diff
    return dict(previous=len(previous), backups=len(backup), versions=len(data["versions"]),
                clips=len(data["clips"]), samples=total, cpu_replays=len(replays),
                track_count_differences=differences)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true", required=True)
    print(verify_finished(parser.parse_args().folder))
