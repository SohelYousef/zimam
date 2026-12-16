"""Causal plume verification on the independent boxes from S07."""
from .sadeem_materials import fire_candidates
from .sadeem_motion import choose, directional_only

CLASSES = ("smoke", "steam", "obscurant")
MOTION = ("local", "surround", "flow", "rise", "expansion")


def select(mode, full, detail):
    """Reproduce S07's candidate set, retaining the original class per box."""
    chosen, trace = directional_only(*choose(
        mode.motion, fire_candidates(full), fire_candidates(detail), mode.threshold))
    flames = {d.box for d in (*full, *detail) if d.label == "flame"}
    return chosen, trace, flames


def central(box):
    # Local motion contrast requires a surrounding ring even for large boxes.
    x, y, r, b = box
    dx, dy = min(.14, (r-x)/2), min(.14, (b-y)/2)
    cx, cy = (r+x)/2, (b+y)/2
    return (max(0., cx-dx), max(0., cy-dy), min(1., cx+dx), min(1., cy+dy))


def motion_vector(motion, box):
    change = motion.measure(central(box))
    return None if change is None else [float(getattr(change, k)) for k in MOTION]


def spatial(net, frame, boxes):
    """Pool two local DINO levels and box context with the S07 feature extractor."""
    from .sadeem_patches import encode, windows
    import torch
    with torch.inference_mode():
        return windows(encode(net, [frame]), [boxes]).cpu().numpy()


def transform(v):
    """Compress optical flow outliers. Keep vertical direction and expansion signed."""
    import numpy as np
    local, ring, flow, rise, expansion = np.asarray(v, dtype=np.float64).T
    return np.stack([np.log1p(local), np.log1p(ring), np.log1p(flow),
                     np.arcsinh(3*rise), np.arcsinh(3*expansion),
                     np.log((1+local)/(1+ring)), np.log1p(abs(rise)),
                     np.log1p(abs(expansion))], axis=-1)


def softmax(logits):
    import numpy as np
    a = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


def classify(params, spatial_features, movement):
    """Return appearance alone and joint scores. Missing flow never creates evidence."""
    import numpy as np
    a = spatial_features @ params["visual_w"] + params["visual_b"]
    if movement is None:
        return softmax(a), None
    x = (transform(movement) - params["mean"]) / params["scale"]
    m = np.clip(x, -3., 3.) @ params["motion_w"] + params["motion_b"]
    # A short optical-flow burst should not overwhelm strong visual evidence.
    appearance = softmax(a)
    joint = softmax(a + float(params["mix"]) * m)
    return appearance, .5 * (appearance + joint)


FUSION_SHA = "992a36d2a30b061bdb13c74c314b79f72424bfd78d46793609f4b81f25e716ab"


def load_params(path):
    import numpy as np
    from .sadeem_data import sha
    from .sadeem_materials import S07_SHA
    from .sadeem_patches import DINO_SHA
    if sha(path) != FUSION_SHA:
        raise ValueError("S08 fusion checkpoint mismatch")
    with np.load(path, allow_pickle=False) as data:
        params = dict(data)
    if (str(params["detector"]) != S07_SHA or str(params["backbone"]) != DINO_SHA
            or tuple(params["classes"]) != CLASSES):
        raise ValueError("Incompatible S08 bundle")
    return params


class Gate:
    """Require local corroboration. No scene-wide veto, no increase in confidence."""
    def __init__(self, policy, *, appearance_only=False):
        self.policy = policy
        self.appearance_only = appearance_only
        self.previous = []
        self.last = None

    def step(self, now, candidates, evidence):
        from .core import iou
        if self.last is not None and now <= self.last:
            raise ValueError("Expected increasing timestamps")
        prior = (self.previous.copy() if self.last is not None
                 and now-self.last <= self.policy.max_gap_s else [])
        current, kept, rows = [], [], []
        for d, (flame, movement, visual_scores, joint) in zip(candidates, evidence, strict=True):
            # Require usable registration in both arms of the paired ablation.
            scores = visual_scores if self.appearance_only else joint
            reason = "retained"
            drop = False
            label = None
            matches = [j for j, (b, _, _) in enumerate(prior)
                       if iou(b, d.box) >= self.policy.overlap]
            age, last_label = 1, None
            if matches:
                j = max(matches, key=lambda j: iou(prior[j][0], d.box))
                _, last_label, prev_age = prior.pop(j)
                age = prev_age + 1
            rival = None
            if flame:
                reason = "flame"
            elif joint is None or movement is None:
                reason = "unmeasured"
            elif d.score >= .70:
                reason = "strong"
            else:
                idx = int(scores.argmax())
                label = CLASSES[idx]
                if idx and scores[idx] >= .55 and scores[0] <= .30 and visual_scores[0] < .50:
                    rival = label
                    drop = last_label == label or d.score < .35
                    reason = ("repeated" if last_label == label else "weak") if drop else "pending"
                # Ambiguous weak tracks wait at most two extra samples for
                # persistence. This is distinct from a confident rival above.
                uncertain = scores[0] < .50 and visual_scores[0] < .50
                if d.score < .35:
                    uncertain = scores[0] < .60
                if not drop and age <= 2 and d.score < .50 and uncertain:
                    drop, reason = True, "await_persistence"
            current.append((d.box, rival, age))
            if not drop:
                kept.append(d)
            rows.append(dict(box_xyxy=list(d.box), score=d.score, reason=reason,
                             held=drop, age=age, motion=movement, decision_class=label,
                             spatial=None if visual_scores is None else visual_scores.tolist(),
                             joint=None if joint is None else joint.tolist()))
        self.previous, self.last = current, now
        return kept, rows


class Fusion:
    def __init__(self, folder, policy, device="cpu"):
        from .sadeem_patches import visual
        self.params = load_params(folder / "fusion.npz")
        self.net = visual(folder / "dino", device)
        self.gate = Gate(policy)

    def step(self, mode, now, frame, full, detail):
        chosen, trace, flames = select(mode, full, detail)
        measurements = [motion_vector(mode.motion, d.box) if d.box not in flames else None
                        for d in chosen]
        # If registration fails, still show the visual opinion to the reviewer.
        # It cannot suppress a candidate without valid motion evidence.
        boxes = [d.box for d in chosen if d.box not in flames]
        features = iter(spatial(self.net, frame, boxes) if boxes else ())
        evidence = []
        for d, movement in zip(chosen, measurements, strict=True):
            a, joint = ((None, None) if d.box in flames
                        else classify(self.params, next(features), movement))
            evidence.append((d.box in flames, movement, a, joint))
        retained, rows = self.gate.step(now, chosen, evidence)
        return mode.review.step(now, retained), trace, rows


def verify_finished(folder):
    """Verify the local lineage and the signed-off comparison from the project root."""
    from pathlib import Path
    import json
    from .sadeem_data import sha
    from .sadeem_materials import S07_SHA
    from .sadeem_patches import DINO_SHA

    def read(path):
        return json.loads(path.read_text("utf-8"))

    def check(path, expected):
        if sha(path) != expected:
            raise ValueError(f"Fingerprint mismatch for {path}")

    old = read(folder / "previous.json")
    for name, expected in old.items():
        check(Path(name), expected)
    backups = read(folder / "backup-hashes.json")
    for name, expected in backups.items():
        check(folder / "backups" / name, expected)
    selected = folder / "selected"
    check(selected / "detector.pt", S07_SHA)
    check(selected / "dino/model.safetensors", DINO_SHA)
    load_params(selected / "fusion.npz")
    train = read(selected / "training.json")
    if train["sha256"] != FUSION_SHA:
        raise ValueError("Incorrect training record")
    for name, expected in train["files"].items():
        check(folder / "pairs" / name, expected)
    summary = read(folder / "comparison/final.json")
    if summary["fusion_sha256"] != FUSION_SHA or len(summary["detectors"]) != 8:
        raise ValueError("Incorrect comparison")
    for name, expected in summary["detectors"].items():
        check(selected / "detector.pt" if name == "S08" else folder / "backups" / (name+".pt"), expected)
    for key, row in summary["clips"].items():
        log = read(folder / "comparison/verified" / (key+".json"))
        check(Path(log["path"]), row["sha256"])
        for name, requests in log["results"].items():
            value = row["data"][name]
            if len(requests) != value["count"] or requests and requests[0]["time_s"] != value["time"]:
                raise ValueError(f"Incorrect summary for {key} / {name}")
    for key in ("WA8", "UT8", "H03"):
        cli = [json.loads(line) for line in (folder / f"run-{key}.jsonl").read_text("utf-8").splitlines()]
        want = read(folder / "comparison/verified" / (key+".json"))
        if (cli[0]["fusion_sha256"] != FUSION_SHA or cli[-1]["event"] != "replay_finished"
                or cli[-1]["sampled"] != want["n"]
                or [e["time_s"] for e in cli if e["event"] == "review_requested"]
                != [e["time_s"] for e in want["results"]["S08"]]):
            raise ValueError(f"Replay differs for {key}")
    return dict(previous=len(old), backups=len(backups), clips=len(summary["clips"]),
                cpu_replays=3, fusion=FUSION_SHA)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true", required=True)
    print(verify_finished(parser.parse_args().folder))
