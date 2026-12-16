"""Light-plume recovery for S11. All times refer to source frames."""
from .core import iou
from .sadeem_s09 import mask_head, features, WIDTH, HEIGHT
from .sadeem_s11 import StableSmoke, StableTracker, MIST_SHA, QUALITY_SHA, affinity

LIGHT_SHA = "5e63cbc286e9cc9e1d0500229e8b5bd71ef062e5e36704e5f20362a14300d26d"


def regions(scores, cut):
    """Keep contiguous smoke responses, discounting the independent steam channel."""
    import numpy as np
    import cv2
    m, steam = scores
    support = (m >= cut) & (m > steam + .06)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype("uint8"), 8)
    rows = []
    for j in range(1, n):
        x, y, w, h, count = map(int, stats[j])
        if count < 3 or w < 2 or h < 2:
            continue
        active = labels == j
        score = float(m[active].mean())
        peak = float(m[active].max())
        box = [x/WIDTH, y/HEIGHT, (x+w)/WIDTH, (y+h)/HEIGHT]
        rows.append(dict(box=box, score=score, peak=peak, patches=count,
                         steam=float(steam[active].mean())))
    return sorted(rows, key=lambda a: -a["score"])


class LightHead:
    def __init__(self, folder, device="cpu"):
        import torch
        from .sadeem_data import sha
        from .sadeem_patches import DINO_SHA
        path = folder / "light.pt"
        if sha(path) != LIGHT_SHA:
            raise ValueError("Unexpected S12 light smoke checkpoint")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["quality"], data["mist"], data["backbone"]) != (QUALITY_SHA, MIST_SHA, DINO_SHA):
            raise ValueError("Unexpected S12 parent weights")
        self.net = mask_head()
        self.net.load_state_dict(data["state"])
        self.net.eval().to(device)
        self.refs = [data[k].to(device) for k in ("forest", "negative")]
        self.cut = data["cut"]

    def predict(self, levels):
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            x = features(levels)
            context = F.normalize(x.mean((2, 3)), dim=1)
            pos, neg = [(context @ ref.T).topk(4).values.mean(1).cpu().tolist() for ref in self.refs]
            maps = self.net(x*10).sigmoid().cpu().numpy()
            return [dict(forest=a, margin=a-b, rows=regions(m, self.cut))
                    for a, b, m in zip(pos, neg, maps, strict=True)]


def usable(light, materials, min_score):
    """Light grey plumes can be weak. Require a coherent patch group and veto confusers."""
    from .sadeem_s10 import _conflict
    if light["forest"] < .65 or light["margin"] < -.075:
        return []
    out = []
    familiar = light["forest"] >= .82 and light["margin"] >= -.025
    for d in light["rows"]:
        l, t, r, b = d["box"]
        if (d["patches"] < (4 if familiar else 6) or d["peak"] < .87
                or d["steam"] >= .12 or d["score"] < max(min_score, .75 if familiar else .78)
                or _conflict(d["box"], materials)):
            continue
        # A wide horizontal band or a detached sliver at the edge is often
        # cloud, glare or spray. Keep off-centre plumes in familiar forest views.
        if not familiar and (l <= .03 or r >= .97 or r-l > .40 or
                             (r-l > .28 and r-l > 1.3*(b-t)) or
                             (light["margin"] < 0 and b-t < .85*(r-l)) or
                             any(m.label == "steam" and m.score >= .55 for m in materials)):
            continue
        out.append(dict(box=d["box"], origin="light", quality=d["score"], score=d["score"]))
    return out


class Recovery:
    """Track secondary observations separately to protect existing S11 associations."""
    def __init__(self, engine):
        self.engine = engine
        self.tracker = StableTracker(engine.policy, .60)
        self.streak = {}
        self.open = None
        self.started = False

    def close(self, reason):
        if not self.open:
            return []
        event = dict(self.open, event=reason, time_s=round(self.tracker.now, 4))
        self.open = None
        return [event]

    def finish(self, failed=False):
        return self.close("source_error" if failed else "source_ended")

    def step(self, now, motion, light, materials, parent, requests):
        additions = []
        policy = self.engine.policy
        rows = usable(light, materials, policy.score)
        extra = self.tracker.step(now, motion, rows)
        self.started |= any(e["event"] == "review_requested" for e in requests)
        active = {}
        for r in extra:
            n = r["track_id"]
            box = r["box_xyxy"]
            if any(affinity(box, other["box_xyxy"]) >= .29 for other in parent):
                continue
            active[n] = self.streak.get(n, 0) + 1
            r["track_id"] = "L" + str(n)
            r["consecutive"] = active[n]
            r["confirmed"] = r["confirmed"] and active[n] >= 2
            familiar = light["forest"] >= .82 and light["margin"] >= -.025
            if not r["confirmed"] and not (familiar and r["score"] >= .85):
                continue
            r["early_eligible"] = (r["confirmed"] and active[n] >= max(3, policy.hits)
                                   and r["score"] >= .81 and light["margin"] >= -.025)
            additions.append(r)
        self.streak = active
        events = []
        if self.open:
            tr = next((r for r in additions if r["track_id"] == self.open["track_id"]), None)
            if tr:
                self.open.update(last_seen_s=round(now, 4), box_xyxy=tr["box_xyxy"],
                                 score=round(tr["score"], 5))
            else:
                events.extend(self.close("evidence_lost"))
        if not self.started:
            tr = next((r for r in additions if r["early_eligible"]), None)
            if tr:
                self.started = True
                self.open = dict(event="review_requested", route="light_motion",
                                 case_id=self.engine.session+"-light", track_id=tr["track_id"],
                                 module=self.engine.module, source=self.engine.source, label="Fire-Smoke",
                                 time_s=round(now, 4), first_seen_s=tr["first_seen_s"],
                                 last_seen_s=round(now, 4), score=round(tr["score"], 5),
                                 box_xyxy=tr["box_xyxy"])
                events.append(self.open.copy())
        return additions, events


class SensitiveSmoke(StableSmoke):
    def __init__(self, folder, engine, fusion, device):
        super().__init__(folder, engine, fusion, device)
        self.light = LightHead(folder, device)
        self.recovery = Recovery(engine)

    def update_regions(self, levels, frame, now, primary, extras, conflicts, regular):
        events = super().update_regions(levels, frame, now, primary, extras, conflicts, regular)
        light = self.light.predict(levels)[0]
        rows, new_events = self.recovery.step(now, self.trace["camera"], light,
                                              primary + extras + conflicts, self.trace["regions"],
                                              regular + events)
        if self.recovery.started:
            self.review.started = True
        self.trace["regions"].extend(rows)
        self.trace.update(retained=len(self.trace["regions"]), light_proposals=len(light["rows"]),
                          recovered=len(rows), forest_similarity=light["forest"],
                          forest_margin=light["margin"])
        return events + new_events
