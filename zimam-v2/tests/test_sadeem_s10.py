import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zimam_v2.core import Detection, Policy, ReviewEngine
from zimam_v2.sadeem_s10 import (
    Tracker, Context, Mist, FirstReview, estimate, localize, pale_regions, project, proposals,
)


def motion(dx=0):
    return {"matrix": [[1, 0, dx], [0, 1, 0]]}


def det(x=.1, label="smoke"):
    return Detection(label, .82, (x, .3, x+.11, .51))


CTX = {"similarity": .89, "margin": .12}
PROB = [{"raw": .83, "box": det().box, "spatial": [.81, .11, .08]}]


class S10Tests(unittest.TestCase):
    def test_crop_projection(self):
        self.assertIsNone(project(det().box, motion(-.4)["matrix"]))
        self.assertAlmostEqual(project(det().box, motion(-.16)["matrix"])[0], 0.)
        self.assertAlmostEqual(project(det().box, [[0, -1, 1], [1, 0, 0]])[2], .7)

    def test_compensation_follows_pan(self):
        track = Tracker(Policy())
        first = track.step(0, None, [det()])[0]
        second = track.step(.3, motion(.19), [det(.29)])[0]
        self.assertEqual(first["track_id"], second["track_id"])
        self.assertTrue(second["confirmed"])
        self.assertFalse(track.step(.6, None, [det(.29)])[0]["confirmed"])

    def test_no_hit_from_prediction_or_duplicate(self):
        track = Tracker(Policy())
        track.step(0, None, [det()])
        self.assertEqual(track.step(.3, motion(.14), []), [])
        rows = track.step(.6, motion(.14), [det(.38), det(.38)])
        self.assertEqual([a["hits"] for a in rows], [2, 1])
        self.assertFalse(track.step(3, motion(), [det(.38)])[0]["confirmed"])
        for t in [float("inf"), float("nan"), 2., 3.]:
            with self.assertRaises(ValueError):
                track.step(t, motion(), [])

    def test_distinct_tracks_and_loss(self):
        t = Tracker(Policy())
        t.step(0, None, [det(), det(.7)])
        rows = t.step(.3, motion(), [det(.7), det()])
        self.assertEqual([a["track_id"] for a in rows], [2, 1])
        t.step(.6, motion(), [])
        t.step(.9, motion(), [])
        self.assertFalse(t.step(1.2, motion(), [det()])[0]["confirmed"])

    def test_steam_and_threshold(self):
        for label in ["steam", "fog", "dust", "cloud"]:
            self.assertFalse(proposals(PROB, CTX, [det(label=label)], .35))
        self.assertTrue(proposals(PROB, CTX, [det(.7, "steam")], .35))
        self.assertFalse(proposals(PROB, CTX, [], .98))
        self.assertFalse(proposals(PROB, dict(CTX, margin=-.2), [], .35))
        self.assertFalse(proposals(PROB, dict(CTX, similarity=.4), [], .35))
        self.assertFalse(proposals([dict(PROB[0], spatial=[.04, .95, .01])], CTX, [], .35))

    def test_first_only_and_lifecycle(self):
        first = FirstReview(ReviewEngine("sadeem", "one"))
        def step(t, rows=PROB, events=()):
            return first.step(t, motion(), rows, CTX, [], events)[1]
        self.assertEqual(step(0), [])
        e = step(.33)[0]
        self.assertEqual(e["event"], "review_requested")
        self.assertEqual(step(.66), [])
        self.assertEqual(step(1, []), [])
        lost = step(1.33, [])[0]
        self.assertEqual(lost["case_id"], e["case_id"])
        self.assertEqual(lost["event"], "evidence_lost")
        self.assertFalse(step(1.66) or step(2) or first.finish())

    def test_no_double_request_and_cleanup(self):
        for ordinary in ([], [{"event":"review_requested"}]):
            first = FirstReview(ReviewEngine("sadeem", "two"))
            first.step(0, None, PROB, CTX, [], [])
            _, extra = first.step(.3, motion(), PROB, CTX, [], ordinary)
            self.assertEqual(len(extra)+len(ordinary), 1)
            closed = first.finish(failed=True)
            if extra:
                self.assertEqual(closed[0]["event"], "source_error")
            self.assertFalse(first.finish())

    def test_hash_checks(self):
        with TemporaryDirectory() as tmp:
            for name, load in [("mist.pt", lambda d: Mist(d, {})), ("context.npz", Context)]:
                (Path(tmp)/name).write_bytes(b"invalid")
                with self.assertRaises(ValueError):
                    load(Path(tmp))

    def test_visual_fit(self):
        import cv2
        import numpy as np
        a = np.random.default_rng(7).integers(0, 255, (216, 384), dtype="uint8")
        b = cv2.warpAffine(a, np.float32([[1, 0, 11], [0, 1, -4]]), (384, 216))
        r = estimate(a, b)
        self.assertAlmostEqual(r["matrix"][0][2], 11/384, delta=.005)
        self.assertAlmostEqual(r["matrix"][1][2], -4/216, delta=.005)
        self.assertIsNone(estimate(a*0, b*0))

    def test_independent_components(self):
        import numpy as np
        mask = np.zeros((22, 36), np.float32)
        mask[2:8, 2:8] = .4
        mask[4:7, 3:6] = .85
        mask[12:17, 20:26] = .76
        mask[0, 30:32] = .95
        boxes = localize(mask, .35)
        self.assertEqual(len(boxes), 2)
        self.assertTrue(any(d.box[0] == 3/36 for d in boxes))

    def test_limit_broad_regions_to_pale_pixels(self):
        import numpy as np
        row = dict(PROB[0], box=(0., 0., 1., 1.))
        forest = np.full((132, 216, 3), [65, 94, 73], dtype="uint8")
        self.assertEqual(pale_regions(forest, [row]), [])
        forest[20:75, 8:65] = [192, 184, 169]
        forest[60:123, 142:200] = [211, 211, 210]
        results = pale_regions(forest, [row])
        self.assertEqual(len(results), 2)
        self.assertLess(results[0]["box"][2], results[1]["box"][0])
