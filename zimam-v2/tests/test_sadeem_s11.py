import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zimam_v2.core import Policy, ReviewEngine
from zimam_v2.sadeem_s11 import (
    Quality, StableReview, StableTracker, candidates, pooled, select_device,
    wide_registration,
)
from zimam_v2.core import Detection


def cam(delta=0):
    return {"matrix": [[1, 0, delta], [0, 1, 0]], "shift": abs(delta)}


def item(x=.15, w=.26, **kwargs):
    r = dict(box=(x, .21, x+w, .61), score=.82, origin="mask", quality=.9)
    r.update(kwargs)
    return r


class S11Tests(unittest.TestCase):
    def test_device(self):
        self.assertEqual(select_device("cpu"), "cpu")
        with self.assertRaises(ValueError):
            select_device("cuda-typo")

    def test_model_check(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder/"quality.npz").write_bytes(b"unexpected archive")
            with self.assertRaises(ValueError):
                Quality(folder)

    def test_pooling_on_boundary(self):
        import numpy as np
        a = pooled(np.ones((768, 22, 36), dtype="float32"),
                   [(0., 0., .001, .001), (.999, .999, 1., 1.)])
        self.assertEqual(a.shape, (2, 2304))
        self.assertTrue(np.isfinite(a).all())

    def test_preserve_materials(self):
        steam = Detection("steam", .8, (.1, .2, .4, .5))
        smoke = Detection("smoke", .8, steam.box)
        rows = candidates([], [steam], [smoke])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["origin"], "supplement")

    def test_merge_and_track_under_pan(self):
        tr = StableTracker(Policy(), .6)
        a = tr.step(0, None, [item(), item(.16, origin="detector")])
        self.assertEqual(len(a), 1)
        b = tr.step(.333, cam(.44), [item(.59), item(.21)])
        self.assertEqual(len(b), 2)
        self.assertEqual(b[0]["track_id"], a[0]["track_id"])
        self.assertTrue(b[0]["confirmed"])
        self.assertFalse(b[1]["confirmed"])

    def test_no_bridge_cut(self):
        t = StableTracker(Policy(), .6)
        t.step(0, None, [item()])
        self.assertFalse(t.step(.3, None, [item()])[0]["confirmed"])
        self.assertFalse(t.step(3, cam(), [item()])[0]["confirmed"])
        with self.assertRaises(ValueError):
            t.step(3, cam(), [])
        with self.assertRaises(ValueError):
            t.step(float("nan"), cam(), [])

    def test_single_drop_no_extrapolated_box(self):
        t = StableTracker(Policy(), .6)
        t.step(0, None, [item()])
        self.assertFalse(t.step(.3, cam(.2), []))
        after = t.step(.6, cam(.2), [item(.55)])[0]
        self.assertEqual(after["track_id"], 1)
        self.assertFalse(after["confirmed"])
        t.step(.9, cam(), [])
        t.step(1.2, cam(), [])
        self.assertFalse(t.step(1.5, cam(), [item(.55)])[0]["confirmed"])

    def test_reject_edge_and_weak(self):
        tr = StableTracker(Policy(), .6)
        self.assertFalse(tr.step(0, None, [item(0, .13), item(.4, .05, quality=.1)]))
        self.assertFalse(tr.step(.3, cam(), [item(0, .13)]))

    def test_hidden_edge_does_not_confirm_a_new_case(self):
        r = StableReview(ReviewEngine("sadeem", "edge"), .6)
        self.assertEqual(r.step(0, None, [item(0, .15)], []), ([], []))
        tracks, requests = r.step(1, cam(.28), [item(.28)], [])
        self.assertFalse(requests)
        self.assertEqual(tracks[0]["hits"], 1)

    def test_limit_abrupt_growth(self):
        tr = StableTracker(Policy(), .6)
        box = item(box=(.60, .02, .91, .98))
        tr.step(0, None, [box])
        tr.step(.3, cam(), [box])
        blob = item(box=(0, 0, .98, 1), quality=.32)
        found = tr.step(.6, cam(), [blob])[0]
        self.assertGreater(found["box_xyxy"][0], .35)
        self.assertEqual(found["hits"], 3)

    def test_ordinary_does_not_duplicate(self):
        r = StableReview(ReviewEngine("sadeem", "test"), .6)
        r.step(0, None, [item()], [])
        ordinary = [dict(event="review_requested")]
        self.assertFalse(r.step(.3, cam(), [item()], ordinary)[1])
        self.assertFalse(r.step(.6, cam(), [item()], [])[1])

    def test_alert_and_end(self):
        r = StableReview(ReviewEngine("sadeem", "test"), .6)
        r.step(0, None, [item()], [])
        first = r.step(.3, cam(), [item()], [])[1][0]
        self.assertEqual(first["event"], "review_requested")
        self.assertFalse(r.step(.6, cam(), [item()], [])[1])
        end = r.finish(failed=True)[0]
        self.assertEqual(first["case_id"], end["case_id"])
        self.assertEqual(end["event"], "source_error")
        self.assertFalse(r.finish())

    def test_wide_pan_and_unrelated_frames(self):
        import cv2
        import numpy as np
        rng = np.random.default_rng(411)
        base = rng.integers(0, 255, (324, 576), dtype="uint8")
        new = cv2.warpAffine(base, np.float32([[1, 0, 264], [0, 1, 18]]), (576, 324))
        reg = wide_registration(base, new)
        self.assertAlmostEqual(reg["matrix"][0][2], 264/576, delta=.01)
        self.assertIsNone(wide_registration(base, base*0))
        self.assertIsNone(wide_registration(base, rng.integers(0, 255, base.shape, dtype="uint8")))
