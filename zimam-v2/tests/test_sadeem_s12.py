import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zimam_v2.sadeem_s12 import Recovery, LightHead, regions, usable
from zimam_v2.core import ReviewEngine, Detection
from zimam_v2.video import replay


def shift(x=0.):
    return {"matrix": [[1, 0, x], [0, 1, 0]], "shift": abs(x)}


def sample(x=.12, score=.91, margin=.06, forest=.91):
    box = [x, .20, x+.16, .55]
    return dict(rows=[dict(box=box, peak=.98, score=score, patches=20, steam=.02)],
                forest=forest, margin=margin)


class LightTests(unittest.TestCase):
    def setUp(self):
        self.engine = ReviewEngine("sadeem", "sample")
        self.rec = Recovery(self.engine)

    def step(self, t, s=None, move=shift(), parent=(), requests=()):
        return self.rec.step(t, move, sample() if s is None else s, [], parent, requests)

    def test_digest(self):
        with TemporaryDirectory() as d:
            (Path(d)/"light.pt").write_bytes(b"partial")
            with self.assertRaises(ValueError):
                LightHead(Path(d))

    def test_competing_channel(self):
        import numpy as np
        pred = np.zeros((2, 22, 36))
        pred[0, :3, 5:9] = .94
        pred[0, 10, 10] = .99
        a, = regions(pred, .65)
        self.assertEqual(a["patches"], 12)
        pred[1, :3, 5:9] = .97
        self.assertEqual(regions(pred, .65), [])

    def test_material_veto(self):
        for label in ["steam", "fog", "dust", "cloud"]:
            obstruction = Detection(label, .9, (.1, 0., .41, .81))
            self.assertFalse(usable(sample(), [obstruction], .35))

    def test_unfamiliar_or_weak(self):
        for item in [sample(forest=.3), sample(margin=-.23), sample(score=.5),
                     sample(x=0., forest=.71)]:
            self.assertFalse(usable(item, [], .35))

    def test_causal_three_hits(self):
        a, b = self.step(0, move=None)
        self.assertFalse(b)
        identity = a[0]["track_id"]
        self.assertTrue(identity.startswith("L"))
        self.assertFalse(self.step(.33, sample(.32), shift(.20))[1])
        a, b = self.step(.66, sample(.52), shift(.20))
        self.assertEqual(identity, a[0]["track_id"])
        self.assertEqual(b[0]["route"], "light_motion")
        initial = b[0].copy()
        self.assertFalse(self.step(1, sample(.55))[1])
        self.assertEqual(b[0], initial)
        self.assertEqual(self.rec.finish()[0]["event"], "source_ended")
        self.assertFalse(self.rec.finish())

    def test_lost_frame_does_not_count(self):
        self.step(0)
        self.step(.3)
        self.assertEqual(self.step(.6, dict(sample(), rows=[])), ([], []))
        a, b = self.step(.9)
        self.assertFalse(a[0]["confirmed"])
        self.assertFalse(b)
        self.assertFalse(self.step(1.2)[1])
        self.assertTrue(self.step(1.5)[1])

    def test_no_duplicate_with_parent(self):
        row = dict(box_xyxy=sample()["rows"][0]["box"], track_id=7)
        for t in range(4):
            self.assertEqual(self.step(t, parent=[row]), ([], []))
        self.assertEqual(row["track_id"], 7)
        self.assertFalse(self.step(4)[1])

    def test_no_second_early_review(self):
        self.step(0, requests=[dict(event="review_requested")])
        for t in range(1, 6):
            self.assertFalse(self.step(t)[1])

    def test_lost_event_and_no_reopen(self):
        for t in range(3):
            self.step(t)
        a, b = self.step(3, dict(sample(), rows=[]))
        self.assertFalse(a)
        self.assertEqual(b[0]["event"], "evidence_lost")
        for t in range(4, 8):
            self.assertFalse(self.step(t)[1])

    def test_interrupted_source(self):
        for t in range(3):
            self.step(t)
        self.assertEqual(self.rec.finish(True)[0]["event"], "source_error")

    def test_no_motion_no_link(self):
        for t in range(4):
            self.assertFalse(self.step(t, move=None)[1])
        with self.assertRaises(ValueError):
            self.step(3)

    def test_no_replay_flag_mix(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"x.mp4"
            path.touch()
            with self.assertRaisesRegex(ValueError, "Choose --s12"):
                replay(self.engine, path, None, None, None, s11=True, s12=True)
