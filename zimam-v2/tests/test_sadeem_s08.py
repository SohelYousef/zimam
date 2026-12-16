import tempfile
from pathlib import Path
import unittest

from zimam_v2.core import Detection, Policy, ReviewEngine
from zimam_v2.sadeem_motion import Assisted
from zimam_v2.sadeem_s08 import Gate, select, load_params, central
from zimam_v2.video import replay


class Scores(list):
    def argmax(self):
        return self.index(max(self))

    def tolist(self):
        return list(self)


def evidence(flame=False, missing=False, probs=(.1, .8, .1)):
    v = Scores(probs)
    return flame, None if missing else [1.0] * 5, v, None if missing else v


class S08Test(unittest.TestCase):
    def setUp(self):
        self.g = Gate(Policy())
        self.a = Detection("Fire-Smoke", .54, (.1, .1, .3, .3))
        self.b = Detection("Fire-Smoke", .55, (.6, .6, .9, .9))

    def tick(self, t, values):
        objs, ev = zip(*values)
        return self.g.step(t, objs, ev)[0]

    def test_separate_regions(self):
        pair = [(self.a, evidence()), (self.b, evidence(probs=(.91,.05,.04)))]
        self.assertEqual(self.tick(0, pair), [self.a, self.b])
        self.assertEqual(self.tick(.3, pair), [self.b])
        self.assertEqual(self.tick(.6, [(self.a, evidence(missing=True))]), [self.a])

    def test_gap_empty_frame_and_duplicate_time(self):
        pair = [(self.a, evidence())]
        self.tick(0, pair)
        self.assertEqual(self.tick(2, pair), [self.a])
        self.g.step(2.3, [], [])
        self.assertEqual(self.tick(2.6, pair), [self.a])
        with self.assertRaises(ValueError):
            self.tick(2.6, pair)

    def test_never_hold_flame_or_high_confidence(self):
        strong = Detection("Fire-Smoke", .71, self.b.box)
        pair = [(self.a, evidence(flame=True)), (strong, evidence())]
        for t in [0, .3, .6]:
            self.assertEqual(self.tick(t, pair), [self.a, strong])

    def test_ambiguous_weak_can_recover(self):
        weak = Detection("Fire-Smoke", .19, self.b.box)
        pair = [(weak, evidence(probs=(.44, .33, .23)))]
        self.assertEqual([len(self.tick(i/3, pair)) for i in range(5)], [0,0,1,1,1])

    def test_no_reuse_across_two_matches(self):
        self.tick(0, [(self.a, evidence())])
        self.assertEqual(self.tick(.33, [(self.a, evidence())]*2), [self.a])

    def test_original_labels_survive(self):
        mode = Assisted(ReviewEngine("sadeem", "test"))
        chosen, trace, flames = select(mode, [Detection("flame", .54, self.a.box),
                                            Detection("steam", .7, self.b.box)], [])
        self.assertEqual((chosen, trace, flames), ([self.a], [], {self.a.box}))
        self.assertAlmostEqual(central((0,0,1,1))[0], .36)

    def test_invalid_models_and_modes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mp4"
            p.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                load_params(p)
            with self.assertRaisesRegex(ValueError, "alone"):
                replay(ReviewEngine("sadeem", "test"),p,p,None,print,s08=True,s07=True)
            with self.assertRaisesRegex(ValueError, "only available"):
                replay(ReviewEngine("yamm", "test"),p,p,None,print,s08=True)
