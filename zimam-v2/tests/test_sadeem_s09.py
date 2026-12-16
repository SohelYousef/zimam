import tempfile
import unittest
from pathlib import Path

from zimam_v2.core import Detection, ReviewEngine
from zimam_v2.sadeem_s09 import (additions, extend, separate, supported,
                                 load_head, MASK_SHA)
from zimam_v2.video import replay


class TestS09(unittest.TestCase):
    smoke = Detection("smoke", .9, (.05, .1, .25, .3))
    steam = Detection("steam", .81, (.4, .3, .7, .7))

    def row(self, d):
        return dict(label=d.label, box=list(d.box), raw=d.score, origin="mask",
                    spatial=[.94,.05,.01] if d.label=="smoke" else [.05,.94,.01])

    def test_separate_plumes(self):
        rows = [self.row(d) for d in [self.smoke, self.steam]]
        added, conflicts = separate(rows, [])
        self.assertFalse(conflicts)
        self.assertEqual({d.label for d in added}, {"smoke", "steam"})
        accepted = extend([], added, [])
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].box, self.smoke.box)

    def test_conflict_never_erases_existing_track(self):
        occupied = Detection("smoke", .8, (.2,.1,.8,.8))
        added, conflicts = separate([self.row(self.steam)], [occupied])
        self.assertFalse(added)
        self.assertEqual(len(conflicts), 1)
        prior = Detection("Fire-Smoke", .41, self.steam.box)
        self.assertEqual(extend([prior], added, conflicts), [prior])

    def test_steam_does_not_raise_review(self):
        self.assertFalse(extend([], [self.steam], []))
        self.assertFalse(extend([], [self.smoke], [Detection("steam",.9,self.smoke.box)]))
        self.assertFalse(supported(Detection("steam",.9,(.3,.3,.32,.33))))

    def test_no_duplicate_or_weak_or_large_supplement(self):
        self.assertFalse(additions([self.row(self.smoke)], [self.smoke]))
        self.assertFalse(extend([], [Detection("smoke", .81, self.smoke.box)], []))
        self.assertFalse(extend([], [Detection("smoke", .95, (.1,.1,.8,.8))], []))
        prior = Detection("Fire-Smoke", .44, self.smoke.box)
        self.assertEqual(extend([prior], [self.smoke], []), [prior])

    def test_persistence_is_required(self):
        engine = ReviewEngine("sadeem", "x")
        candidates = extend([], [self.smoke], [])
        self.assertEqual(engine.step(0, candidates), [])
        self.assertEqual(engine.step(.33, candidates), [])
        self.assertEqual(engine.step(.66, candidates)[0]["event"], "review_requested")

    def test_reject_wrong_weights_and_modes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mp4"
            p.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                load_head(p, MASK_SHA)
            with self.assertRaisesRegex(ValueError, "alone"):
                replay(ReviewEngine("sadeem","x"),p,p,None,print,s08=True,s09=True)
            with self.assertRaisesRegex(ValueError,"only available"):
                replay(ReviewEngine("yamm","x"),p,p,None,print,s09=True)
