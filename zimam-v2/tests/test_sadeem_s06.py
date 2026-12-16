import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from zimam_v2.core import Detection, ReviewEngine
from zimam_v2.sadeem_materials import NAMES, S06_SHA, fire_candidates, regions
from zimam_v2.sadeem_regions import RegionModel
from zimam_v2.video import checkpoint_hash, replay, load_model


class S06Tests(unittest.TestCase):
    def test_opt_in_and_hash_guard(self):
        self.assertEqual(checkpoint_hash("sadeem", False, s06=True), S06_SHA)
        self.assertNotEqual(checkpoint_hash("sadeem", False), S06_SHA)
        self.assertRaises(ValueError, checkpoint_hash, "yamm", False, s06=True)
        self.assertRaises(ValueError, checkpoint_hash, "sadeem", False, s05=True, s06=True)
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "unknown.pt"
            f.write_bytes(b"untrusted")
            self.assertRaises(ValueError, load_model, "sadeem", f, s06=True)

    def test_independent_regions(self):
        items = [Detection(label, .7, (.1*i,.1,.1*i+.09,.24))
                 for i, label in enumerate(NAMES)]
        self.assertEqual([b["label"] for b in regions(items,.35)], list(NAMES))
        self.assertEqual([d.box for d in fire_candidates(items)], [items[0].box, items[4].box])
        self.assertFalse(regions(items,.75))

    def simulate(self, items, tile, auxiliary=False):
        cv = Mock()
        cap = cv.VideoCapture.return_value
        cap.get.side_effect = [4,3]
        cap.read.side_effect = [(True,object())]*3 + [(False,None)]
        out = []
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.webm"
            path.touch()
            with (patch.dict(sys.modules,cv2=cv),patch("zimam_v2.video.load_model"),
                  patch("zimam_v2.video.predict",side_effect=[items,tile]*3),
                  patch("zimam_v2.sadeem_motion.Motion.update"),
                  patch("zimam_v2.sadeem_motion.Motion.window",return_value=(0,0,.5,.5)),
                  patch("zimam_v2.sadeem_motion.crop",return_value=(object(),(0,0,.5,.5))),
                  patch("zimam_v2.sadeem_regions.RegionModel") as region):
                region.return_value.threshold=.70
                region.return_value.predict.return_value=[[dict(
                    label="smoke",score=.99,box=[.1,.2,.6,.8])]]
                replay(ReviewEngine("sadeem","test"),path,path,None,out.append,s06=True,
                       region_weights=path if auxiliary else None)
        return out

    def test_exploratory_regions_are_display_only(self):
        out = self.simulate([], [], auxiliary=True)
        self.assertEqual(out[-1]["review_requests"],0)
        self.assertEqual(out[-1]["detections"],{})
        proposals = [e["regions"] for e in out if e["event"]=="region_proposals"]
        self.assertEqual(len(proposals),3)
        self.assertEqual(proposals[0][0]["label"],"smoke")
        self.assertEqual(proposals[0][0]["score"],.99)

    def test_region_weight_hash(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"x.pt"
            path.write_bytes(b"untrusted")
            self.assertRaises(ValueError,RegionModel,path)

    def test_fog_and_dust_do_not_trigger_or_cancel_smoke(self):
        background = [Detection(k,.94,(.1,.1,.8,.7)) for k in ("steam","dust","fog")]
        out = self.simulate(background,background)
        self.assertEqual(out[-1]["review_requests"],0)
        out = self.simulate(background+[Detection("smoke",.71,(.5,.4,.7,.9))],background)
        self.assertEqual(out[-1]["review_requests"],1)
        self.assertEqual(out[-1]["detections"],dict(steam=3,dust=3,fog=3,smoke=3))
        boxes = [e for e in out if e["event"]=="material_boxes"]
        self.assertEqual([e["frame"] for e in boxes],[0,1,2])
        self.assertEqual(boxes[0]["regions"][-1]["box_xyxy"],[.5,.4,.7,.9])
        self.assertEqual(out[0]["classes"],NAMES)
