import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch

from zimam_v2.core import Detection,ReviewEngine
from zimam_v2.sadeem_materials import S07_NAMES, S07_SHA, fire_candidates
from zimam_v2.sadeem_patches import PatchModel
from zimam_v2.sadeem_patches import PATCH_SHA
from zimam_v2.sadeem_dense import DenseModel
from zimam_v2.video import checkpoint_hash, load_model, replay


class S07Tests(unittest.TestCase):
    def test_separate_hashes(self):
        self.assertEqual(checkpoint_hash("sadeem",False,s07=True),S07_SHA)
        self.assertNotEqual(S07_SHA,checkpoint_hash("sadeem",False,s06=True))
        self.assertRaises(ValueError,checkpoint_hash,"sadeem",False,s06=True,s07=True)
        self.assertRaises(ValueError,checkpoint_hash,"yamm",False,s07=True)
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"untrusted.pt"
            f.write_bytes(b"bad")
            self.assertRaises(ValueError,load_model,"sadeem",f,s07=True)
            self.assertRaises(ValueError,PatchModel,f)
            self.assertRaises(ValueError,DenseModel,f)

    def simulate(self, labels):
        cv=Mock()
        cap=cv.VideoCapture.return_value
        cap.get.side_effect=[3,3]
        cap.read.side_effect=[(True,object())]*3+[(False,None)]
        seen=[]
        detections=[Detection(k,.81,(.05,.06,.85,.56)) for k in labels]
        with TemporaryDirectory() as tmp:
            video=Path(tmp)/"test.mp4"
            video.touch()
            with (patch.dict(sys.modules,cv2=cv), patch("zimam_v2.video.load_model"),
                  patch("zimam_v2.video.predict",return_value=detections),
                  patch("zimam_v2.sadeem_motion.Motion.update"),
                  patch("zimam_v2.sadeem_motion.Motion.window",return_value=None),
                  patch("zimam_v2.video.hashlib.file_digest") as digest,
                  patch("zimam_v2.sadeem_patches.PatchModel") as cls):
                digest.return_value.hexdigest.return_value=PATCH_SHA
                cls.return_value.threshold=.93
                cls.return_value.predict.return_value=[[dict(
                    label="smoke",score=.98,box=[.01,.03,.5,.7])]]
                replay(ReviewEngine("sadeem","test"),video,video,None,seen.append,
                       s07=True, region_weights=video)
        return seen

    def test_cloud_does_not_veto_coincident_smoke(self):
        out=self.simulate(["cloud","smoke","steam","fog"])
        self.assertEqual(out[0]["classes"],S07_NAMES)
        self.assertEqual(out[-1]["review_requests"],1)
        boxes=[e["regions"] for e in out if e["event"]=="material_boxes"]
        self.assertEqual([b["label"] for b in boxes[0]],["cloud","smoke","steam","fog"])

    def test_only_primary_fire_triggers_review(self):
        out=self.simulate(["fog","steam","dust","cloud"])
        self.assertEqual(out[-1]["review_requests"],0)
        self.assertEqual(sum(e["event"]=="region_proposals" for e in out),3)
        self.assertFalse(fire_candidates([Detection("cloud",.99,(.1,.1,.6,.8))]))
        self.assertEqual(self.simulate(["flame"])[-1]["review_requests"],1)

    def test_non_fire_regions_can_overlap(self):
        try:
            import numpy as np
            from zimam_v2.sadeem_patches import decode
        except ImportError:
            self.skipTest("Optional region dependencies")
        boxes=np.array([[.05,.05,.5,.5],[.06,.1,.5,.5],[.05,.05,.5,.5]])
        scores=np.zeros((3,7))
        scores[0,1]=.95
        scores[1,1]=.96
        scores[2,5]=.98
        self.assertEqual([x["label"] for x in decode(scores,boxes,.93)],["cloud","fog"])
