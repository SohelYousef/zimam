import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from zimam_v2.core import Detection, ReviewEngine
from zimam_v2.sadeem_scene import S05_SHA, LABELS, describe
from zimam_v2.video import checkpoint_hash, replay


class S05Tests(unittest.TestCase):
    def test_weights_are_exclusive(self):
        self.assertEqual(checkpoint_hash("sadeem",False,s05=True),S05_SHA)
        self.assertNotEqual(checkpoint_hash("sadeem",False),S05_SHA)
        self.assertRaises(ValueError,checkpoint_hash,"yamm",False,s05=True)
        self.assertRaises(ValueError,checkpoint_hash,"sadeem",False,s04=True,s05=True)

    def test_low_or_ambiguous_score(self):
        for scores in ([.32,.28,.2,.1,.1],[.56,.43,.01,0,0]):
            ctx=describe(dict(zip(LABELS,scores)))
            self.assertTrue(ctx["uncertain"])
            self.assertEqual(ctx["scene"],"smoke")

    def test_scene_classes(self):
        for k in LABELS:
            scores={label:(.84 if label==k else .04) for label in LABELS}
            self.assertEqual(describe(scores),dict(scene=k,uncertain=False,scores=scores))

    def test_background_cannot_cancel_a_fire_request(self):
        samples=[]
        cv=Mock()
        cap=cv.VideoCapture.return_value
        cap.get.side_effect=[4,3]
        cap.read.side_effect=[(True,object())]*3+[(False,None)]
        det=Detection("Fire-Smoke",.76,(.2,.3,.5,.5))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"x.webm"
            path.touch()
            with (patch.dict(sys.modules,cv2=cv),patch("zimam_v2.video.load_model"),
                  patch("zimam_v2.video.predict",return_value=[det]),
                  patch("zimam_v2.sadeem_motion.Motion.update"),
                  patch("zimam_v2.sadeem_motion.Motion.window",return_value=None),
                  patch("zimam_v2.sadeem_scene.SceneModel") as cls):
                cls.return_value.classify.return_value=[dict(zip(LABELS,[.01,.94,.02,.02,.01]))]
                replay(ReviewEngine("sadeem","test"),path,path,None,samples.append,
                       s05=True,scene_weights=path)
        self.assertEqual(samples[0]["every"],1)
        self.assertEqual(samples[-1]["review_requests"],1)
        self.assertEqual([e["scene"] for e in samples if e["event"]=="scene_classified"],["fog"]*3)
        request=next(e for e in samples if e["event"]=="review_requested")
        self.assertEqual(request["scene_context"]["scene"],"fog")
        self.assertEqual(request["score"],.76)
