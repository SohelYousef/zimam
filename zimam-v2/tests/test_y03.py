from pathlib import Path
from unittest import TestCase
from tempfile import TemporaryDirectory
from zimam_v2.yamm_verify import fuse,adjusted,Verifier,image_size
from zimam_v2.yamm import WaterReview,DISTRESS
from zimam_v2.core import Detection
from zimam_v2.video import load_model

class Y03Tests(TestCase):
    def setUp(self):
        self.one=Detection(DISTRESS,.62,(.10,.15,.25,.35))
        self.duplicate=Detection(DISTRESS,.19,(.125,.17,.26,.335))
        self.two=Detection(DISTRESS,.54,(.26,.15,.39,.35))
        self.boat=Detection("Boat",.8,(.10,.15,.25,.35))

    def test_duplicates_and_nearby_swimmer(self):
        merged=fuse([self.one,self.duplicate,self.two,self.boat])
        self.assertEqual(len(merged),3)
        self.assertIn(self.boat,merged)
        d=[x for x in merged if x.label==DISTRESS]
        self.assertEqual(len(d),2)
        self.assertAlmostEqual(d[0].score,.62)
        self.assertTrue(.10<d[0].box[0]<.125)
        self.assertAlmostEqual(d[1].box[0],.26)

    def test_do_not_promote_weak_boxes(self):
        self.assertFalse(fuse([self.duplicate]))
        for score in (.20,.38,.72,.95):
            self.assertLessEqual(adjusted(score,[0.,1.,0.]),score)
            self.assertGreaterEqual(adjusted(score,[1.,0.,0.]),0.)
        self.assertLess(adjusted(.75,[.99,.01,0.]),.25)
        self.assertLess(adjusted(.30,[.02,.04,.94]),.25)
        self.assertEqual(adjusted(.92,[1.,0.,0.]),.92)
        self.assertEqual(adjusted(.92,[.80,.20,0.],True),.92)
        self.assertLess(adjusted(.92,[.99,.01,0.],True),.25)

    def test_integrity(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'fake.pt'
            f.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'differs'):
                load_model('yamm',f,y03=True)
            with self.assertRaisesRegex(ValueError,'Invalid Y03'):
                load_model('yamm',f,y02=True,y03=True)
            with self.assertRaisesRegex(ValueError,'Invalid Y03'):
                load_model('sadeem',f,y03=True)
            with self.assertRaisesRegex(ValueError,'Unexpected water'):
                Verifier(f,Path(d),'cpu')

    def test_sample_resolution(self):
        import numpy as np
        self.assertEqual(image_size(np.empty((480,854,3),dtype='uint8')),512)
        self.assertEqual(image_size(np.empty((1012,1920,3),dtype='uint8')),1024)

    def test_multi_person_temporal_review(self):
        review=WaterReview()
        events=[]
        for i in range(10):
            rows,out=review.step(i/6,fuse([self.one,self.duplicate,self.two]))
            self.assertEqual(len(rows),2)
            events.extend(out)
        self.assertEqual(len(events),2)
        self.assertNotEqual(events[0]['track_id'],events[1]['track_id'])
