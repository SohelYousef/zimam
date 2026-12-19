import unittest
from unittest.mock import patch
from zimam_v2.athar_a01 import Search, PERSON, ANIMAL, image_size
from zimam_v2.display.common import check_events,check_row
from zimam_v2.display.worker import Pipeline
import numpy as np

def box(x=.42,kind=PERSON):
    return dict(label=kind,score=.66,box_xyxy=[x,.4,x+.032,.415])

class AtharTests(unittest.TestCase):
    def setUp(self):
        self.p=Search()

    def test_motionless_horizontal(self):
        first,events=self.p.step(0.,[box()])
        self.assertFalse(events)
        self.assertFalse(check_row(first[0])['confirmed'])
        rows,events=self.p.step(.16,[box()])
        self.assertTrue(rows[0]['confirmed'])
        self.assertEqual(check_events(events)[0]['event'],'review_requested')
        self.assertEqual(self.p.step(.5,[box()])[1],[])
        self.assertEqual(check_events(self.p.finish())[0]['event'],'source_ended')
        self.assertFalse(self.p.finish())

    def test_animal_not_person(self):
        for i in range(10):
            rows,events=self.p.step(i/5,[box(kind=ANIMAL)])
            self.assertFalse(events)
            self.assertEqual(check_row(rows[0])['label'],ANIMAL)
        self.assertFalse(self.p.finish())

    def test_two_independent(self):
        self.p.step(.1,[box(.13),box(.18)])
        rows,events=self.p.step(.3,[box(.185),box(.14)])
        self.assertEqual([r['track_id'] for r in rows],[2,1])
        self.assertEqual(len(check_events(events)),2)
        self.assertEqual(self.p.step(.5,[]),([],[]))
        rows,events=self.p.step(.7,[box(.14)])
        self.assertEqual(rows[0]['track_id'],1)
        self.assertFalse(events)

    def test_drop_stale(self):
        self.p.step(0,[box()])
        self.p.step(.2,[box()])
        rows,events=self.p.step(2,[box()])
        self.assertEqual(events[0]['event'],'evidence_lost')
        self.assertFalse(rows[0]['confirmed'])
        self.assertNotEqual(events[0]['track_id'],rows[0]['track_id'])

    def test_one_frame(self):
        self.p.step(0,[box()])
        self.assertFalse(self.p.step(.02,[box()])[1])
        self.assertFalse(self.p.step(1,[box()])[1])
        self.assertFalse(self.p.finish())
        for stamp in [1,.75,float('nan')]:
            with self.assertRaises(ValueError):self.p.step(stamp,[])

    def test_reset_between_files(self):
        p=Pipeline.__new__(Pipeline)
        p.module='athar'
        p.model=object()
        p.device='cpu'
        p.reset()
        with patch("zimam_v2.athar_a02.predict",side_effect=lambda *a:[box()]):
            p.step(np.zeros((96,160,3),np.uint8),0)
            self.assertTrue(p.step(np.zeros((96,160,3),np.uint8),.2)[1])
            p.reset()
            self.assertFalse(p.step(np.zeros((96,160,3),np.uint8),0)[1])
            self.assertFalse(p.finish())

    def test_high_resolution(self):
        self.assertEqual(image_size(np.empty((1080,1920,3),np.uint8)),1280)


    def test_overlap_preserves_neighbors(self):
        from zimam_v2.athar_a01 import merge_tiles
        first=dict(label=PERSON, score=.6, box_xyxy=[.8,.4,.9,.5])
        other=dict(label=PERSON, score=.7, box_xyxy=[0,.4,.1,.5])
        near=dict(other,box_xyxy=[.12,.4,.22,.5])
        found=merge_tiles([(0,0,100,100,[first]),(80,0,100,100,[other,near])],180,100)
        self.assertEqual(len(found),2)
        self.assertAlmostEqual(found[0]['box_xyxy'][0],80/180)
        self.assertEqual(found[0]['score'],.7)

    def test_high_resolution_tiles(self):
        from zimam_v2.athar_a01 import predict
        with patch("zimam_v2.athar_a01._one_view",return_value=[box()]) as one:
            rows=predict(None,np.empty((1400,2400,3),np.uint8),'cpu')
            self.assertEqual(4,one.call_count)
            self.assertEqual(4,len(rows))
            for row in rows:check_row(row)


    def test_weak_bridge(self):
        weak=lambda:dict(box(),score=.20)
        self.assertEqual(self.p.step(0,[weak()]),([],[]))
        self.p.step(.1,[box()])
        self.assertEqual(self.p.step(.2,[weak()]),([],[]))
        self.assertEqual(len(self.p.step(.3,[box()])[1]),1)
        rows,events=self.p.step(.4,[weak()])
        self.assertTrue(rows[0]['confirmed'])
        self.assertFalse(events)
        self.assertEqual(self.p.step(1.05,[weak()]),([],[]))
