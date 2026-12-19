import unittest
from unittest.mock import patch
import cv2
import numpy as np
from zimam_v2 import athar_a02 as a
from zimam_v2.display.common import check_events,check_row

def person(x=.4,s=.5):
    return dict(label=a.PERSON,score=s,box_xyxy=[x,.45,x+.024,.491])

class MotionTests(unittest.TestCase):
    def setUp(self):
        self.im=np.zeros((240,400,3),np.uint8)
        self.s=a.Search()

    def test_isolated_glimpse(self):
        self.assertEqual(self.s.step(0,[person()],self.im),([],[]))
        self.assertEqual(self.s.step(.2,[],self.im),([],[]))
        self.assertFalse(self.s.finish())

    def test_still_person_no_phantom(self):
        self.s.step(0,[person()],self.im)
        boxes,events=self.s.step(.18,[person()],self.im)
        self.assertTrue(check_row(boxes[0])["confirmed"])
        self.assertEqual(check_events(events)[0]["event"],"review_requested")
        self.assertEqual(self.s.step(.33,[],self.im),([],[]))
        rows,events=self.s.step(.5,[person(s=.17)],self.im)
        self.assertEqual(rows[0]["track_id"],boxes[0]["track_id"])
        self.assertFalse(events)

    def test_translate(self):
        image=np.random.default_rng(42).integers(0,255,(240,400,3),dtype=np.uint8)
        moved=cv2.warpAffine(image,np.float32([[1,0,14],[0,1,0]]),(400,240))
        self.s.step(0,[person()],image)
        rows,e=self.s.step(.17,[person(.435)],moved)
        self.assertTrue(self.s.cam.valid)
        self.assertEqual(len(check_events(e)),1)
        self.assertEqual(rows[0]['track_id'],1)

    def test_cut_and_gap(self):
        self.s.step(0,[person()],self.im)
        self.s.step(.17,[person()],self.im)
        row,end=self.s.step(.34,[person()],255-self.im)
        self.assertFalse(row)
        self.assertEqual(check_events(end)[0]['event'],'evidence_lost')
        self.s.step(.51,[person()],255-self.im)
        row,end=self.s.step(3,[person()],self.im)
        self.assertEqual(check_events(end)[0]['event'],'source_gap')
        self.assertFalse(row)

    def test_two_people(self):
        self.s.step(0,[person(),person(.47)],self.im)
        rows,e=self.s.step(.2,[person(.469),person(.403)],self.im)
        self.assertEqual([r['track_id'] for r in rows],[2,1])
        self.assertEqual(len(check_events(e)),2)
        self.assertFalse(self.s.step(.4,[person(),person(.47)],self.im)[1])

    def test_animal(self):
        for i in range(5):
            r,e=self.s.step(i/6,[dict(person(),label=a.ANIMAL)],self.im)
            self.assertEqual(check_row(r[0])['label'],a.ANIMAL)
            self.assertFalse(e)

    def test_no_backwards(self):
        self.s.step(.1,[],self.im)
        for t in (0,.1,float('nan')):
            with self.assertRaises(ValueError):self.s.step(t,[],self.im)

    def test_fusion(self):
        original=[person(.4),person(.47)]
        fused=a.fuse(original,[person(.401)])
        self.assertEqual(len(fused),2)
        self.assertAlmostEqual(fused[0]['score'],.50)
        self.assertLess(fused[1]['score'],.50)
        self.assertEqual(original[1]['score'],.50)

    def test_six_views_keep_neighbours(self):
        im=np.zeros((2600,4700,3),np.uint8)
        with patch.object(a,'one_view',return_value=[person()]) as single:
            rows=a.predict((None,None),im,'cpu')
            self.assertEqual(single.call_count,6)
            self.assertEqual(len(rows),6)
            for x in rows:check_row(x)

    def test_residual_requires_local_change(self):
        cam=a.Camera()
        cam.residual=np.full((240,400),18,np.uint8)
        self.assertFalse(cam.motion(person()['box_xyxy']))
        cam.residual[106:120,158:171]=130
        self.assertTrue(cam.motion(person()['box_xyxy']))


    def test_native_detail_stationary_texture(self):
        im=np.random.default_rng(433).integers(20,215,(550,2500,3),dtype=np.uint8)
        for i in range(4):
            rows,ev=self.s.step(i/6,[person(s=.44)],im)
            self.assertFalse(rows)
            self.assertFalse(ev)
        self.assertTrue(self.s.native.valid)
        self.assertFalse(self.s.native.change(person()['box_xyxy']))
        self.s.finish()
        self.assertIsNone(self.s.native.current)

    def test_native_detail_strong_motionless(self):
        im=np.zeros((600,2500,3),np.uint8)
        self.s.step(0,[person(s=.68)],im)
        rows,e=self.s.step(.2,[person(s=.65)],im)
        self.assertTrue(check_row(rows[0])["confirmed"])
        self.assertEqual(len(check_events(e)),1)

    def test_native_local_change(self):
        im=np.random.default_rng(57).integers(10,205,(560,2500,3),dtype=np.uint8)
        moving=im.copy()
        moving[252:274,1020:1040]=240
        self.s.step(0,[person(s=.44)],im)
        rows,e=self.s.step(.18,[person(s=.46)],moving)
        self.assertTrue(self.s.native.change(person()['box_xyxy']))
        self.assertTrue(rows)
        self.assertTrue(e)
