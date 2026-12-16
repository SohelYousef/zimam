from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
from zimam_v2.yamm import WaterReview, DISTRESS
from zimam_v2.core import Detection
from zimam_v2.display import worker
from zimam_v2.video import load_model

def at(x=.3, label=DISTRESS, score=.6):
    return Detection(label,score,(x,.22,x+.10,.52))

class WaterTests(TestCase):
    def setUp(self):
        self.w = WaterReview()

    def test_motion_and_single_review(self):
        events=[]
        for i in range(10):
            rows,out=self.w.step(i/6,[at(.2+i*.024)])
            self.assertEqual(rows[0]['track_id'],1)
            events+=out
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['time_s'],.3333)
        self.assertTrue(rows[0]['confirmed'])
        closed=self.w.finish()
        self.assertEqual(closed[0]['case_id'],events[0]['case_id'])
        self.assertEqual(closed[0]['event'],'source_ended')
        self.assertFalse(self.w.finish())
        with self.assertRaises(ValueError):
            self.w.step(8,[])

    def test_low_score_visible_before_review(self):
        for i in range(4):
            rows,out=self.w.step(i/6,[at(score=.30)])
            self.assertFalse(out)
            self.assertFalse(rows[0]['confirmed'])
        self.assertEqual(len(self.w.step(4/6,[at(score=.30)])[1]),1)

    def test_missing_frame_interrupts_tentative_signal(self):
        for i,d in enumerate([[at()],[at()],[],[at()],[at()]]):
            self.assertFalse(self.w.step(i/6,d)[1])

    def test_two_people_boat_and_duplicates(self):
        for i in range(3):
            rows,out=self.w.step(i/6,[at(),at(.302),at(label='Person in water'),at(.8),at(label='Boat')])
            self.assertEqual(len(rows),3)
            self.assertEqual(len({x["track_id"] for x in rows}),3)
        self.assertEqual(len(out),2)
        self.assertNotEqual(out[0]['case_id'],out[1]['case_id'])

    def test_lost_signal_is_not_a_safety_verdict(self):
        for i in range(3):
            self.w.step(i/6,[at()])
        for i in range(3,14):
            rows,out=self.w.step(i/6,[at(label='Person in water')])
            self.assertFalse(out)
            self.assertEqual(rows[0]['track_id'],1)
        _,out=self.w.step(2.5,[at(label='Person in water')])
        self.assertEqual(out[0]['event'],'evidence_lost')
        self.assertFalse(self.w.finish())

    def test_gap_cannot_reuse_case(self):
        for i in range(3):
            self.w.step(i/6,[at()])
        rows,out=self.w.step(4,[at()])
        self.assertEqual(out[0]['event'],'source_gap')
        self.assertEqual(rows[0]['track_id'],2)
        self.assertFalse(rows[0]['confirmed'])

    def test_live_rate_limit(self):
        for i in range(9):
            self.assertFalse(self.w.step(i/30,[at()])[1])
        self.assertTrue(self.w.step(.30,[at()])[1])

    def test_no_session_state_leaks(self):
        p=worker.Pipeline.__new__(worker.Pipeline)
        from zimam_v2.core import ReviewEngine
        p.module='yamm'
        p.engine=ReviewEngine("yamm","desktop")
        p.water=self.w
        p.model=object()
        model=p.model
        for i in range(3):
            p.water.step(i/6,[at()])
        p.reset()
        self.assertIs(p.model,model)
        self.assertFalse(p.water.tracks)
        self.assertFalse(p.water.step(0,[at()])[1])

    def test_invalid_times_classes_and_model_rejected(self):
        self.w.step(1,[])
        for timestamp in (1,-1,float('nan')):
            with self.assertRaises(ValueError):
                self.w.step(timestamp,[])
        with self.assertRaises(ValueError):
            self.w.step(2,[at(label="unknown")])
        with TemporaryDirectory() as d:
            f=Path(d)/'fake.pt'
            f.write_bytes(b'wrong checkpoint')
            with self.assertRaisesRegex(ValueError,"differs"):
                load_model("yamm",f,y02=True)
            with self.assertRaisesRegex(ValueError,"Invalid Y02"):
                load_model("sadeem",f,y02=True)
