import unittest
from types import SimpleNamespace
from zimam_v2.core import Detection,ReviewEngine
from zimam_v2.sadeem_motion import Change, Motion, Assisted, choose, compact, remap
from zimam_v2.video import S04_SHA, checkpoint_hash

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


BOX=(.42,.42,.55,.55)
WEAK=Detection("Fire-Smoke",.19,BOX)
STRONG=Detection("Fire-Smoke",.72,BOX)
MOTION=Change(14,1,.5,.2,.3)


class MotionTests(unittest.TestCase):
    def test_version_isolation(self):
        self.assertEqual(checkpoint_hash("sadeem",False,s04=True),S04_SHA)
        self.assertNotEqual(checkpoint_hash("sadeem",False),S04_SHA)
        self.assertRaises(ValueError,checkpoint_hash,"yamm",False,s04=True)
        self.assertRaises(ValueError,checkpoint_hash,"sadeem",False,s03=True,s04=True)

    def test_rise_or_expansion_only_for_supplementary_boxes(self):
        mode=Assisted(ReviewEngine("sadeem","camera"))
        mode.motion.measure=lambda box:Change(15,1,3,0,0)
        for t in (0,.3,.6):
            self.assertEqual(mode.step(t,[WEAK],directional=True),([],[]))
        for t in (1,1.3,1.6):
            events,trace=mode.step(t,[STRONG],directional=True)
        self.assertEqual(events[0]["event"],"review_requested")
        self.assertEqual(trace,[])
        for delta in [Change(6,1,.01,.16,0),Change(6,1,.01,0,.12)]:
            mode=Assisted(ReviewEngine("sadeem","camera"))
            mode.motion.measure=lambda box:delta
            for t in (0,.3,.6):
                events,trace=mode.step(t,[],[STRONG],directional=True)
            self.assertEqual(events[0]["score"],STRONG.score)
            self.assertEqual(trace[0]["kind"],"detail")

    def test_gap_cancels_tentative_motion(self):
        mode=Assisted(ReviewEngine("sadeem","gap"))
        mode.motion.measure=lambda box:MOTION
        for t in (0,.33,3,3.33):
            self.assertFalse(mode.step(t,[WEAK],directional=True)[0])
        result=mode.step(3.66,[WEAK],directional=True)[0]
        self.assertEqual(result[0]["first_seen_s"],3)

    def test_global_or_static_change_cannot_promote(self):
        for signal in [None, Change(10,11,.9,.8,.5),Change(0,0,0,0,0),Change(5,1,0,0,0)]:
            gate=SimpleNamespace(measure=lambda box:signal)
            self.assertEqual(choose(gate,[WEAK],[],.35),([],[]))
            self.assertEqual(choose(gate,[STRONG],[],.35),([STRONG],[]))

    def test_persistence_and_raw_confidence(self):
        mode=Assisted(ReviewEngine("sadeem","UNIT"))
        mode.motion.measure=lambda box:MOTION
        self.assertEqual(mode.step(0,[WEAK])[0],[])
        self.assertEqual(mode.step(.33,[WEAK])[0],[])
        events,stats=mode.step(.66,[WEAK])
        self.assertEqual(events[0]["event"],"review_requested")
        self.assertAlmostEqual(events[0]["score"],WEAK.score)
        self.assertEqual(stats[0]["kind"],"motion")
        self.assertEqual(mode.finish()[0]["event"],"source_ended")

    def test_no_score_invention_or_double_votes(self):
        gate=SimpleNamespace(measure=lambda box:MOTION)
        self.assertEqual(choose(gate,[],[],.35),([],[]))
        self.assertEqual(choose(gate,[WEAK],[STRONG],.35)[0],[STRONG])
        self.assertEqual(choose(gate,[STRONG],[STRONG],.35),([STRONG],[]))
        self.assertEqual(choose(gate,[WEAK],[],.8),([],[]))
        self.assertFalse(compact((0,0,1,.5)))
        self.assertFalse(compact((.3,.3,.3001,.3001)))

    def test_coordinates(self):
        item=remap(Detection("Fire-Smoke",.5,(0,0,1,1)),(.3,.4,.7,.8))
        self.assertEqual(item.box,(.3,.4,.7,.8))
        self.assertRaises(ValueError,Assisted,ReviewEngine("yamm","bad"))

    @unittest.skipUnless(cv2 is not None,"needs video dependencies")
    def test_bg_registration_and_moving_patch(self):
        bg=cv2.GaussianBlur(np.random.default_rng(7).integers(10,180,(300,450,3),dtype=np.uint8),(5,5),0)
        m=Motion()
        m.update(bg,0)
        self.assertIsNone(m.window())
        moved=cv2.warpAffine(bg,np.float32([[1,0,4],[0,1,3]]),(450,300))
        m.update(moved,.33)
        self.assertEqual(m.quality,"aligned")
        self.assertFalse(m.measure(BOX).active)
        changed=moved.copy()
        cv2.circle(changed,(218,146),16,(225,225,225),-1)
        m.update(changed,.66)
        self.assertTrue(m.measure(BOX).active)
        self.assertIsNotNone(m.window())
        m.update(bg,4)
        self.assertIsNone(m.window())
        self.assertIsNone(m.measure(BOX))
        self.assertRaises(ValueError,m.update,bg,4)

    @unittest.skipUnless(cv2 is not None,"needs video dependencies")
    def test_untextured_cut(self):
        m=Motion()
        m.update(np.zeros((180,270,3),np.uint8),0)
        m.update(np.full((180,270,3),240,np.uint8),.3)
        self.assertIsNone(m.window())
        self.assertIsNone(m.measure(BOX))
