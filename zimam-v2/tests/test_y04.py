from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock,patch
from tempfile import TemporaryDirectory
import numpy as np
from zimam_v2.yamm_temporal import *
from zimam_v2.core import Detection,Policy,ReviewEngine
from zimam_v2.display.worker import Pipeline
from zimam_v2.display.common import check_events,check_row,NAMES,LEGACY
from zimam_v2.display import i18n

class TestY04(TestCase):
    def setUp(self):
        self.frame=np.full((220,480,3),145,np.uint8)
        cv2.ellipse(self.frame,(100,110),(12,30),20,0,360,(10,20,20),-1)
        cv2.ellipse(self.frame,(360,110),(12,30),20,0,360,(10,20,20),-1)
        self.a=Detection(WATER,.6,(.125,.32,.29,.68))
        self.b=Detection(WATER,.6,(.67,.32,.83,.68))
        self.net=Mock()
        self.net.predict.return_value=(.01,.98,.01)
        self.q=BehaviorReview(self.net)

    def test_isolation_timing_and_finish(self):
        events=[]
        for i in range(25):
            rows,ev=self.q.step(i/6,[self.a,self.b],self.frame)
            events+=check_events(ev)
            for row in rows:check_row(row)
        self.assertEqual(len(events),2)
        self.assertEqual(len(set(x['track_id'] for x in events)),2)
        self.assertTrue(all(x['time_s']>=1.9 and x['label']==SIGNAL for x in events))
        self.assertEqual(len(self.q.finish()),2)
        self.assertFalse(self.q.finish())
    def test_gap_cannot_reuse_old_motion(self):
        for i in range(10):
            self.assertFalse(self.q.step(i/6,[self.a],self.frame)[1])
        for i in range(10):
            self.assertFalse(self.q.step(2.4+i/6,[self.a],self.frame)[1])
        with self.assertRaises(ValueError):self.q.step(2.,[],self.frame)
    def test_still_is_not_distress(self):
        self.net.predict.return_value=(.01,.01,.98)
        events=[e for i in range(26) for e in self.q.step(i/6,[self.a],self.frame)[1]]
        self.assertEqual([x['label'] for x in events],[STILL])
        self.assertGreaterEqual(events[0]['time_s'],2.55)
        self.assertEqual(self.q.step(7,[],self.frame)[1][0]['event'],'source_gap')
    def test_swim_and_boat(self):
        self.net.predict.return_value=(.9,.05,.05)
        for i in range(23):
            _,ev=self.q.step(i/6,[self.a,Detection("Boat",.92,self.b.box)],self.frame)
            self.assertFalse(ev)
        self.assertEqual(len(self.q.by_id),1)
    def test_original_alarm(self):
        det=Detection(DISTRESS,.62,self.a.box)
        events=[e for i in range(10) for e in self.q.step(i/6,[det],self.frame)[1]]
        self.assertEqual([x['label'] for x in events],[DISTRESS])
        self.assertAlmostEqual(events[0]['time_s'],.3333)
        self.net.predict.assert_not_called()
    def test_reuse_net_only(self):
        pipe=Pipeline.__new__(Pipeline)
        pipe.module="yamm";pipe.engine=ReviewEngine("yamm","desktop",Policy())
        pipe.water=self.q;pipe.temporal=self.net
        pipe.reset()
        self.assertIsNot(pipe.water,self.q)
        self.assertIs(pipe.water.model,self.net)
    def test_integrity(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'fake.npz';f.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Unexpected Y04'):Classifier(f,None)
        net=Classifier(LEGACY/'models/water-motion-y04.npz',None)
        self.assertAlmostEqual(sum(net(net.mu)),1.)
    def test_translations(self):
        for key in (SIGNAL,STILL):
            self.assertEqual(len(i18n.TABLE[dict.__getitem__(NAMES,key)]),7)
    def test_tiny_and_uniform_are_ignored(self):
        self.assertIsNone(observe(0,self.frame,(.0,.0,.01,.01),1.))
        self.assertIsNone(observe(0,self.frame*0,self.a.box,1.))
