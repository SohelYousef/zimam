from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import deque
import numpy as np
from zimam_v2.display.common import LEGACY
from zimam_v2.display.worker import Pipeline
from zimam_v2.yamm_angles import Angles,describe_window
from zimam_v2.yamm_y08 import MultiView,Water08,supports
from zimam_v2.yamm_temporal import SIGNAL,STILL
from zimam_v2.core import ReviewEngine,Policy

class TestY08(TestCase):
    def setUp(self):
        self.model=Angles(LEGACY/'models/water-angles-y08.npz')
        self.v=np.ones(768)/np.sqrt(768.)
        self.sh=(np.zeros(13),np.zeros((10,10)),.4)
        self.seq=[(i/6,self.sh,36.,.9,self.v) for i in range(11)]
        self.good=(.87,.76,.76,39,.16,.075,.082,.05,.63)
    def test_tamper(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'arrays';p.write_bytes(b'unexpected')
            with self.assertRaisesRegex(ValueError,'Unexpected Y08'):Angles(p)
    def test_short(self):
        self.assertIsNone(describe_window(self.seq[:-1]))
    def test_time_gap(self):
        self.seq[-1]=(2.2,*self.seq[-1][1:])
        self.assertIsNone(describe_window(self.seq))
        self.seq[-1]=self.seq[-2]
        self.assertIsNone(describe_window(self.seq))
    def test_frozen(self):
        x,v=describe_window(self.seq)
        self.assertEqual(x.shape,(72,))
        scores=self.model.scores((x,v))
        self.assertTrue(np.isfinite(scores).all())
        self.assertFalse(supports((1,1,1,35,x[11],x[13],x[56],x[71],x[67]),1920))
    def test_glare(self):
        self.assertTrue(supports(self.good,1920,True))
        self.assertFalse(supports((.71,*self.good[1:]),1920,True))
        self.assertFalse(supports((.95,.95,.18,*self.good[3:]),1920))
    def test_reset(self):
        net=SimpleNamespace(module='yamm',engine=ReviewEngine('yamm','desktop',Policy(score=.25)),angles=self.model,context=None,reach=None,fast=None)
        Pipeline.reset(net)
        old=net.water
        self.assertIsInstance(old,Water08)
        self.assertIs(old.model.angles,self.model)
        old.model.recent[19]=123
        Pipeline.reset(net)
        self.assertNotEqual(old,net.water)
        self.assertFalse(net.water.model.recent)
    def test_consistency_and_independent_tracks(self):
        net=SimpleNamespace(recent={},seen={})
        f=np.zeros((720,1440,3),np.uint8)
        def apply(n,x):
            b=(x,.48,x+.02,.52);net.seen[n]=b
            row={'track_id':n,'box_xyxy':b}
            obj=MultiView()
            out=[]
            for t in [1.,1.17,1.33,1.50,1.67]:
                obj.sequence.append((t,self.sh,30.,1.,self.v))
                out.append(obj.sample(t,f,row,net))
            return out
        with patch('zimam_v2.yamm_y08.Early.sample',return_value=None),patch('zimam_v2.yamm_y08.metrics',return_value=self.good):
            r=apply(1,.3)
            self.assertEqual(r[:3],[None]*3)
            self.assertEqual(r[3][0],SIGNAL)
            self.assertIsNone(r[4])
            self.assertFalse(any(apply(2,.3)))
            self.assertEqual(apply(3,.6)[3][0],SIGNAL)
    def test_prior_result_kept(self):
        result=(STILL,.94,.7)
        with patch('zimam_v2.yamm_y08.Early.sample',return_value=result):
            self.assertIs(MultiView().sample(2,np.zeros((50,50,3)),{},None),result)
