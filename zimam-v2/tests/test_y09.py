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

from zimam_v2.yamm_burst import Burst, deglint, prepare, motion
from zimam_v2.yamm_edge import clip_box, strips
from zimam_v2.yamm_y09 import Intermittent, Water09, strong, add_edges, same_edge
from zimam_v2.core import Detection
from zimam_v2.yamm_temporal import WATER

class TestY09(TestCase):
    def setUp(self):
        self.model=Burst(LEGACY/'models/water-burst-y09.npz')
        self.v=np.ones(768)/np.sqrt(768.)
        self.sh=(np.zeros(13),np.zeros((10,10)),.4)
        self.seq=[(i/6,self.sh,36.,.9,self.v) for i in range(7)]
        self.good=(.87,.79,.76,39,.16,.075,.082,.05,.59)
    def test_integrity(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'arrays';p.write_bytes(b'unexpected')
            with self.assertRaisesRegex(ValueError,'Unexpected Y09'):Burst(p)
    def test_sequence(self):
        self.assertIsNone(motion(self.seq[:6]))
        x,v=motion(self.seq)
        self.assertEqual(x.shape,(70,))
        self.assertTrue(np.isfinite(self.model.scores((x,v))).all())
        self.assertFalse(strong((1,1,1,35,x[11],x[13],x[56],x[68],x[0]),False,1920))
        self.seq[-1]=(2.,*self.seq[-1][1:])
        self.assertIsNone(motion(self.seq))
        self.seq[-1]=self.seq[-2]
        self.assertIsNone(motion(self.seq))
    def test_real_pixels_only(self):
        for side in range(4):
            self.assertIsNone(clip_box(side,(15,-18,35,-1),506))
            self.assertIsNone(clip_box(side,(15,-18,35,7),506))
            b=clip_box(side,(15,-6,35,12),506)
            self.assertTrue(all(0<=x<=1 for x in b))
            self.assertEqual(b[(1,3,0,2)[side]],int(side%2))
        self.assertTrue(same_edge((.0,.3,.04,.34),(.02,.4,.051,.43)))
        self.assertFalse(same_edge((.0,.3,.04,.34),(.961,.4,1,.43)))
    def test_tiny_images(self):
        f=np.zeros((720,1440,3),np.uint8)
        tiles,h=strips(f)
        self.assertEqual(tiles.shape,(4,96,960,3))
        self.assertEqual(h,480)
    def test_non_destructive(self):
        f=np.full((720,1440,3),60,np.uint8)
        f[200:235,500:550]=215
        self.assertIs(prepare(f,(.33,.27,.37,.33))[0],f)
        f[1:90:4,1:90:4]=255
        before=f.copy()
        filtered,r=prepare(f,(0,0,.022,.046))
        self.assertGreater(r,.006)
        self.assertTrue((f==before).all())
        self.assertLess(filtered[1,1,0],f[1,1,0])
        self.assertTrue((filtered[100:]==before[100:]).all())
    def test_edges_no_duplicates_or_weak_seed(self):
        net=SimpleNamespace(ctx=SimpleNamespace(W=np.zeros((768,3)),b=np.zeros(3)),base=SimpleNamespace(tracks={}))
        b=(0.,.3,.03,.36)
        records=[]
        with patch('zimam_v2.yamm_y09.probabilities',return_value=(0.,.92,.01)):
            add_edges(net,1.,records,[(Detection(WATER,s,b),self.v) for s in [.51]])
            self.assertFalse(records)
            add_edges(net,1.,records,[(Detection(WATER,s,b),self.v) for s in [.95,.92]])
            self.assertEqual(len(records),1)
    def test_reset(self):
        net=SimpleNamespace(module='yamm',engine=ReviewEngine('yamm','desktop',Policy(score=.25)),angles=None,burst=self.model,context=None,reach=None,fast=None)
        Pipeline.reset(net)
        old=net.water
        self.assertIsInstance(old,Water09)
        self.assertIs(old.model.burst,self.model)
        old.model.recent[19]=123
        Pipeline.reset(net)
        self.assertNotEqual(old,net.water)
        self.assertFalse(net.water.model.recent)
    def test_glint_gate(self):
        self.assertTrue(strong(self.good,True,1920))
        self.assertFalse(strong((.74,*self.good[1:]),True,1920))
        self.assertTrue(strong((.74,*self.good[1:]),False,1920))
        self.assertFalse(strong((.96,.96,.28,*self.good[3:]),True,1920))
    def test_intermittent_and_reset(self):
        f=np.zeros((720,1440,3),np.uint8)
        def apply(interval):
            net=SimpleNamespace(recent={},seen={})
            row={'track_id':1,'box_xyxy':(.3,.4,.33,.43)}
            obj=Intermittent()
            out=[]
            bad=(.25,*self.good[1:])
            with patch('zimam_v2.yamm_y09.MultiView.sample',return_value=None),patch('zimam_v2.yamm_y09.short_metrics',side_effect=[self.good,bad,self.good,bad,self.good,self.good]):
                for t in [1.,1.16,1.33,1.5+interval,1.67+interval,1.83+interval]:
                    obj.sequence.append((t,self.sh,30.,1.,self.v))
                    out.append(obj.sample(t,f,row,net))
            return out
        r=apply(0)
        self.assertEqual(r[:4],[None]*4)
        self.assertEqual(r[4][0],SIGNAL)
        self.assertIsNone(r[5])
        self.assertFalse(any(apply(.6)))
    def test_prior_result_kept(self):
        result=(STILL,.94,.7)
        with patch('zimam_v2.yamm_y09.MultiView.sample',return_value=result):
            self.assertIs(Intermittent().sample(2,np.zeros((720,1440,3),np.uint8),{'box_xyxy':(0,0,.01,.01),'track_id':0},SimpleNamespace(recent={})),result)
