from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from zimam_v2.display.common import LEGACY
from zimam_v2.display.worker import Pipeline
from zimam_v2.yamm_fast import Short,signature
from zimam_v2.yamm_y06 import Water06
from zimam_v2.yamm_y07 import Water07,Early,bright,restore
from zimam_v2.yamm_temporal import WATER,SIGNAL,Classifier
from zimam_v2.yamm_reach import Motion,describe
from zimam_v2.yamm_y05 import Context
from zimam_v2.core import Policy,ReviewEngine,Detection

class TestY07(TestCase):
    def setUp(self):
        m=LEGACY/'models'
        with np.load(m/'water-verifier.npz') as v:
            verifier=SimpleNamespace(weight=v['W'],bias=v['bias'])
        self.ctx=Context(m/'water-context-y05.npz',Classifier(m/'water-motion-y04.npz',verifier))
        self.fast=Short(m/'water-fast-y07.npz')
        self.motion=Motion(m/'water-reach-y06.npz')
        self.q=Water07(self.ctx,self.motion,self.fast)
        self.vec=np.zeros(768);self.vec[0]=2**.5
        self.box=(.44,.50,.46,.54)
        self.small=(Detection(WATER,.8,self.box),self.vec)
        self.im=np.full((720,1440,3),220,np.uint8)
        self.ctx.W*=0;self.ctx.b=np.array([9.,0.,0.])
    def test_digest(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'different.npz';f.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Unexpected Y07'):Short(f)
    def test_brightness_ring(self):
        self.assertTrue(bright(self.im,self.box))
        self.im[:]=30;self.im[360:389,635:662]=255
        self.assertFalse(bright(self.im,self.box))
        self.assertFalse(bright(self.im,(0.,0.,.01,.01)))
    def test_recovery_requires_support(self):
        self.fast.recover=lambda vec:.94
        self.assertFalse(self.q.step(0,[],self.im,[self.small])[0])
        boxes,events=self.q.step(.17,[],self.im,[self.small])
        self.assertEqual(len(boxes),1);self.assertEqual(events,[])
        self.assertEqual(self.q.step(.34,[],self.im,[])[0],[])
        self.assertFalse(self.q.step(2,[],self.im,[self.small])[0])
        self.q.finish()
        self.assertFalse(self.q.model.reserve)
    def test_animal_not_recovered(self):
        self.fast.recover=lambda vec:.98
        self.ctx.b=np.array([0.,0.,10.])
        for i in range(10):self.assertEqual(self.q.step(i/6,[],self.im,[self.small]),([],[]))
    def test_reset(self):
        self.q.model.reserve.append(self.small)
        p=SimpleNamespace(engine=ReviewEngine("yamm","desktop",Policy(score=.25)),context=self.ctx,
                          module="yamm",reach=self.motion,fast=self.fast,water=self.q)
        Pipeline.reset(p)
        self.assertIsInstance(p.water,Water07)
        self.assertIs(p.water.model.fast,self.fast)
        self.assertFalse(p.water.model.reserve)
    def test_window_length_and_gap(self):
        z=describe(self.im[:40,:40])
        a=[(i/6,z,30,.9,self.vec) for i in range(8)]
        self.assertIsNone(signature(a[:-1],self.motion,self.ctx))
        x=signature(a,self.motion,self.ctx)
        self.assertEqual(x.shape,(860,))
        self.assertTrue(np.all(np.isfinite(x)))
        a[-1]=(2,z,30,.9,self.vec)
        self.assertIsNone(signature(a,self.motion,self.ctx))
    def test_no_alert_from_frozen_glare(self):
        self.ctx.b=np.array([0.,10.,0.])
        self.fast.reach=lambda x:.99
        for i in range(28):
            self.assertFalse(self.q.step(i/6,[self.small],self.im)[1])
    def test_short_branch_requires_consecutive_support_and_same_track(self):
        net=self.q.model
        z=describe(self.im[:40,:40])
        net.seen={1:self.box};self.fast.reach=lambda x:.91
        x=np.zeros(860);x[76]=.96;x[13]=.11;x[15]=.055
        state=Early()
        row={'box_xyxy':self.box,'track_id':1,'score':.83}
        with patch('zimam_v2.yamm_y07.ArmEvidence.sample',return_value=None),patch('zimam_v2.yamm_y07.signature',return_value=x):
            for i in range(7):state.sequence.append((i/6,z,30,.9,self.vec))
            results=[]
            for j in [7,8,9]:
                state.sequence.append((j/6,z,30,.9,self.vec))
                results.append(state.sample(j/6,self.im,row,net))
            self.assertIsNone(results[0])
            self.assertEqual(results[1][0],SIGNAL)
            self.assertIsNone(results[2])
