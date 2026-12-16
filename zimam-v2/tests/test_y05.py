from unittest import TestCase
from unittest.mock import Mock
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from zimam_v2.yamm_y05 import *
from zimam_v2.yamm_temporal import Classifier
from zimam_v2.display.common import LEGACY,check_events
from zimam_v2.display.worker import Pipeline
from zimam_v2.core import Policy,ReviewEngine

class TestY05(TestCase):
    def setUp(self):
        m=LEGACY/'models'
        with np.load(m/'water-verifier.npz') as v:
            verifier=SimpleNamespace(weight=v['W'],bias=v['bias'])
        self.ctx=Context(m/'water-context-y05.npz',Classifier(m/'water-motion-y04.npz',verifier))
        self.q=Water05(self.ctx)
        self.frame=np.full((480,854,3),160,np.uint8)
        self.frame[212:264,300:318]=10
        self.frame[212:264,592:610]=10
        self.vec=np.zeros(768)
        self.vec[0]=2**.5
        self.a=Detection(WATER,.6,(.32,.42,.40,.58))
        self.b=Detection(WATER,.6,(.665,.42,.745,.58))
    def test_digest(self):
        with TemporaryDirectory() as root:
            file=Path(root)/'wrong.npz'
            file.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Unexpected Y05'):Context(file,None)
    def test_no_new_distress(self):
        conf=Detection(DISTRESS,.94,self.a.box)
        events=[e for i in range(6) for e in self.q.step(i/6,[(conf,self.vec)],self.frame)[1]]
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['label'],DISTRESS)
        self.assertAlmostEqual(events[0]['time_s'],.3333)
    def test_species_rejection(self):
        self.ctx.W*=0;self.ctx.b=np.array([0.,0.,12.])
        self.assertFalse(self.ctx.classify([(self.a,self.vec)]))
        boat=Detection("Boat",.8,self.a.box)
        self.assertEqual(self.ctx.classify([(boat,None)])[0][0],boat)
    def test_weak_candidate_needs_support(self):
        tr=LinkedWater()
        faint=Detection(WATER,.13,self.a.box)
        self.assertFalse(tr.link(0,[(faint,self.vec,.81)],self.frame)[0])
        first=tr.link(.2,[(self.a,self.vec,.95)],self.frame)[0][0]
        later=tr.link(.4,[(faint,self.vec,.85)],self.frame)[0][0]
        self.assertEqual(first["track_id"],later["track_id"])
        self.assertEqual(later['score'],.13)
        self.assertFalse(tr.link(.6,[],self.frame)[0])
    def test_no_global_lockout_and_gap(self):
        self.ctx.W*=0;self.ctx.b=np.array([0.,12.,0.])
        self.ctx.decide=lambda x,X:np.array([.01,.01,.98])
        events=[]
        for i in range(30):
            _,ev=self.q.step(i/6,[(self.a,self.vec),(self.b,self.vec)],self.frame)
            events.extend(check_events(ev))
        self.assertEqual(len(events),2)
        self.assertEqual(len({e['track_id'] for e in events}),2)
        self.assertTrue(all(e['route']=='behavior_y05' for e in events))
        _,end=self.q.step(8,[],self.frame)
        self.assertEqual(len(end),2)
        self.assertFalse(self.q.model.recent)
        self.assertFalse(self.q.base.appearance)
    def test_reset(self):
        pipe=Pipeline.__new__(Pipeline)
        pipe.module="yamm";pipe.engine=ReviewEngine("yamm","desktop",Policy())
        pipe.context=self.ctx;pipe.water=self.q
        self.q.model.recent[123]=(.2,STILL,self.a.box,self.vec)
        pipe.reset()
        self.assertIsNot(pipe.water,self.q)
        self.assertIs(pipe.water.model.ctx,self.ctx)
        self.assertFalse(pipe.water.model.recent)
    def test_repeated_timestamps(self):
        self.q.step(.7,[],self.frame)
        with self.assertRaises(ValueError):self.q.step(.7,[],self.frame)
        self.q.finish()
        with self.assertRaises(ValueError):self.q.step(.8,[],self.frame)
