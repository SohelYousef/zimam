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

from zimam_v2.yamm_y10 import SwimEvidence,Water10
from zimam_v2.yamm_stroke import Stroke,describe_stroke

class TestY10(TestCase):
    def setUp(self):
        self.stroke=Stroke(LEGACY/'models/water-stroke-y10.npz')
        self.img=np.zeros((720,1440,3),np.uint8)
        self.v=np.ones(768)/np.sqrt(768.)
        self.sh=(np.zeros(13),np.zeros((10,10)),.4)
        self.seq=[(i/6,self.sh,36.,.9,self.v) for i in range(12)]
        self.box=(.3,.4,.32,.45)
        self.row=dict(track_id=1,box_xyxy=self.box)
        self.net=SimpleNamespace(stroke=SimpleNamespace(score=lambda _:self.pred),recent={2:(1.,SIGNAL,self.box,self.v)})
        self.state=SwimEvidence()
        self.pred=(.55,.9)
    def test_digest(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'w.npz';p.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Unexpected Y10'):Stroke(p)
    def test_features(self):
        x,v=describe_stroke(self.seq)
        self.assertEqual(x.shape,(50,))
        self.assertTrue(np.all(np.isfinite(self.stroke.score((x,v)))))
        self.assertTrue(np.allclose(self.stroke.score((x,v)),self.stroke.score(describe_stroke(self.seq))))
    def test_gaps_and_duplicates(self):
        self.assertIsNone(describe_stroke(self.seq[:6]))
        self.seq[-1]=self.seq[-2]
        self.assertIsNone(describe_stroke(self.seq))
        self.seq[-1]=(3.,*self.seq[-1][1:])
        self.assertIsNone(describe_stroke(self.seq))
    def choice(self,t=3.,glare=.1,vis=.4,kind=SIGNAL):
        def tentative(*args):
            self.state.sequence=deque([(t+(i-11)/6,self.sh,30.,.9,self.v) for i in range(12)])
            self.state.light=deque([glare]*7)
            self.state.last_sample=t
            self.net.recent[1]=(t,kind,self.box,self.v)
            return kind,.93,t-.4
        with patch('zimam_v2.yamm_y10.Intermittent.sample',side_effect=tentative),patch('zimam_v2.yamm_y10.short_metrics',return_value=(.85,vis)):
            return self.state.sample(t,self.img,self.row,self.net)
    def test_no_phantom_cooldown(self):
        self.assertIsNone(self.choice())
        self.assertNotIn(1,self.net.recent)
        self.assertIn(2,self.net.recent)
    def test_preserve_other_activity(self):
        self.assertEqual(self.choice(kind=STILL)[0],STILL)
    def test_recover_on_clear_signal(self):
        self.assertIsNone(self.choice())
        self.pred=(.15,.12)
        self.assertEqual(self.choice(3.17,.12,.87)[0],SIGNAL)
        self.assertIn(1,self.net.recent)
    def test_gap_clears_ambiguity(self):
        self.assertIsNone(self.choice())
        self.pred=(.12,.42)
        self.assertEqual(self.choice(5.,.04,.60)[0],SIGNAL)
    def test_glare_does_not_silence_reach(self):
        self.pred=(.15,.12)
        self.assertEqual(self.choice(3.,.3,.52)[0],SIGNAL)
    def test_glare_specific(self):
        self.pred=(.34,.49)
        self.assertIsNone(self.choice(3.,.18,.45))
        self.assertEqual(self.choice(4.,.001,.45)[0],SIGNAL)
    def test_existing_request_lives(self):
        self.state.active=dict(label=SIGNAL)
        self.assertEqual(self.choice()[0],SIGNAL)
    def test_restore_prior(self):
        self.net.recent[1]=(1.,STILL,self.box,self.v)
        self.assertIsNone(self.choice())
        self.assertEqual(self.net.recent[1][1],STILL)
    def test_pipeline_reset(self):
        net=SimpleNamespace(module='yamm',engine=ReviewEngine('yamm','desktop',Policy(score=.25)),angles=None,burst=None,stroke=self.stroke,context=None,reach=None,fast=None)
        Pipeline.reset(net)
        old=net.water
        self.assertIsInstance(old,Water10)
        old.model.recent[1]=123
        Pipeline.reset(net)
        self.assertIs(net.water.model.stroke,self.stroke)
        self.assertFalse(net.water.model.recent)
        self.assertIsNot(old,net.water)
