from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from zimam_v2.yamm_y06 import Water06,additional
from zimam_v2.yamm_y05 import Context
from zimam_v2.yamm_reach import Motion,features,describe
from zimam_v2.yamm_heat import Locator
from zimam_v2.yamm_temporal import Classifier,WATER
from zimam_v2.display.common import LEGACY
from zimam_v2.display.worker import Pipeline
from zimam_v2.core import Policy,Detection,ReviewEngine

class TestY06(TestCase):
    def setUp(self):
        m=LEGACY/'models'
        with np.load(m/'water-verifier.npz') as v:
            verifier=SimpleNamespace(weight=v['W'],bias=v['bias'])
        self.ctx=Context(m/'water-context-y05.npz',Classifier(m/'water-motion-y04.npz',verifier))
        self.ctx.W*=0
        self.ctx.b=np.array([0.,12.,0.])
        self.motion=Motion(m/'water-reach-y06.npz')
        self.water=Water06(self.ctx,self.motion)
        self.im=np.full((720,1440,3),120,np.uint8)
        self.vec=np.zeros(768);self.vec[0]=2**.5
        self.pair=(Detection(WATER,.88,(.32,.42,.34,.452)),self.vec)
    def test_digest(self):
        with TemporaryDirectory() as root:
            file=Path(root)/'wrong.npz'
            file.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Unexpected Y06'):Motion(file)
            with self.assertRaisesRegex(ValueError,'Unexpected Y06'):Locator(file,'cpu')
    def test_repeated_support(self):
        self.assertFalse(self.water.step(0,[],self.im,[self.pair])[0])
        self.assertEqual(len(self.water.step(.16,[],self.im,[self.pair])[0]),1)
        self.assertFalse(self.water.step(2,[],self.im,[self.pair])[0])
        self.water.finish()
        self.assertEqual(self.water.model.pending,[])
    def test_animal(self):
        self.ctx.b=np.array([0.,0.,12.])
        for i in range(25):
            self.assertEqual(self.water.step(i/6,[],self.im,[self.pair]),([],[]))
    def test_one_box_per_detection(self):
        for j in range(5):
            out,_=self.water.step(j/6,[self.pair],self.im,[self.pair])
            self.assertEqual(len(out),1)
    def test_sustained_signal_only(self):
        s=describe(self.im[:40,:40])
        self.assertIsNone(features([(0,s),(.2,s)]))
        x=features([(j/6,s) for j in range(14)])
        self.assertEqual(x.shape,(73,))
        self.assertTrue(0<=self.motion.score(x)<=1)
        self.assertFalse(any(self.water.step(j/6,[self.pair],self.im)[1] for j in range(22)))
    def test_resets(self):
        self.water.step(0,[],self.im,[self.pair])
        p=SimpleNamespace(engine=ReviewEngine("yamm","desktop",Policy(score=.25)),context=self.ctx,
                          module="yamm",reach=self.motion,water=self.water)
        Pipeline.reset(p)
        self.assertIsInstance(p.water,Water06)
        self.assertIs(p.water.model.motion,self.motion)
        self.assertFalse(p.water.model.pending)
    def test_no_extra_on_sd(self):
        self.assertEqual(additional(None,None,self.im[:480,:640]),[])
    def test_heatmap_cpu(self):
        detector=Locator(LEGACY/'models/water-heat-y06.npz','cpu')
        self.assertEqual(len(detector.batch([self.im])),1)
