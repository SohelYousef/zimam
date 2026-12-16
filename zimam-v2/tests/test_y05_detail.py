from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from zimam_v2.yamm_y05 import Context, WATER, DISTRESS, Detection
from zimam_v2.display.worker import Pipeline

class DetailTests(TestCase):
    def test_keep_only_small_people(self):
        frame=np.zeros((100,1600,3),np.uint8)
        obj=SimpleNamespace(verifier=SimpleNamespace(net=None))
        box=(.5,.1,.521,.31)
        ds=[Detection(DISTRESS,.5,box),Detection(WATER,.07,box),
            Detection(WATER,.4,(.2,.1,.6,.7)),Detection(WATER,.6,(.2,.1,.201,.105))]
        self.assertEqual(Context.detail(obj,frame,ds),[])
        with patch("zimam_v2.yamm_y05.encode",return_value=list(range(10))) as enc:
            res=Context.detail(obj,frame,ds+[Detection(WATER,.12,box)]*12)
            self.assertEqual(len(enc.call_args.args[1]),10)
            self.assertTrue(all(d.score==.12 for d,_ in res))
            self.assertEqual(res[-1][-1],9)

    def test_second_pass_opt_in_and_resolution(self):
        fake=SimpleNamespace(module="yamm",engine=SimpleNamespace(policy=SimpleNamespace(score=.25)),
                             context=SimpleNamespace(candidates=lambda *x:[1],detail=lambda *x:[2]),
                             water=SimpleNamespace(step=lambda t,x,f:x),device="cuda",model=None)
        with patch("zimam_v2.video.predict",return_value=[]) as p:
            for mode,width,count in [(False,1920,1),(True,1400,1),(True,1920,2)]:
                fake.detail=mode
                out=Pipeline.step(fake,np.zeros((100,width,3),np.uint8),0.)
                self.assertEqual(len(out),count)
                self.assertEqual(p.call_count,count)
                if count==2:self.assertEqual(p.call_args.kwargs["size"],1536)
                p.reset_mock()
