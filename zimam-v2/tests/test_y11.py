from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from zimam_v2.yamm_recovery import Recovery,Continuity
from zimam_v2.yamm_temporal import WATER,SIGNAL,STILL
from zimam_v2.display.common import LEGACY
from zimam_v2.display import skin,i18n
from zimam_v2.yamm import DISTRESS

class TestY11(TestCase):
    def setUp(self):
        self.p=Continuity(Recovery(LEGACY/'models/water-recovery-y11.npz'))
        self.v=np.zeros(768);self.v[0]=2**.5
        self.box=(.48,.46,.50,.49)
    def frame(self,t,ids=(),size=(1920,1012),motion=None,label=WATER):
        rows=[dict(track_id=n,label=label,box_xyxy=self.box) for n in ids]
        ev=[dict(track_id=n,label=label) for n in ids]
        return self.p.update(t,size,rows,ev,{n:(self.box,self.v,.99,motion) for n in ids})
    def history(self,ids=(1,)):
        for t in (0.,.17,.34,.51,.68):self.frame(t,ids)
        for t in (.85,1.,1.17,1.34):self.assertEqual(self.frame(t),([],[]))
    def test_return_no_invented_box(self):
        self.history()
        rows,events=self.frame(1.7,(7,))
        self.assertEqual([rows[0]['track_id'],events[0]['track_id']],[1,1])
        self.assertTrue(rows[0]['reacquired'])
        self.assertEqual(self.frame(1.87,(7,))[0][0]['track_id'],1)
        self.assertFalse(self.frame(2.6,(7,))[0][0].get('reacquired'))
    def test_two_competing_candidates(self):
        self.history()
        self.assertEqual([r['track_id'] for r in self.frame(1.7,(2,3))[0]],[2,3])
    def test_two_matching_prior_tracks(self):
        self.history((1,2))
        self.assertEqual(self.frame(1.7,(3,))[0][0]['track_id'],3)
    def test_visible_is_never_reused(self):
        self.history()
        self.assertEqual([r['track_id'] for r in self.frame(1.7,(1,3))[0]],[1,3])
    def test_timeout(self):
        self.history()
        self.frame(2.4)
        self.assertEqual(self.frame(3.1,(9,))[0][0]['track_id'],9)
    def test_cut(self):
        self.history()
        self.assertEqual(self.frame(1.7,(7,),(1400,800))[0][0]['track_id'],7)
    def test_different_appearance(self):
        self.history();self.v=-self.v
        self.assertEqual(self.frame(1.7,(8,))[0][0]['track_id'],8)
    def test_gap_in_source(self):
        self.history()
        self.assertEqual(self.frame(2.9,(8,))[0][0]['track_id'],8)
    def test_far_away(self):
        self.history();self.box=(.1,.1,.13,.14)
        self.assertEqual(self.frame(1.7,(9,))[0][0]['track_id'],9)
    def test_tamper(self):
        with TemporaryDirectory() as td:
            f=Path(td)/'bad.npz';f.write_bytes(b'changed')
            with self.assertRaises(ValueError):Recovery(f)
    def test_labels(self):
        for label in [SIGNAL,STILL,DISTRESS]:
            self.assertEqual(skin.description(dict(label=label,swim_motion=True)),skin.description(dict(label=label)))
        self.assertEqual(len(i18n.TABLE['عاد التتبّع']),7)
        self.assertEqual(len(i18n.TABLE['حركة سباحة محتملة']),7)
    def test_never_suppress_review(self):
        self.history()
        rows,events=self.frame(1.65,(5,),motion=np.ones(12),label=SIGNAL)
        self.assertEqual(events[0]['label'],SIGNAL)
        self.assertFalse(rows[0].get('swim_motion'))
