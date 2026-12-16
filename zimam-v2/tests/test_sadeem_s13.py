"""S13 regression tests independent of the private training files."""
import io
import wave
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zimam_v2.sadeem_s13 import Incidents, Head, refine
from zimam_v2.display.alarm import cue, pattern
from zimam_v2.display.common import check_events
from zimam_v2.display import i18n


def region(label="smoke", box=(.15,.2,.3,.4), score=.98):
    return dict(label=label,box_xyxy=box,score=score)


def request(t, box=(.15,.2,.3,.4)):
    return dict(region("Fire-Smoke",box),event="review_requested",time_s=t)


class S13(unittest.TestCase):
    def test_patch_integrity(self):
        with TemporaryDirectory() as folder:
            f = Path(folder)/"regions.npz"
            f.write_bytes(b"not the S13 head")
            with self.assertRaises(ValueError):
                Head(f)

    def test_materials_stay_independent(self):
        smoke = region()
        fog = dict(region(box=(.55,.65,.79,.80)),mist_score=.98)
        flame = region("flame",(.18,.31,.24,.39))
        plume = dict(smoke,mist_score=.99)
        result = refine([plume,fog],[flame,flame])
        self.assertEqual([x["label"] for x in result],["flame","smoke","fog"])
        self.assertEqual(result[0]["box_xyxy"],flame["box_xyxy"])
        self.assertEqual(refine([smoke],[region("flame",score=.3)]),[smoke])

    def test_review_not_vetoed_by_mist(self):
        boxes = refine([dict(region(),mist_score=.94)],[])
        out = Incidents().step(2.,boxes,None,[request(2.)])
        self.assertEqual(out[0]["event"],"review_requested")

    def test_nearby_separate_and_repeated_events(self):
        c = Incidents()
        other = request(1.,(.31,.2,.45,.4))
        out = c.step(1.,[],None,[request(1.),other])
        self.assertEqual([a["incident_id"] for a in out],["F1","F2"])
        more = check_events(c.step(2.,[],None,[request(2.)]))
        self.assertEqual(more[0]["event"],"incident_update")
        self.assertEqual(more[0]["incident_id"],"F1")
        self.assertEqual(c.step(6.,[],None,[request(6.)])[0]["event"],"review_requested")

    def test_new_alarm_after_gap_without_evidence(self):
        c = Incidents()
        c.step(0.,[],None,[request(0.)])
        for i in range(1,21):
            c.step(i,[],None,[])
        self.assertEqual(c.step(21.,[],None,[request(21.)])[0]["event"],"review_requested")

    def test_camera_offset_and_reset(self):
        c = Incidents()
        c.step(0.,[],None,[request(0.)])
        m = {"matrix":[[1,0,.4],[0,1,.1]]}
        moved = request(1.,(.55,.3,.70,.5))
        self.assertEqual(c.step(1.,[],m,[moved])[0]["event"],"incident_update")
        self.assertEqual(Incidents().step(1.,[],None,[moved])[0]["event"],"review_requested")

    def test_persistent_supplement(self):
        c = Incidents()
        flame = region("flame")
        events = [e for i in range(10) for e in c.step(i/3,[flame],None,[])]
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]["route"],"s13_flame")
        self.assertEqual(events[0]["time_s"],.6667)

    def test_audio_level_and_frequency(self):
        previous = (0,0.,1.)
        for score in (25,55,78,95):
            n, gain, gap = pattern(score/100.)
            self.assertGreater(n,previous[0])
            self.assertGreater(gain,previous[1])
            self.assertLess(gap,previous[2])
            previous = n,gain,gap
            with wave.open(io.BytesIO(cue(score))) as stream:
                self.assertEqual(stream.getframerate(),24000)
                self.assertEqual(stream.getnchannels(),1)
                self.assertLess(stream.getnframes(),24000)

    def test_catalogue(self):
        self.assertEqual(len(i18n.LANGUAGES),7)
        for key,row in i18n.TABLE.items():
            self.assertEqual(len(row),7)
            self.assertTrue(all(x.strip() for x in row),key)
