"""Offline checks for the ZIMAM desktop. No model, network or camera access."""
import importlib.util
import json
import subprocess
import sys
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from zimam_v2.display import common, worker


def event():
    return dict(event="review_requested", time_s=1., label="Fire-Smoke", score=.87,
                route="light_motion", track_id="L1")


def sample(index=0):
    box = dict(label="smoke", score=.86, box_xyxy=[.1,.1,.4,.6], track_id="L1")
    return dict(frame=index, shape=[480,270], at=float(index), boxes=[box],
                events=[event()] if index else [])


class Sources(unittest.TestCase):
    def test_video_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"فيديو.MP4"
            f.touch()
            with self.assertRaises(common.Problem):
                common.source("file", str(f))
            f.write_bytes(b"example")
            self.assertEqual(common.source("file", f'"{f}"'), str(f.resolve()))
            with self.assertRaises(common.Problem):
                common.source("file", str(f.rename(f.with_suffix(".txt"))))

    def test_camera_and_stream(self):
        self.assertEqual(common.source("camera","0"), 0)
        self.assertEqual(common.source("rtsp","rtsp://unit:554/in"), "rtsp://unit:554/in")
        for value in ("-1","256","x",""):
            with self.assertRaisesRegex(common.Problem,"camera"):
                common.source("camera",value)
        for value in ("rtsp://", "http://host", "rtsp://host:99999", "rtsp://host/a b",
                      "rtsp://host:0", "rtsp://[", "rtsp://account:secret@host:bad"):
            with self.assertRaisesRegex(common.Problem,"^stream$"):
                common.source("rtsp",value)

    def test_fleet_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"units.json"
            self.assertEqual(common.fleet(f), [])
            f.write_text("{", "utf8")
            self.assertEqual(common.fleet(f), [])
            data = json.dumps({"1":{"name":"A","rtsp":0},"2":{"name":"B"}})
            f.write_text(data,"utf8")
            self.assertEqual(common.fleet(f)[:2], [("A","0"),("B","")])
            self.assertEqual(f.read_text("utf8"), data)

    def test_fail_closed_and_redact(self):
        obj = sample(1)
        obj["events"][0]["source"] = "rtsp://user:secret@unit"
        self.assertNotIn("secret", json.dumps(common.check_sample(obj)))
        for key in ("shape", "frame", "boxes", "events", "at"):
            with self.assertRaises((ValueError,TypeError)):
                common.check_sample(dict(obj, **{key:None}))
        for invalid in (dict(score=float("nan")), dict(box_xyxy=[.4,.4,.1,.6]), dict(label="bad")):
            with self.assertRaises(ValueError):
                common.check_row(dict(obj["boxes"][0], **invalid))

    def test_overlay_keeps_only_tracked_smoke(self):
        primary = [{"label":"smoke"},{"label":"fog"}]
        extra = [{"label":"steam"},{"label":"smoke"}]
        track = sample()["boxes"]
        self.assertEqual(common.overlay(primary,extra,track),track+[primary[1],extra[0]])

    def test_duration_and_truncated_stream(self):
        cv, cap = Mock(), Mock()
        cap.get.side_effect = [30, 60]
        cap.grab.side_effect = [True]*12+[False]
        cap.retrieve.return_value = (True, object())
        seq = worker.frames(cv,cap,"sadeem")
        self.assertEqual(next(seq)[-1], 2.)
        self.assertEqual(next(seq)[0],10)
        with self.assertRaisesRegex(common.Problem,"broken"):
            next(seq)
        cap.get.side_effect = [float("nan")]
        with self.assertRaisesRegex(common.Problem,"fps"):
            next(worker.frames(cv,cap,"sadeem"))

    def test_lost_input_never_reuses_image(self):
        cap = Mock()
        cap.read.return_value = (False, None)
        feed = worker.Latest(cap)
        with self.assertRaisesRegex(common.Problem,"lost"):
            feed.take()
        cap.release.assert_called_once()

    def test_invalid_source_released(self):
        cv = Mock()
        cv.VideoCapture.return_value.isOpened.return_value = False
        with self.assertRaisesRegex(common.Problem, "open"):
            worker.open_source(cv, "camera", 0)
        cv.VideoCapture.return_value.release.assert_called_once()

    def test_only_device_change_reloads_weights(self):
        manager = worker.Models()
        def fake(module,device):
            return Mock(module=module,device=device)
        with patch.object(worker,"Pipeline",side_effect=fake) as load, \
                patch.object(worker,"send"), \
                patch("zimam_v2.sadeem_s11.select_device",side_effect=["cuda","cuda","cuda","cpu"]), \
                patch.dict(sys.modules, {"numpy":Mock()}):
            first = manager.acquire("sadeem","auto")
            water = manager.acquire("yamm","auto")
            again = manager.acquire("sadeem","cuda")
            self.assertIs(first,again)
            self.assertIsNot(first,water)
            self.assertEqual(first.reset.call_count,2)
            self.assertEqual(first.step.call_count,1)
            self.assertEqual(load.call_count,2)
            self.assertIsNot(manager.acquire("sadeem","cpu"),first)
            self.assertEqual(load.call_count,3)

    def test_temporal_state_resets_without_reloading_networks(self):
        from zimam_v2.core import Policy, ReviewEngine
        pipe = worker.Pipeline.__new__(worker.Pipeline)
        pipe.engine = ReviewEngine("sadeem","desktop",Policy())
        pipe.module = "sadeem"
        pipe.moving = Mock()
        pipe.moving.quality.cut = .6
        pipe.plumes = Mock()
        net, light = pipe.plumes.fusion.net,pipe.moving.light
        pipe.reset()
        old = (pipe.engine,pipe.assisted,pipe.plumes.fusion.gate,pipe.moving.camera,
               pipe.moving.review,pipe.moving.recovery)
        pipe.moving.trace = {"regions":[1]}
        pipe.reset()
        new = (pipe.engine,pipe.assisted,pipe.plumes.fusion.gate,pipe.moving.camera,
               pipe.moving.review,pipe.moving.recovery)
        self.assertTrue(all(a is not b for a,b in zip(old,new)))
        self.assertIsNone(pipe.moving.trace)
        self.assertIs(net,pipe.plumes.fusion.net)
        self.assertIs(light,pipe.moving.light)


class IsolatedDesktop(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("PyQt5"), "Install requirements-display.txt for UI checks")
    def test_qt_workflows(self):
        # The app keeps Qt and torch in separate processes, as must the tests on Windows.
        result = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
             "-p", "qt_display.py", "-v"],
            cwd=Path(__file__).resolve().parents[1], timeout=45,
            env=dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1"),
            capture_output=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn("test_export_and_snapshot", result.stderr)
