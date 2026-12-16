from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from zimam_v2.__main__ import main
from zimam_v2.core import Detection, ReviewEngine
from zimam_v2.video import load_model, replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.video = Path(temp.name) / "example.mp4"
        self.video.touch()
        self.weights = self.video.with_suffix(".pt")
        self.weights.write_bytes(b"wrong model")
        self.engine = ReviewEngine("sadeem", "offline")
        self.events = []
        self.cap = Mock()
        self.cv = Mock()
        self.cv.VideoCapture.return_value = self.cap

    def play(self, reported, every=1, frame_count=3, fps=30):
        self.cap.get.side_effect = [fps, reported]
        self.cap.read.side_effect = [(True, object())] * frame_count + [(False, None)]
        detection = Detection("Fire-Smoke", 0.75, (0, 0, 0.2, 0.2))
        with patch.dict(sys.modules, cv2=self.cv), patch("zimam_v2.video.load_model"), \
                patch("zimam_v2.video.predict", return_value=[detection]):
            replay(self.engine, self.video, self.weights, every, self.events.append)

    def test_driver_samples_and_releases(self):
        self.play(5, every=2, frame_count=5)
        self.cap.release.assert_called_once()
        self.assertEqual([e["event"] for e in self.events],
                         ["replay_started", "review_requested", "source_ended", "replay_finished"])
        self.assertEqual(self.events[-1]["sampled"], 3)
        self.assertEqual(self.events[-1]["review_requests"], 1)
        self.assertEqual(self.events[1]["time_s"], round(4 / 30, 4))
        self.assertNotIn(str(self.video), json.dumps(self.events))

    def test_short_read_marks_failure(self):
        with self.assertRaises(ValueError):
            self.play(5)
        self.cap.release.assert_called_once()
        self.assertEqual([e["event"] for e in self.events[-2:]], ["source_error", "replay_failed"])

    def test_invalid_frame_rate(self):
        with self.assertRaises(ValueError):
            self.play(3, fps=0)
        self.cap.release.assert_called_once()
        self.assertEqual(self.events[-1]["event"], "replay_failed")

    def test_sparse_sampling_is_rejected(self):
        with self.assertRaises(ValueError):
            self.play(3, every=60)
        self.cap.release.assert_called_once()

    def test_unknown_weight_rejected_before_import(self):
        with self.assertRaisesRegex(ValueError, "audited"):
            load_model("sadeem", self.weights)

    def test_demo_outputs_json(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["demo"]), 0)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([e["event"] for e in rows], ["review_requested", "source_ended"])
        self.assertEqual(rows[0]["case_id"], rows[1]["case_id"])

    def test_existing_evidence_is_not_overwritten(self):
        out = self.video.with_suffix(".jsonl")
        out.write_bytes(b"previous")
        with redirect_stderr(StringIO()):
            result = main(["video", "--video", str(self.video), "--weights", str(self.weights),
                           "--module", "sadeem", "--source-id", "test", "--output", str(out)])
        self.assertEqual(result, 1)
        self.assertEqual(out.read_bytes(), b"previous")


if __name__ == "__main__":
    unittest.main()
