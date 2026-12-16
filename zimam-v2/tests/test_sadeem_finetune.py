from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from zimam_v2.sadeem_compare import summarize
from zimam_v2.sadeem_data import sha
from zimam_v2.sadeem_finetune import check_sources, yolo_text
from zimam_v2.video import S02_SHA, WEIGHTS, checkpoint_hash, complete_video


class FineTuneTests(unittest.TestCase):
    def test_container_estimate_requires_full_decode(self):
        with TemporaryDirectory() as folder, patch("zimam_v2.video.shutil.which", return_value="ffprobe"), \
                patch("zimam_v2.video.subprocess.run") as run:
            file = Path(folder)/"data.mp4"
            file.write_bytes(b"test")
            run.return_value = Mock(stdout=b'{"streams":[{"nb_read_frames":"7243"}]}', stderr=b"")
            self.assertTrue(complete_video(file, 7243, 7246))
            self.assertFalse(complete_video(file, 7242, 7246))
            run.return_value.stderr = b"decode failed"
            self.assertFalse(complete_video(file, 7243, 7246))
            run.return_value.stderr = b""
            run.return_value.stdout = b'{"streams":[{"nb_read_frames":"7243","nb_frames":"7246"}]}'
            self.assertFalse(complete_video(file, 7243, 7246))

    def test_s02_is_separate(self):
        self.assertEqual(checkpoint_hash("sadeem", False, True), S02_SHA)
        self.assertEqual(checkpoint_hash("sadeem", False), WEIGHTS["sadeem"])
        self.assertNotEqual(S02_SHA, WEIGHTS["sadeem"])
        with self.assertRaises(ValueError):
            checkpoint_hash("sadeem", True, True)
        with self.assertRaises(ValueError):
            checkpoint_hash("yamm", False, True)

    def test_boxes(self):
        self.assertEqual(yolo_text([]), "")
        self.assertEqual(list(map(float, yolo_text([[10, 10, 50, 60]]).split())),
                         [0, 0.3, 0.35, 0.4, 0.5])

    def test_bad_box(self):
        for rect in ([10, 0, 10, 90], [10, 0, 110, 90], [0, 0, 10, float("nan")]):
            with self.assertRaises(ValueError):
                yolo_text([rect])

    def test_same_video_cannot_cross_splits(self):
        entry = dict(sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_sources({"a":entry, "b":entry}, {"a": {}, "b": {}})

    def test_changed_copy(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder)/"a", Path(folder)/"b"
            a.write_bytes(b"test")
            b.write_bytes(b"test")
            index = {"v": dict(path=a, sha256=sha(a), copies=[b])}
            labels = {"v":dict(split="test", frames={"0":[]})}
            check_sources(index, labels)
            b.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "changed"):
                check_sources(index, labels)

    def test_undefined_precision(self):
        summary = summarize([{"reference": [[0,0,1,1]], "predictions": []}])
        self.assertIsNone(summary["precision"])
        self.assertEqual(summary["recall"], 0)

    def test_image_presence_and_localization(self):
        d = dict(box=[0,0,.5,.5], score=.8)
        summary = summarize([dict(reference=[d["box"]], predictions=[d]),
                             dict(reference=[], predictions=[d]),
                             dict(reference=[[.6,.6,1,1]], predictions=[d])])
        self.assertEqual(summary["flagged_positive"], 2)
        self.assertEqual(summary["localized_images"], 1)
        self.assertEqual(summary["flagged_negative"], 1)
        self.assertAlmostEqual(summary["f1"], .4)
