from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from zimam_v2.sadeem_data import as_boxes, partition, source_id, subset
from zimam_v2.sadeem_eval import match
from zimam_v2.video import S01_SHA, WEIGHTS, checkpoint_hash, load_model


class DataTests(unittest.TestCase):
    def test_polygon_to_box(self):
        row = as_boxes("0 0.2 0.1 0.7 0.1 0.5 0.9")
        self.assertEqual(list(map(float, row.split())), [0, 0.45, 0.5, 0.5, 0.8])

    def test_box_and_background(self):
        self.assertEqual(as_boxes(" \n"), "")
        self.assertEqual(list(map(float, as_boxes("0 .5 .3 .2 .2").split())), [0, .5, .3, .2, .2])

    def test_bad_geometry_rejected(self):
        for line in ("1 .5 .5 .1 .1", "0 .1 .1 .9 .2", "0 .1 .1 0 .1",
                     "0 1 1 1 1 1 1", "0 .1 .2 .3 .4 .5", "0 nan .1 .1 .1"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                as_boxes(line)

    def test_frame_and_family_grouping(self):
        self.assertEqual(source_id("evoDJI_0001_frame204_jpg"), source_id("evoDJI_0001_frame0_jpg"))
        self.assertEqual(source_id("evoDJI_0001_frame0_jpg"), source_id("evoDJI_0007_frame226_jpg"))
        self.assertEqual(source_id("25711_jpg"), source_id("25711_803011_webp"))
        self.assertNotEqual(source_id("mountain"), source_id("forest"))

    def test_downsampling(self):
        chosen = subset(range(119), 16)
        self.assertEqual(len(chosen), 16)
        self.assertTrue({0, 118}.issubset(chosen))
        self.assertEqual(subset([3, 1], 16), {1, 3})

    def test_deterministic_group_split(self):
        groups = {str(i): [(str(i), i % 2)] for i in range(64)}
        groups["same_video"] = [("one", 1), ("two", 1)]
        parts = partition(groups)
        self.assertEqual(parts, partition(dict(reversed(list(groups.items())))))
        self.assertEqual(parts["same_video"], "train")
        for split in ("valid", "test"):
            chosen = [groups[k][0][1] for k, s in parts.items() if s == split]
            self.assertEqual((len(chosen), sum(chosen)), (12, 8))

    def test_too_few_sources(self):
        with self.assertRaises(ValueError):
            partition({"one": [("one", 1)]})


class PilotTests(unittest.TestCase):
    def test_explicit_opt_in(self):
        self.assertNotEqual(WEIGHTS["sadeem"], S01_SHA)
        self.assertEqual(checkpoint_hash("sadeem", False), WEIGHTS["sadeem"])
        self.assertEqual(checkpoint_hash("sadeem", True), S01_SHA)
        with self.assertRaises(ValueError):
            checkpoint_hash("yamm", True)

    def test_no_arbitrary_checkpoint(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "best.pt"
            p.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "audited"):
                load_model("sadeem", p, pilot=True)

    def test_one_to_one_matching(self):
        box = [0, 0, 0.5, 0.5]
        pred = {"box": box, "score": 0.9}
        counts = match([box, [0.6, 0.6, 0.9, 0.9]], [pred, pred])
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"]), (1, 1, 1))

    def test_wrong_location_is_not_a_hit(self):
        counts = match([[0, 0, 0.1, 0.2]], [{"box": [0.8, 0.8, 1, 1], "score": 0.9}])
        self.assertEqual(counts["flagged_positive"], 1)
        self.assertEqual(counts["localized_images"], 0)
        self.assertEqual(counts["fn"], 1)

    def test_negative_image(self):
        counts = match([], [{"box": [0, 0, 1, 1], "score": 0.8}])
        self.assertEqual(counts["flagged_negative"], 1)
        self.assertEqual(counts["fp"], 1)
