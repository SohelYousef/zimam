import unittest

from zimam_v2.check_split import validate


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"split": s, "source_id": f"scene-{i}", "sha256": str(i) * 64}
            for i, s in enumerate(("train", "valid", "test"))
        ]

    def test_valid_split(self):
        self.assertEqual(validate(self.rows), {"train": 1, "valid": 1, "test": 1})

    def test_leakage_by_source_despite_different_pixels(self):
        self.rows[2]["source_id"] = "SCENE-0"
        with self.assertRaisesRegex(ValueError, "source_id shared"):
            validate(self.rows)

    def test_identical_file_under_different_id(self):
        self.rows[1]["sha256"] = self.rows[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "sha256 shared"):
            validate(self.rows)

    def test_missing_test_data(self):
        with self.assertRaisesRegex(ValueError, "missing test"):
            validate(self.rows[:2])

    def test_missing_digest(self):
        self.rows[1].pop("sha256")
        with self.assertRaisesRegex(ValueError, "row 3"):
            validate(self.rows)
