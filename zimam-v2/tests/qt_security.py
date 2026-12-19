"""Security regressions with temporary files and synthetic credentials only."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from zimam_v2.display import telemetry as fleet
from zimam_v2.display.common import source, Problem

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("verified_setup", ROOT / "setup_models.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "units.json"
        self.row = fleet.unit(1)
        self.url = "rtsp://operator:example-only@example.test:554/live?token=sample-value"
        self.row["rtsp"] = self.url

    def test_export_omits_entire_stream_and_extra_fields(self):
        self.row["extra"] = "ignored"
        fleet.write_config(self.path, {1:self.row}, export=True)
        self.assertEqual(fleet.load_config(self.path)[1]["rtsp"], "")
        self.assertEqual(self.row["rtsp"], self.url)
        for text in ("example.test", "example-only", "sample-value", "ignored", "protected_stream"):
            self.assertNotIn(text, self.path.read_text("utf8"))

    @unittest.skipUnless(sys.platform=="win32", "Windows user protection")
    def test_local_protection_roundtrip(self):
        fleet.write_config(self.path, {1:self.row})
        text = self.path.read_text("utf8")
        self.assertNotIn("sample-value", text)
        self.assertNotIn("example.test", text)
        self.assertEqual(fleet.load_config(self.path)[1]["rtsp"], self.url)
        data = json.loads(text)
        data["1"]["protected_stream"] = "bad"
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            fleet.load_config(self.path)

    def test_no_plaintext_fallback(self):
        self.path.write_bytes(b"untouched")
        with patch.object(fleet, "seal", side_effect=OSError):
            with self.assertRaises(OSError):
                fleet.write_config(self.path, {1:self.row})
        self.assertEqual(self.path.read_bytes(), b"untouched")

    def test_reject_invalid_legacy_addresses(self):
        self.row["rtsp"] = "https://example.test"
        self.path.write_text(json.dumps({"1":self.row}))
        with self.assertRaises(ValueError):
            fleet.load_config(self.path)

    def test_local_sources_and_streams(self):
        with patch.object(Path, "is_file", side_effect=AssertionError):
            with self.assertRaises(Problem):
                source("file", "//example.test/share/sample.mp4")
        for value in ("rtsp://unit/live#fragment", "rtsp://unit:/live", "rtsp://unit/\nvideo",
                      "rtsp://unit/live" + "a"*2048, "rtsp://unit\\video", None):
            with self.assertRaises(Problem):
                source("rtsp", value)
        self.assertEqual(source("rtsp", self.url), self.url)

    def test_release_manifests(self):
        for name, count in (("",9), ("Y11",12), ("Athar",2)):
            self.assertEqual(len(installer.manifest(name)), count)
        with patch.object(Path, "open", return_value=io.BytesIO(b'{}')):
            with self.assertRaises(ValueError):
                installer.manifest("Athar")

    def test_reject_wrong_download_size_or_origin(self):
        for url, blob in (("https://example.test",b"1234"),("https://example.test",b"1"),
                          ("http://example.test", b"123")):
            reply=io.BytesIO(blob)
            reply.geturl=lambda: url
            with patch.object(installer,"DINO_BYTES",3), self.assertRaises(ValueError):
                installer.download(reply,io.BytesIO())

    def test_existing_weight_is_never_replaced(self):
        self.path.write_bytes(b"previous")
        with self.assertRaises(ValueError):
            installer.install(self.path, self.path, "0"*64)
        self.assertEqual(self.path.read_bytes(), b"previous")
