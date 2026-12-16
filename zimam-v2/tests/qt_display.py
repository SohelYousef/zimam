"""Run in a separate process to avoid mixing the Windows Qt and torch DLLs."""
import os
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json

from PyQt5.QtWidgets import QApplication, QPushButton, QFileDialog
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QPixmap, QFontDatabase

from test_display import sample, event
from zimam_v2.display import window, session
from zimam_v2.display.playback import Playback


class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        cls.app = QApplication.instance() or QApplication([])
        if os.name == "nt" and not QFontDatabase().families():
            for font in ("segoeui", "segoeuib", "consola", "consolab"):
                QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{font}.ttf")
        cls.app.setStyle("Fusion")
        cls.app.setStyleSheet(window.STYLE)

    def setUp(self):
        pix = QPixmap(480,270)
        pix.fill()
        with patch.object(window,"example",return_value=[(sample(i),pix) for i in range(2)]):
            self.w = window.Window()
        self.w.resize(1024,630)
        self.w.show()
        self.app.processEvents()
        self.addCleanup(self.w.close)


    def test_select_during_warmup_and_speed(self):
        w=self.w
        with patch.object(w.runtime,"warmup",side_effect=lambda:setattr(w.runtime,"warming",True)):
            w.prepare()
            self.assertTrue(w.boot.isVisible())
            self.assertTrue(w.open_file.isEnabled())
            self.assertFalse(w.start.isEnabled())
            w.modes["yamm"].click()
            self.assertEqual(w.model_version(),"Y11")
            w.runtime.warming=False
            w.on_prepared({"yamm":"cpu","sadeem":"cpu"},{})
        self.assertTrue(w.start.isEnabled())
        self.assertFalse(w.boot.isVisible())
        p=Playback(w)
        p.set_speed(4)
        self.assertEqual(p.speed,4)
        with self.assertRaises(ValueError):
            p.set_speed(-1)
        w.source_btns["camera"].click()
        self.assertFalse(w.speed.isEnabled())
        p.close()

    def test_archive_has_no_operational_alert(self):
        w = self.w
        self.assertTrue(w.archived)
        self.assertEqual((w.count,w.pending), (1,0))
        self.assertFalse(w.ack.isEnabled())
        w.slider.setValue(0)
        self.assertEqual((w.count,w.pending),(0,0))
        w.play.click()
        self.assertTrue(w.preview_timer.isActive())
        w.advance_preview()
        self.assertFalse(w.preview_timer.isActive())
        w.draw_btn.click()
        self.assertFalse(w.canvas.show_boxes)
        w.expand()
        self.assertFalse(w.sidebar.isVisible())
        w.restore()
        self.assertTrue(w.sidebar.isVisible())

    def test_recover_after_bad_address(self):
        w = self.w
        w.source_btns["rtsp"].click()
        w.stream.setText("rtsp://user:secret@host:bad")
        w.start.click()
        self.assertIsNone(w.session)
        self.assertTrue(w.canvas.error)
        self.assertNotIn("secret",w.notice.text()+json.dumps(w.records))
        self.assertTrue(w.start.isEnabled())
        w.source_btns["camera"].click()
        w.modes["yamm"].click()
        self.assertFalse(w.canvas.error)
        self.assertEqual(w.module,"yamm")
        self.assertIsNone(w.session)

    def test_export_and_snapshot(self):
        w = self.w
        with tempfile.TemporaryDirectory() as tmp:
            shot = Path(tmp)/"example.png"
            log = Path(tmp)/"events.json"
            with patch.object(QFileDialog,"getSaveFileName",return_value=(str(shot),"")):
                w.snapshot()
            self.assertFalse(QPixmap(str(shot)).isNull())
            def export():
                dialog = self.app.activeModalWidget()
                for btn in dialog.findChildren(QPushButton):
                    if "تصدير" in btn.text():
                        btn.click()
                        return
                dialog.reject()
            with patch.object(QFileDialog,"getSaveFileName",return_value=(str(log),"")):
                QTimer.singleShot(0,export)
                w.history()
            doc = json.loads(log.read_bytes())
            self.assertTrue(doc["archived"])
            self.assertEqual(doc["events"],[event()])
        w.show_fleet()
        self.assertFalse(w.fleet_panel.isHidden())
        self.assertIsNone(self.app.activeModalWidget())
        w.show_fleet(False)
        self.assertTrue(w.fleet_panel.isHidden())

    def test_damaged_archive(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(session,"CACHE",Path(tmp)):
            folder = Path(tmp)/"sadeem"
            folder.mkdir()
            for data in (b"{}",b"{",b'{"module":"sadeem","samples":[{}]}'):
                (folder/"preview.json").write_bytes(data)
                self.assertEqual(session.example("sadeem"),[])

    def test_missing_source_stops_preview(self):
        w = self.w
        w.play.click()
        with patch.object(window, "source", side_effect=window.Problem("source")):
            w.start.click()
        self.assertFalse(w.preview_timer.isActive())
        self.assertFalse(w.archived)
        self.assertTrue(w.canvas.error)
        self.assertFalse(w.play.isEnabled())

    def test_pending_review_after_lost_source(self):
        w = self.w
        w.pick_source("camera")
        w.present(dict(sample(1), total=0, duration=None, elapsed=.1), QPixmap(480,270))
        w.events([event()])
        w.fail("lost")
        self.assertTrue(w.canvas.image.isNull())
        self.assertFalse(w.snap.isEnabled())
        self.assertTrue(w.ack.isEnabled())
        w.ack.click()
        self.assertEqual(w.pending,0)
        self.assertEqual(w.records[-1]["event"],"acknowledged")
        self.assertEqual(w.records[-1]["time_s"],1.)

    def test_watchdog_and_repeat_stop(self):
        signals = []
        obj = session.Session(self.w)
        obj.done.connect(lambda code,events:signals.append(code))
        obj.watch.timeout.emit()
        obj.stop()
        self.assertEqual(signals,["timeout"])

    def test_language_switch_and_preferences(self):
        from zimam_v2.display import i18n
        w = self.w
        with tempfile.TemporaryDirectory() as temp, patch.object(i18n,"FILE",Path(temp)/"language"):
            try:
                for i,lang in enumerate(i18n.LANGUAGES):
                    w.languages.setCurrentIndex(i)
                    self.app.processEvents()
                    self.assertEqual(w.start.text().strip(),i18n.TABLE["بدء التحليل"][i])
                    self.assertEqual(w.version.currentText(),"S13")
                    self.assertEqual(w.count,1)
                    self.assertTrue(w.archived)
                    if i:
                        self.assertEqual(i18n.FILE.read_text("utf8"),lang)
                        self.assertNotIn("دخان",w.last_event.text())
            finally:
                w.languages.setCurrentIndex(0)

    def test_alarms_are_not_repeated_for_archive_or_incident_updates(self):
        w = self.w
        with patch.object(w.alarm,"play") as sound:
            w.events([event()])
            sound.assert_not_called()
            w.pick_source("camera")
            w.events([event(),dict(event(),event="incident_update")])
            sound.assert_called_once_with(.87)
            self.assertEqual((w.count,w.pending),(1,1))
            w.sound.setChecked(False)
            w.events([event()])
            sound.assert_called_once_with(.87)

    def test_startup_error_still_allows_other_module(self):
        w = self.w
        with patch.object(w.runtime, "warmup"):
            w.prepare()
            self.assertTrue(w.boot.isVisible())
            w.on_prepared({"yamm": "cpu"}, {"sadeem":"weights"})
        self.assertIn("سديم", w.notice.text())
        self.assertFalse(w.boot.isVisible())
        self.assertTrue(w.modes["yamm"].isEnabled())

    def test_playback_never_shows_a_future_event(self):
        player = Playback(self.w)
        seen, alerts, ends = [], [], []
        player.sample.connect(lambda data,p: (seen.append(data["frame"]),alerts.extend(data["events"])))
        player.picture.connect(lambda i,t,p: seen.append(i))
        player.finished.connect(lambda:ends.append(True))
        image = QImage(32,32,QImage.Format_RGB32)
        image.fill(0)
        for i in range(5):
            player.images.put_nowait((i,image))
        player.images.put_nowait("end")
        for i in (0,3):
            player.add(dict(sample(i), rate=30., stride=3, at=i/30., total=5))
        player.end()
        player.tick()
        player.pause(True)
        player.tick()
        self.assertEqual(seen,[0])
        player.pause(False)
        player.tick()
        player.tick()
        self.assertEqual(seen,[0,1,2])
        self.assertFalse(alerts)
        for _ in range(3):
            player.tick()
        player.close()
        self.assertEqual(seen,list(range(5)))
        self.assertEqual(alerts,[event()])
        self.assertEqual(ends,[True])

    def test_missing_analysis_holds_playback_and_rejects_bad_clock(self):
        player = Playback(self.w)
        player.add(dict(sample(0),rate=3.,stride=1,total=3))
        image = QImage(32,32,QImage.Format_RGB32)
        image.fill(0)
        for i in range(2):
            player.images.put_nowait((i,image))
        player.tick()
        player.tick()
        self.assertEqual(player.next_index,1)
        with self.assertRaises(ValueError):
            player.add(dict(sample(2),rate=3.,stride=1,at=2/3,total=3))
        with self.assertRaises(ValueError):
            player.add(dict(sample(1),rate=4.,stride=1,at=.25,total=3))
        player.close()

    def test_backpressure_and_ack_after_stop(self):
        runtime = self.w.runtime
        runtime.player = Playback(runtime)
        with patch.object(runtime,"write") as send:
            for i in range(3):
                runtime.receive(dict(sample(i), type="frame", rate=1., stride=1,
                                     total=4,duration=4.,elapsed=.1))
            self.assertEqual(send.call_count,2)
            runtime.player.samples.popleft()
            runtime.advance()
            self.assertEqual(send.call_count,3)
            runtime.stopping = "stopped"
            runtime.receive(dict(type="stopped"))
            self.assertTrue(runtime.sent)
            self.assertIsNone(runtime.player)
