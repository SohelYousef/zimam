"""Run separately with python -m unittest qt_fleet on a desktop or offscreen."""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import socket
import tempfile
import time
from pathlib import Path
import unittest
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QEventLoop,QTimer
from pymavlink.dialects.v20 import common
from zimam_v2.display import window, fleet, i18n
from zimam_v2.display.telemetry import Receiver,Telemetry,unit,address,endpoint,load_config,write_config
from zimam_v2.display.chart import project,location

class FleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.file=Path(td.name)/"units.json"
        for mock in (patch.object(fleet,"settings_path",return_value=self.file),
                     patch.object(fleet,"LEGACY",Path(td.name)),patch.object(i18n,"FILE",Path(td.name)/'lang')):
            mock.start()
            self.addCleanup(mock.stop)
        self.w=window.Window('yamm')
        self.w.resize(960,600)
        self.w.show()
        self.addCleanup(self.w.close)
        self.p=self.w.fleet_panel
        self.w.fleet_btn.click()
        self.app.processEvents()

    def test_map_without_network_or_dialog(self):
        self.assertIsNone(self.p.chart.net)
        self.assertIsNone(self.app.activeModalWidget())
        self.assertTrue(self.p.chart.isVisible())
        self.assertTrue(self.w.canvas.isVisible())
        self.assertFalse(self.w.sidebar.isVisible())
        self.assertFalse(self.p.links)
        self.assertEqual(self.p.list.count(),50)
        self.assertGreater(self.p.chart.coast.elementCount(),100)
        self.w.expand()
        self.w.restore()
        self.assertTrue(self.p.isVisible())
        self.w.restore()
        self.assertTrue(self.w.sidebar.isVisible())
        self.assertEqual(self.w.model_version(),'Y11')

    def test_choose_feed_without_starting(self):
        self.p.edit.click()
        self.p.name.setText("Demo")
        self.p.feed.setText("0")
        self.p.commit()
        self.assertEqual(load_config(self.file)[1]["name"],"Demo")
        self.p.apply_feed()
        self.assertEqual(self.w.kind,"camera")
        self.assertEqual(self.w.camera.value(),0)
        self.assertIsNone(self.w.session)
        self.assertEqual(self.w.feed_unit,1)
        self.w.camera.setValue(2)
        self.assertIsNone(self.w.feed_unit)

    def test_reject_invalid_feed_no_overwrite(self):
        self.p.edit_unit();self.p.feed.setText("http://invalid")
        self.p.commit()
        self.assertFalse(self.file.exists())
        self.assertEqual(self.p.deck.currentIndex(),1)
        self.p.cancel()
        self.assertFalse(self.p.feed.text())

    def test_legacy_config_and_search(self):
        self.file.write_text('{"3":{"name":"Waves","rtsp":0,"connection":"udp:127.0.0.1:14550"}}')
        with patch.object(fleet.QFileDialog,'getOpenFileName',return_value=(str(self.file),'JSON')):
            self.p.open_config()
        self.p.query.setText("waves")
        self.assertEqual(self.p.n,3)
        self.assertEqual(self.p.units[3]['rtsp'],'0')
        self.p.query.setText("nothing")
        self.assertFalse(self.p.use.isEnabled())
        self.p.from_map(3)
        self.assertEqual(self.p.n,3)

    def test_source_controls_locked_while_streaming(self):
        self.p.units[1]["rtsp"]="rtsp://user:secret@example.test/demo"
        self.p.refresh()
        self.assertNotIn("secret",self.p.list.item(0).text())
        self.w.session=self.w.runtime
        try:
            self.w.controls()
            self.assertTrue(self.w.fleet_btn.isEnabled())
            self.assertFalse(self.p.use.isEnabled())
            self.w.show_fleet(False)
            self.w.show_fleet(True)
            self.assertIs(self.w.session,self.w.runtime)
        finally:self.w.session=None

    def test_config_error(self):
        for s in ('[]','{}','{"51":{}}','{"1":{"baud":0}}','{"1":{"name":false}}'):
            self.file.write_text(s)
            with self.assertRaises(ValueError):load_config(self.file)
        for link in ("path.py","udpin:localhost:65536","tcp::80","udp:example.com:12",""):
            with self.assertRaises(ValueError):endpoint(link)
        self.assertEqual(endpoint('COM3')[0],'serial')
        self.assertEqual(endpoint('tcp:localhost:14550')[0],'tcp')

    def test_mavlink_receive_only_and_stale(self):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:
            sender.bind(('127.0.0.1',0))
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
                probe.bind(('127.0.0.1',0))
                port=probe.getsockname()[1]
            self.p.units[1]['connection']=f"udpin:127.0.0.1:{port}"
            self.p.toggle()
            link=self.p.links[1]
            def sample(sysid,lat):
                src=common.MAVLink(None,srcSystem=sysid,srcComponent=1)
                msg=src.global_position_int_encode(1,lat,171000000,68000,51000,0,0,0,0)
                battery=src.sys_status_encode(0,0,0,0,12000,0,87,0,0,0,0,0,0)
                return msg.pack(src)+battery.pack(src)
            packet=sample(2,352000000)
            for block in (b"bad data",packet,sample(3,240000000)):
                sender.sendto(block,('127.0.0.1',port))
            loop=QEventLoop();QTimer.singleShot(240,loop.quit);loop.exec_()
            self.assertEqual(link.state.position,(35.2,17.1))
            self.assertEqual(link.state.altitude,51)
            self.assertEqual(link.state.battery,87)
            self.assertEqual(link.state.status(time.monotonic()),'live')
            self.assertEqual(link.state.status(time.monotonic()+8),'stale')
            sender.settimeout(.03)
            with self.assertRaises(socket.timeout):sender.recv(1)
            self.p.refresh()
            self.assertEqual(self.p.chart.center,project(35.2,17.1))
            self.p.toggle()
            self.assertFalse(self.p.links)

    def test_projection(self):
        for pos in [(0.,0.),(37.,16.),(-25.,-63.)]:
            a,b=location(*project(*pos))
            self.assertAlmostEqual(a,pos[0])
            self.assertAlmostEqual(b,pos[1])
        for q in range(25):self.p.chart.zoom(1)
        self.assertEqual(self.p.chart.level,18)
        self.assertIsNone(self.p.chart.net)
