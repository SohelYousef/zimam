"""Receive-only fleet links. No command, heartbeat or arming path."""
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time

from PyQt5.QtCore import QObject, QIODevice, QSaveFile, QStandardPaths, QTimer, pyqtSignal
from PyQt5.QtNetwork import QHostAddress, QAbstractSocket, QUdpSocket, QTcpSocket

from .common import source, Problem
from .stream_protection import seal, unseal

def settings_path():
    root = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    return root / "zimam_fleet_config.json"

def unit(n):
    return {"name":f"D-{n:02}", "rtsp":"", "connection":f"udpin:127.0.0.1:{14549+n}", "baud":57600}

def endpoint(raw):
    raw = raw.strip()
    if re.fullmatch(r"COM[1-9][0-9]{0,2}",raw,re.I):
        return "serial",raw.upper(),0
    kind,sep,rest = raw.partition(":")
    host,sep,port = rest.rpartition(":")
    if (kind not in ("udp","udpin","tcp") or not sep or not host or
            not re.fullmatch(r"[a-zA-Z0-9.\-]{1,253}",host) or
            not re.fullmatch(r"[0-9]{1,5}",port) or not 1<=int(port)<=65535):
        raise ValueError("Invalid link")
    if kind!="tcp" and host!="localhost" and QHostAddress(host).isNull():
        raise ValueError("Expected a local address")
    return kind,host,int(port)

def load_config(path):
    if path.stat().st_size>1000000:
        raise ValueError("Oversize")
    with path.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Oversize")
    table=json.loads(raw.decode("utf-8-sig"))
    if not isinstance(table,dict) or not table or not set(table)<=set(map(str,range(1,51))):
        raise ValueError("Invalid unit numbers")
    result={i:unit(i) for i in range(1,51)}
    for number,row in table.items():
        n=int(number)
        if not isinstance(row,dict):
            raise ValueError("Invalid unit")
        if "protected_stream" in row:
            if row.get("rtsp"):
                raise ValueError("Ambiguous stream")
            row["rtsp"] = unseal(row["protected_stream"])
        for key in ("name","rtsp","connection"):
            value=row.get(key,result[n][key])
            if value is None:value=""
            if key=="rtsp" and type(value) is int:value=str(value)
            if not isinstance(value,str) or len(value)>2048 or any(not c.isprintable() for c in value):
                raise ValueError("Invalid field")
            result[n][key]=value.strip()
        result[n]["name"]=result[n]["name"][:40] or unit(n)["name"]
        if result[n]["rtsp"]:
            try:
                address(result[n]["rtsp"])
            except Problem:
                raise ValueError("Invalid stream") from None
        if result[n]["connection"]:
            endpoint(result[n]["connection"])
        baud=row.get("baud",57600)
        if not re.fullmatch(r"[0-9]{3,7}",str(baud)) or not 300<=int(baud)<=4000000:
            raise ValueError("Invalid baud")
        result[n]["baud"]=int(baud)
    return result

def write_config(path,table, *, export=False):
    # Project onto known fields. Never include a URL, query token or protected
    # blob in an exported document. Keep the active in-memory feed untouched.
    saved = {}
    for number, row in table.items():
        record = {k: row[k] for k in ("name", "baud", "connection")}
        if record["connection"]:
            endpoint(record["connection"])
        feed = row.get("rtsp", "")
        record["rtsp"] = ""
        if feed:
            kind, value = address(feed)
            if kind == "camera":
                record["rtsp"] = str(value)
            elif not export:
                record["protected_stream"] = seal(value)
        saved[number] = record
    path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(saved,ensure_ascii=False,indent=2).encode("utf-8")
    if len(data) > 1_000_000:
        raise ValueError("Oversize")
    out=QSaveFile(str(path))
    if not out.open(QIODevice.WriteOnly) or out.write(data)!=len(data) or not out.commit():
        out.cancelWriting()
        raise OSError("Save failed")

def address(feed):
    kind="camera" if feed.isdecimal() else "rtsp"
    return kind,source(kind,feed)

@dataclass
class Telemetry:
    position: tuple | None=None
    battery: int | None=None
    altitude: float | None=None
    system: int | None=None
    seen: float=-1.
    fixed: float=-1.
    powered: float=-1.
    trail: deque=field(default_factory=lambda:deque(maxlen=150))

    def status(self,now):
        if self.seen<0:return "waiting"
        if now-self.seen>6:return "stale"
        if self.position is None or now-self.fixed>6:return "gps"
        return "live"

    def update(self,msg,now):
        kind=msg.get_type()
        if kind not in ("HEARTBEAT","GLOBAL_POSITION_INT","SYS_STATUS"):return
        if kind=="HEARTBEAT" and msg.type==6:return
        sysid=msg.get_srcSystem()
        if not sysid or self.system not in (None,sysid):return
        self.system=sysid
        self.seen=now
        if kind=="GLOBAL_POSITION_INT":
            lat,lon=msg.lat/1e7,msg.lon/1e7
            if (lat==0 and lon==0) or not (-90<=lat<=90 and -180<=lon<=180):return
            self.position=lat,lon
            if not self.trail or now-self.fixed>6:self.trail.clear()
            if not self.trail or self.trail[-1]!=self.position:self.trail.append(self.position)
            self.fixed=now
            self.altitude=msg.relative_alt/1000
        if kind=="SYS_STATUS":
            self.battery=msg.battery_remaining if 0<=msg.battery_remaining<=100 else None
            self.powered=now

class Receiver(QObject):
    """Bounded Qt reads, isolated parsers and an independent timer per configured link."""
    failed=pyqtSignal()
    def __init__(self,parent):
        super().__init__(parent)
        self.state=Telemetry()
        self.io=None
        self.poll=QTimer(self)
        self.poll.timeout.connect(self.read)
        self.created=time.monotonic()
        self.peer=None

    def start(self,conf):
        from pymavlink.dialects.v20 import common
        self.parser=common.MAVLink(None)
        self.parser.robust_parsing=True
        kind,host,port=endpoint(conf["connection"])
        if kind=="serial":
            from PyQt5.QtSerialPort import QSerialPort
            self.io=QSerialPort(self)
            self.io.setPortName(host)
            self.io.setBaudRate(conf["baud"])
            self.io.setReadBufferSize(65536)
            if not self.io.open(QIODevice.ReadOnly):raise OSError("Port unavailable")
        elif kind=="tcp":
            self.io=QTcpSocket(self)
            self.io.setReadBufferSize(65536)
            self.io.connectToHost(host,port,QIODevice.ReadOnly)
        else:
            self.io=QUdpSocket(self)
            bind=QHostAddress("127.0.0.1" if host=="localhost" else host)
            if not self.io.bind(bind,port,QAbstractSocket.DontShareAddress):
                raise OSError("Port unavailable")
        self.poll.start(75)

    def decode(self,block):
        try:
            for msg in self.parser.parse_buffer(bytes(block)) or ():
                self.state.update(msg,time.monotonic())
        except (ValueError,TypeError,IndexError,OverflowError,UnicodeError):
            return

    def read(self):
        try:
            if isinstance(self.io,QUdpSocket):
                for _ in range(16):
                    if not self.io.hasPendingDatagrams():break
                    data,ip,port=self.io.readDatagram(4096)
                    sender=ip.toString(),port
                    if self.peer is not None and self.peer!=sender:continue
                    self.decode(data)
                    if self.state.system:self.peer=sender
            else:
                if isinstance(self.io,QTcpSocket):
                    if self.io.state()==QAbstractSocket.UnconnectedState:
                        raise OSError()
                    if self.io.state()!=QAbstractSocket.ConnectedState:
                        if time.monotonic()-self.created>10:raise OSError()
                        return
                elif not self.io.isOpen():raise OSError()
                if self.io.bytesAvailable():self.decode(self.io.read(16384))
        except Exception:
            self.close()
            self.failed.emit()

    def close(self):
        self.poll.stop()
        if self.io is not None:self.io.close()
