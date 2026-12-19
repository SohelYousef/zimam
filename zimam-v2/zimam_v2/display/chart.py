"""Interactive Web Mercator view. Local Natural Earth outlines; optional OSM tiles."""
import json
import math
from pathlib import Path
import time
from PyQt5.QtCore import Qt, QPointF, QRectF, QTimer, QUrl, QStandardPaths, pyqtSignal
from PyQt5.QtGui import QPainterPath, QPainter, QColor, QPen, QPolygonF, QFont, QPixmap
from PyQt5.QtNetwork import QNetworkAccessManager, QNetworkRequest, QNetworkDiskCache
from PyQt5.QtWidgets import QWidget, QSizePolicy
from .skin import AQUA, LIME, GOLD, MUTED, DANGER
from .i18n import tr

def project(lat,lon):
    lat=math.radians(max(-85.051128,min(85.051128,lat)))
    return (lon+180)/360,(1-math.asinh(math.tan(lat))/math.pi)/2

def location(x,y):
    return math.degrees(math.atan(math.sinh(math.pi*(1-2*y)))),(x%1)*360-180

class Chart(QWidget):
    picked=pyqtSignal(int)
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setMinimumSize(210,138)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        self.center=project(26,21)
        self.level=1
        self.online=False
        self.follow=True
        self.drag=None
        self.markers=[]
        self.selected=1
        self.units={}
        self.alert=None
        self.points={}
        self.coast=QPainterPath()
        self.setCursor(Qt.OpenHandCursor)
        try:
            for ring in json.loads(Path(__file__).with_name("land.json").read_bytes()):
                self.coast.addPolygon(QPolygonF([QPointF(*project(lat,lon)) for lon,lat in ring]))
        except (OSError,ValueError):
            pass
        self.tiles={}
        self.waiting={}
        self.retry={}
        self.net=None
        self.timer=QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.request_visible)

    def toggle(self,online):
        self.online=online
        if not online and self.level>10:self.level=8
        if not online:
            for reply in list(self.waiting.values()):reply.abort()
        self.refresh()

    def refresh(self):
        self.update()
        if self.online and self.isVisible():self.timer.start(280)

    def showEvent(self,e):
        self.refresh()

    def resizeEvent(self,e):
        self.refresh()

    def focus(self):
        self.follow=True
        pos=self.points.get(self.selected)
        if pos and pos.position:
            self.center=project(*pos.position)
            self.level=max(self.level,12 if self.online else 6)
        else:
            self.center=project(26,21)
            self.level=1
        self.refresh()

    def sync(self,units,points,n,alert):
        self.units,self.points,self.selected,self.alert=units,points,n,alert
        state=points.get(n)
        if state and state.position and self.follow and state.status(time.monotonic())=="live":
            p=project(*state.position)
            if p!=self.center:
                self.center=p
                if self.level<=2:self.level=12 if self.online else 6
                self.refresh()
        self.update()

    def view(self):
        size=256*(2**self.level)
        return size,self.width()/2-size*self.center[0],self.height()/2-size*self.center[1]

    def visible(self):
        size,l,t=self.view()
        total=2**self.level
        for ix in range(math.floor(-l/256),math.ceil((self.width()-l)/256)):
            for iy in range(max(0,math.floor(-t/256)),min(total,math.ceil((self.height()-t)/256))):
                yield (self.level,ix%total,iy),round(l+ix*256),round(t+iy*256)

    def request_visible(self):
        if not self.online or not self.isVisible():return
        if not self.net:
            self.net=QNetworkAccessManager(self)
            disk=QNetworkDiskCache(self.net)
            disk.setCacheDirectory(QStandardPaths.writableLocation(QStandardPaths.CacheLocation)+"/map")
            disk.setMaximumCacheSize(32*1024*1024)
            self.net.setCache(disk)
        for key,x,y in self.visible():
            if len(self.waiting)>=4:return
            if key in self.tiles or key in self.waiting or self.retry.get(key,0)>time.monotonic():continue
            z,a,b=key
            req=QNetworkRequest(QUrl(f"https://tile.openstreetmap.org/{z}/{a}/{b}.png"))
            req.setRawHeader(b"User-Agent",b"ZIMAM-Desktop/2.2.0 (+https://github.com/SohelYousef/zimam)")
            req.setTransferTimeout(9000)
            reply=self.net.get(req)
            self.waiting[key]=reply
            reply.finished.connect(lambda k=key,r=reply:self.received(k,r))

    def received(self,key,reply):
        self.waiting.pop(key,None)
        pix=QPixmap()
        if (not reply.error() and reply.bytesAvailable()<1000000 and
                pix.loadFromData(reply.readAll(),"PNG") and pix.width()==pix.height()==256):
            if len(self.tiles)>=64:self.tiles.pop(next(iter(self.tiles)))
            self.tiles[key]=pix
        elif self.online:self.retry[key]=time.monotonic()+120
        reply.deleteLater()
        self.update()
        if self.online:self.timer.start(100)

    def zoom(self,amount,at=None):
        if at is None:at=QPointF(self.width()/2,self.height()/2)
        old,l,t=self.view()
        self.level=max(1,min(18,self.level+amount))
        scale=256*2**self.level
        self.center=(((at.x()-l)/old-(at.x()-self.width()/2)/scale)%1,
                     min(1,max(0,(at.y()-t)/old-(at.y()-self.height()/2)/scale)))
        self.refresh()

    def wheelEvent(self,e):
        self.follow=False
        self.zoom(1 if e.angleDelta().y()>0 else -1,e.pos())
        e.accept()

    def mousePressEvent(self,e):
        if e.button()==Qt.LeftButton:
            self.drag=(e.pos(),self.center)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self,e):
        if not self.drag:return
        diff=e.pos()-self.drag[0]
        if diff.manhattanLength()<3:return
        self.follow=False
        x,y=self.drag[1];s=self.view()[0]
        self.center=((x-diff.x()/s)%1,max(0,min(1,y-diff.y()/s)))
        self.refresh()

    def mouseReleaseEvent(self,e):
        if self.drag and (e.pos()-self.drag[0]).manhattanLength()<5:
            for pt,n in reversed(self.markers):
                if (pt-QPointF(e.pos())).manhattanLength()<20:
                    self.picked.emit(n)
                    break
        self.drag=None
        self.setCursor(Qt.OpenHandCursor)

    def paintEvent(self,e):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r=self.rect()
        w,h=r.width(),r.height()
        s,l,t=self.view()
        p.fillRect(r,QColor("#0c2025"))
        if self.level<=10:
            for wrap in (-1,0,1):
                if l+wrap*s>w or l+(wrap+1)*s<0:continue
                p.save();p.translate(l+wrap*s,t);p.scale(s,s)
                p.setPen(QPen(QColor("#678767"),.9/s));p.setBrush(QColor("#2a4236"))
                p.drawPath(self.coast)
                p.restore()
        p.setPen(QPen(QColor(144,191,172,42),1))
        for x in range(round(l)%64,w,64):p.drawLine(x,0,x,h)
        for y in range(round(t)%64,h,64):p.drawLine(0,y,w,y)
        missing=False
        if self.online:
            for key,x,y in self.visible():
                if key in self.tiles:p.drawPixmap(x,y,self.tiles[key])
                else:missing=True
        p.setFont(QFont("Segoe UI",9))
        p.setPen(QPen(QColor(169,232,218,170),1))
        p.drawLine(w//2-8,h//2,w//2+8,h//2)
        p.drawLine(w//2,h//2-8,w//2,h//2+8)
        self.markers=[]
        def screen(pos):
            x,y=project(*pos)
            x+=round(self.center[0]-x)
            return QPointF(l+x*s,t+y*s)
        for n,state in sorted(self.points.items(),key=lambda entry:entry[0]==self.selected):
            if not state.position:continue
            pt=screen(state.position)
            stale=state.status(time.monotonic())!="live"
            col=QColor(MUTED if stale else DANGER if self.alert==n else AQUA if n==self.selected else LIME)
            if n==self.selected and len(state.trail)>1:
                p.setPen(QPen(col,2))
                trail=[screen(q) for q in state.trail]
                for a,b in zip(trail,trail[1:]):
                    if abs(a.x()-b.x())<s/2:p.drawLine(a,b)
            if not r.contains(pt.toPoint()):continue
            self.markers.append((pt,n))
            p.setPen(QPen(QColor("#10251f"),2));p.setBrush(col)
            p.drawEllipse(pt,8 if n==self.selected else 6,8 if n==self.selected else 6)
            if n==self.selected:
                p.setPen(QPen(col,1));p.setBrush(Qt.NoBrush);p.drawEllipse(pt,14,14)
            tag=f"{n:02}" + (" · "+self.units[n]["name"][:13] if n==self.selected else "")
            tw=p.fontMetrics().horizontalAdvance(tag)+12
            bg=QRectF(min(w-tw,max(2,pt.x()+12)),min(h-44,max(24,pt.y()-25)),tw,20)
            p.fillRect(bg,QColor("#11211e"));p.setPen(col);p.drawText(bg,Qt.AlignCenter,tag)
        def badge(x,y,text,color):
            box=QRectF(x,y,p.fontMetrics().horizontalAdvance(text)+12,21)
            p.fillRect(box,QColor(11,25,24,235));p.setPen(QColor(color))
            p.drawText(box,Qt.AlignCenter,text)
        lat,lon=location(*self.center)
        badge(6,6,f"{lat:.4f}   {lon:.4f}     Z{self.level}",AQUA)
        title=tr("خريطة محلية") if self.level<=10 else tr("شبكة إحداثيات")
        if self.online:title="© OpenStreetMap contributors"
        badge(5,h-25,title,"#ecf1ee")
        if missing:badge(w-82,6,"OSM …",GOLD)
        elif not self.online and self.level<=10:badge(w-102,h-25,"Natural Earth",MUTED)
        p.end()
