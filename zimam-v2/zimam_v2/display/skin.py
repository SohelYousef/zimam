"""Drawing primitives and dark field palette for the monitoring console."""
from .i18n import tr
from . import i18n
from PyQt5.QtCore import Qt, QSize, QRectF, QPointF
from PyQt5.QtGui import (QColor, QPainter, QIcon, QPixmap, QFont, QPen, QLinearGradient,
                         QFontMetrics)
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QFrame, QPushButton,
                             QLabel, QStyledItemDelegate, QSizePolicy)

from .common import NAMES

LIME = "#c1ee79"
SAGE = "#a9bf92"
MUTED = "#9caca0"
BRIGHT = "#e9f1e4"
GOLD = "#ffca6c"
DARK = "#0b110f"
LINE = "#304032"
DANGER = "#ff947c"
AQUA = "#68e5c1"

# Single-stroke line icons scaled by Qt for the current display.
PATHS = {
    "monitor": "M3 4H21V17H3ZM7 21H17M12 17V21M6 11H9L11 7L14 14L16 10H18",
    "fleet": "M3 9V4H8M16 4H21V9M21 15V20H16M8 20H3V15M7 8L17 16M17 8L7 16M10 10H14V14H10Z",
    "search": "M17 10a7 7 0 1 1-14 0a7 7 0 1 1 14 0M15 15L22 22M10 7V13M7 10H13",
    "map": "M3 5L9 3L15 6L21 4V19L15 21L9 18L3 20ZM9 3V18M15 6V21",
    "fire": "M12 2C14 9 5 9 5 15C5 19 8 22 12 22S20 19 20 14C20 11 19 8 16 6Q16 10 14 11Q16 6 12 2ZM12 14Q6 21 12 22Q18 20 12 14Z",
    "water": "M2 7Q5 4 8 7T14 7T20 7L22 7M2 12Q5 9 8 12T14 12T20 12L22 12M2 17Q5 14 8 17T14 17T20 17L22 17",
    "clock": "M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M12 6V12L16 14",
    "gear": "M3 6H14M18 6H21M3 12H5M9 12H21M3 18H12M16 18H21M14 4H18V8H14ZM5 10H9V14H5ZM12 16H16V20H12Z",
    "folder": "M3 7V4H10L12 6H21V10M2 9H22L19 20H3Z",
    "link": "M5 8C9 4 15 4 19 8M2 5Q12 -3 22 5M8 11Q12 8 16 11M12 13V21M9 21H15",
    "cam": "M3 6H16V18H3ZM16 10L22 7V17L16 14Z",
    "play": "M7 4L20 12L7 20Z",
    "pause": "M8 5V19M16 5V19",
    "stop": "M5 5H19V19H5Z",
    "restart": "M4 10A8.5 8.5 0 1 1 5 17M4 4V10H10",
    "save": "M4 14V20H20V14M12 3V15M7 10L12 15L17 10",
    "snap": "M3 7H7L9 4H15L17 7H21V20H3ZM16 13A4 4 0 1 1 8 13A4 4 0 1 1 16 13",
    "expand": "M3 9V3H9M15 3H21V9M21 15V21H15M9 21H3V15",
    "boxes": "M3 9V4H8M16 4H21V9M21 15V20H16M8 20H3V15M8 9H16V15H8Z",
    "sound": "M3 9H7L12 5V19L7 15H3ZM16 8Q20 12 16 16M19 5Q25 12 19 19",
    "silent": "M3 9H7L12 5V19L7 15H3ZM16 9L22 15M22 9L16 15",
    "list": "M9 6H21M9 12H21M9 18H21M3 6H4M3 12H4M3 18H4",
    "alarm": "M12 3L22 20H2ZM12 9V14M12 17V17.2",
    "tick": "M4 12L10 18L20 6",
    "info": "M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M12 10V17M12 7V7.2",
    "chip": "M5 5H19V19H5ZM9 9H15V15H9ZM9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22",
    "x": "M5 5L19 19M5 19L19 5",
    "arrow": "M5 9L12 16L19 9",
    "up": "M5 15L12 8L19 15",
    "next": "M6 5L15 12L6 19ZM18 5V19",
    "back": "M18 5L9 12L18 19ZM6 5V19",
}


from functools import lru_cache

@lru_cache(maxsize=96)
def icon(key, color=SAGE, size=20):
    if key == "mark":
        content = ('<path fill="#c1ee79" d="M0 2L22 7L25 11L28 7L50 2L44 10L30 13L25 21L20 13L6 10Z"/>'
                   '<path fill="#8fa453" d="M6 14L18 17L25 26L32 17L44 14L25 35Z"/>'
                   '<path fill="#c1ee79" d="M21 4L25 0L29 4L25 8Z"/>')
        view = '0 0 50 35'
    else:
        fill = color if key in {"play","stop","next","back"} else "none"
        content = (f'<path d="{PATHS[key]}" stroke="{color}" stroke-width="1.8" fill="{fill}" '
                   'stroke-linecap="round" stroke-linejoin="round"/>')
        view = '0 0 24 24'
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">{content}</svg>'
    pm = QPixmap(size*2, size*2)
    pm.fill(Qt.transparent)
    paint = QPainter(pm)
    QSvgRenderer(svg.encode()).render(paint, QRectF(0, .30*size if key=="mark" else 0,
                                                    size*2, size*1.40 if key=="mark" else size*2))
    paint.end()
    pm.setDevicePixelRatio(2.)
    return QIcon(pm)


STYLE = """
QWidget {background:transparent;color:#e3ecdf;font-family:'Segoe UI','Microsoft YaHei',Tahoma;font-size:14px;}
QMainWindow,QDialog,#base {background:#090f0e}
QFrame#top {background:#101b18;border-bottom:1px solid #364533}
QFrame#panel {background:#101b18;border:1px solid #2c4038;border-radius:10px}
QFrame#inset {background:#0e1611;border:1px solid #2e3b2e;border-radius:6px}
QFrame#line {background:#2b392d}
QPushButton, QComboBox, QLineEdit, QSpinBox {border:1px solid #394937;border-radius:6px;
    background:#18231b;min-height:32px;padding:1px 10px;font-weight:600;}
QLineEdit,QSpinBox,QComboBox {background:#0c130f;selection-background-color:#53694a;font-weight:400;}
QPushButton:hover, QComboBox:hover {background:#263628;border-color:#789459}
QLineEdit:focus,QPushButton:focus,QComboBox:focus,QSpinBox:focus {border-color:#b3d683;}
QPushButton:pressed {background:#384931}
QComboBox::drop-down{border:none;width:24px;}
QComboBox QAbstractItemView {background:#17251b;border:1px solid #3c523d;selection-background-color:#394d2f;outline:0;color:#e7f2e3;}
QPushButton#flat {border:1px solid transparent;background:transparent;color:#b9c9b9;padding:0 6px;}
QPushButton#flat:hover {background:#263527;color:#dcf6c0;}
QPushButton#flat:checked,QPushButton#mode:checked {background:#26381d;border:1px solid #799d47;color:#d0f998;}
QPushButton#mode {min-height:36px;font-weight:700;font-size:16px;border:1px solid #334333;background:#131e17;}
QPushButton#mode:hover {background:#223423;}
QPushButton#primary {background:#b4df70;color:#13200c;border:none;
   font-size:16px;font-weight:bold;min-height:39px;}
QPushButton#primary:hover {background:#cbf689;}
QPushButton#primary:pressed {background:#98be59;}
QPushButton#danger {background:#301e19;color:#ffad98;border-color:#784a37;}
QPushButton#danger:hover{background:#522e21;}
QPushButton:disabled,QPushButton#flat:disabled,QPushButton#primary:disabled,
QPushButton#danger:disabled,QComboBox:disabled,QLineEdit:disabled,QSpinBox:disabled {background:#141c17;color:#728076;border-color:#29342b;}
QLabel {background:transparent}
QToolTip {color:#ebf9de;background:#253429;border:1px solid #65794b;padding:5px}
QScrollArea {border:0}
QScrollBar:vertical {background:#111913;width:7px;margin:0;}
QScrollBar::handle:vertical {background:#495e40;border-radius:3px;min-height:30px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:none}
QScrollBar:horizontal{height:8px;background:#111913}
QScrollBar::handle:horizontal{background:#495e40}
QListWidget,QTableWidget{background:#101a14;border:1px solid #314432;outline:0;alternate-background-color:#142119;selection-background-color:#33462c;}
QHeaderView::section{background:#223122;color:#cee4bc;padding:7px;border:0;font-weight:bold;}
QTableCornerButton::section {background:#223122;border:0}
QListWidget::item{padding:9px}
QSlider::groove:horizontal{height:4px;background:#364436;border-radius:2px;}
QSlider::sub-page:horizontal{background:#abd76b;border-radius:2px;}
QSlider::handle:horizontal{background:#d6ff96;margin:-5px 0;width:13px;border-radius:6px;}
QSlider::handle:horizontal:disabled{background:#98b772;}
"""


def layout(parent=None, vertical=False, gap=8, pad=0):
    box = (QVBoxLayout if vertical else QHBoxLayout)(parent)
    box.setContentsMargins(*(pad if isinstance(pad, tuple) else (pad,)*4))
    box.setSpacing(gap)
    return box


def pane(name="panel"):
    w = QFrame()
    w.setObjectName(name)
    return w


def divider():
    w = pane("line")
    w.setFixedHeight(1)
    return w


def label(text="", color=BRIGHT, size=14, bold=False, mono=False, align=Qt.AlignRight):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setAlignment(align | Qt.AlignVCenter | Qt.AlignAbsolute)
    family = "Consolas" if mono else "Segoe UI"
    w.setStyleSheet(f"color:{color};font-family:'{family}','Microsoft YaHei';font-size:{size}px;"
                    f"font-weight:{700 if bold else 400};")
    return w


def button(name, text="", tip="", style="flat", color=SAGE, size=18):
    w = QPushButton(text)
    w.setObjectName(style)
    w.setCursor(Qt.PointingHandCursor)
    w.setToolTip(tip or text)
    w.setAccessibleName(tip or text)
    if name:
        w.setIcon(icon(name, color, size))
        w.setIconSize(QSize(size, size))
    if not text:
        w.setFixedWidth(36)
    return w


def description(row):
    if row["label"]=="Person in water" and row.get("swim_motion"):
        return tr("حركة سباحة محتملة")
    if row["label"] == "smoke" and row.get("origin") == "light":
        return tr("دخان خفيف")
    return NAMES[row["label"]]


def percent(score):
    # Keep the percent sign with the digits in an Arabic paragraph.
    return f"\u200e{score:.0%}\u200e"


def tint(row):
    if row["label"] == "SAR animal":
        return SAGE
    if row["label"] == "SAR person":
        return LIME if row.get("confirmed") else GOLD
    if row["label"] in ("Repeated reach", "Low movement"):
        return GOLD
    if row["label"]=="Person drowning" and row.get("confirmed") is False:
        return GOLD
    if row["label"] in ("Person drowning", "flame", "Fire-Smoke"):
        return DANGER
    if row["label"] == "smoke":
        return LIME if row.get("confirmed") else GOLD
    return AQUA


class Readings(QStyledItemDelegate):
    """Keep the class, track and model score aligned across scripts."""
    compact = False

    def sizeHint(self, option, index):
        return QSize(120, 35 if self.compact else 45)

    def paint(self, p, option, index):
        row = index.data(Qt.UserRole)
        if not row:
            return super().paint(p, option, index)
        p.save()
        rect = option.rect.adjusted(11, 0, -11, -7)
        color = QColor(tint(row))
        p.setPen(color)
        font = QFont("Segoe UI")
        font.setPixelSize(14)
        font.setBold(True)
        p.setFont(font)
        available = rect.width()-(102 if row.get("track_id") is not None else 54)
        text = description(row)
        if QFontMetrics(font).horizontalAdvance(text)>available:
            font.setPixelSize(12)
            p.setFont(font)
        p.drawText(rect, Qt.AlignRight | Qt.AlignVCenter | Qt.AlignAbsolute,
                   QFontMetrics(font).elidedText(text,Qt.ElideRight,max(24,available)))
        font.setFamily("Consolas")
        p.setFont(font)
        p.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, f"{row['score']:.0%}")
        if row.get("track_id") is not None:
            p.setPen(QColor(SAGE))
            p.drawText(rect.adjusted(52,0,0,0), Qt.AlignLeft | Qt.AlignVCenter, f"#{row['track_id']}")
        bar = QRectF(rect.left(), rect.bottom()-3, rect.width(), 2)
        p.fillRect(bar, QColor(LINE))
        bar.setWidth(bar.width()*row["score"])
        bar.moveRight(rect.right())
        p.fillRect(bar, color)
        p.restore()


class Viewport(QWidget):
    """Scale pixels and normalized labels using the exact same letterbox rect."""
    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = QPixmap()
        self.rows = []
        self.show_boxes = True
        self.message = ""
        self.tag = ""
        self.caption = ""
        self.error = False
        self.setObjectName("viewport")

    def empty(self, message, error=False):
        self.image = QPixmap()
        self.rows = []
        self.message = message
        self.error = error
        self.update()

    def display(self, pixmap, rows, tag, caption):
        self.image, self.rows = pixmap, rows
        self.tag, self.caption = tag, caption
        self.message = ""
        self.error = False
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#070d0a"))
        w, h = self.width(), self.height()
        if self.image.isNull():
            p.setPen(QColor("#16251c"))
            for x in range(w//2 % 40, w, 40):
                p.drawLine(x,0,x,h)
            for y in range(h//2 % 40, h, 40):
                p.drawLine(0,y,w,y)
            mark = icon("alarm" if self.error else "mark", DANGER, 65)
            mark.paint(p, w//2-32,h//2-60,64,64)
            p.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
            p.setPen(QColor(DANGER if self.error else BRIGHT))
            p.setLayoutDirection(Qt.RightToLeft if i18n.language==0 else Qt.LeftToRight)
            p.drawText(self.rect().adjusted(30, h//2+12, -30, -5),
                       Qt.AlignTop | Qt.AlignHCenter | Qt.TextWordWrap, self.message)
            return
        scale = min(w/self.image.width(), h/self.image.height())
        iw, ih = self.image.width()*scale, self.image.height()*scale
        l, t = (w-iw)/2, (h-ih)/2
        p.drawPixmap(QRectF(l,t,iw,ih), self.image, QRectF(self.image.rect()))
        shade = QLinearGradient(0,t+ih-55,0,t+ih)
        shade.setColorAt(0, QColor(4,12,8,0))
        shade.setColorAt(1, QColor(4,12,8,202))
        p.fillRect(QRectF(l,t+ih-55,iw,55), shade)
        p.setPen(QPen(QColor(220,246,184,184), 1.6))
        for x,dx in [(l+11,1),(l+iw-11,-1)]:
            for y,dy in [(t+11,1),(t+ih-11,-1)]:
                p.drawLine(QPointF(x,y),QPointF(x+16*dx,y))
                p.drawLine(QPointF(x,y),QPointF(x,y+16*dy))
        font = QFont("Consolas")
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor("#dce8d3"))
        p.drawText(QRectF(l+24,t+ih-39,iw-48,25),Qt.AlignLeft | Qt.AlignVCenter,self.tag)
        if iw > 370:
            p.drawText(QRectF(l+24,t+ih-39,iw-48,25),Qt.AlignRight | Qt.AlignVCenter,self.caption)
        if self.show_boxes:
            p.setLayoutDirection(Qt.RightToLeft if i18n.language==0 else Qt.LeftToRight)
            captions = []
            bounds = QRectF(l,t,iw,ih)
            f = QFont("Segoe UI")
            f.setPixelSize(14)
            f.setBold(True)
            p.setFont(f)
            # Keep compact callouts clear of nearby search targets.
            sar_boxes = []
            for item in self.rows:
                if item["label"] == "SAR person":
                    a,b,c,d = item["box_xyxy"]
                    sar_boxes.append(QRectF(l+a*iw-3,t+b*ih-3,(c-a)*iw+6,(d-b)*ih+6))
            for item in self.rows:
                a,b,c,d = item["box_xyxy"]
                x,y,r,u = l+a*iw,t+b*ih,l+c*iw,t+d*ih
                col = QColor(tint(item))
                rect = QRectF(x,y,r-x,u-y)
                p.setPen(QPen(QColor(0,0,0,128), 3))
                p.drawRect(rect)
                p.setPen(QPen(col, 1.25))
                p.drawRect(rect)
                side = min(17,(r-x)/3,(u-y)/3)
                for ax,dx in [(x,1),(r,-1)]:
                    for ay,dy in [(y,1),(u,-1)]:
                        p.setPen(QPen(col, 3))
                        p.drawLine(QPointF(ax,ay), QPointF(ax+dx*side,ay))
                        p.drawLine(QPointF(ax,ay), QPointF(ax,ay+dy*side))
                track = item.get("track_id")
                tag = f"  \u200e#{track}\u200e" if track is not None else ""
                if item.get("reacquired"):
                    tag += "  ·  "+tr("عاد التتبّع")
                txt = f"{description(item)}{tag}   {percent(item['score'])}"
                short = item["label"] == "SAR person" and len(sar_boxes)>=3 and track is not None
                if short:
                    txt = f"‎#{track}"
                tw = min(QFontMetrics(f).horizontalAdvance(txt)+18,iw-4)
                left = min(x,l+iw-tw-1)
                # Steam, smoke and flame can share an edge. Try all sides before
                # stacking captions, and never paint over an earlier label.
                positions = [(left,y-27),(left,u+1),(x-tw-2,y),(r+2,y),(left,y+2)]
                for shift in range(1,len(captions)+2):
                    positions.extend([(left,y-27-28*shift),(left,y+2+28*shift)])
                if short:
                    mid = (x+r-tw)/2
                    positions = [(mid+j,y-31-m) if top else (mid+j,u+5+m)
                                 for m in (0,30,60,90) for j in (0,-tw,tw)
                                 for top in (True,False)] + positions
                for xx,yy in positions:
                    caption = QRectF(xx,yy,tw,26)
                    if short and any(caption.intersects(z) for z in sar_boxes):
                        continue
                    if bounds.contains(caption) and not any(
                            rect.intersects(caption) for rect,_,_ in captions):
                        if short:
                            ax,ay=(x+r)/2,(y+u)/2
                            bx=max(xx+3,min(xx+tw-3,ax))
                            by=max(yy,min(yy+26,ay))
                            p.setPen(QPen(QColor(0,0,0,155),3))
                            p.drawLine(QPointF(ax,ay),QPointF(bx,by))
                            p.setPen(QPen(col,1.3))
                            p.drawLine(QPointF(ax,ay),QPointF(bx,by))
                        captions.append((caption,col,txt))
                        break
            for caption,col,txt in captions:
                p.fillRect(caption,col)
                p.setPen(QColor("#0c170a"))
                p.drawText(caption, Qt.AlignCenter, txt)
