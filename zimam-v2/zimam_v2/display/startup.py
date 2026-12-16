"""Visible startup stages for the resident inference process."""
from .i18n import tr
from . import i18n
from PyQt5.QtCore import Qt, QElapsedTimer, QTimer
from PyQt5.QtGui import QPainter, QColor
from PyQt5.QtWidgets import QWidget, QProgressBar

from .skin import label, layout, pane, divider, icon, LIME, SAGE, MUTED, BRIGHT


class Startup(QWidget):
    def __init__(self):
        super().__init__()
        root = layout(self, True, 0)
        root.addStretch()
        panel = pane()
        panel.setFixedWidth(542)
        body = layout(panel, True, 12, (34, 30, 34, 26))
        mark = label(align=Qt.AlignCenter)
        mark.setPixmap(icon("mark", size=82).pixmap(82, 82))
        body.addWidget(mark)
        brand = label("ZIMAM", align=Qt.AlignCenter)
        brand.setStyleSheet("font: bold 32px 'Consolas';letter-spacing:7px;color:#c1ee79;")
        body.addWidget(brand)
        body.addWidget(label(tr("زمام   /   المراقبة والإنقاذ"), BRIGHT, 17, True, align=Qt.AlignCenter))
        body.addSpacing(9)
        body.addWidget(divider())
        self.title = label("", BRIGHT, 17, True)
        self.time = label("00:00", LIME, 16, True, True)
        row = layout()
        row.addWidget(self.time)
        row.addStretch()
        row.addWidget(self.title)
        body.addLayout(row)
        progress = QProgressBar()
        progress.setRange(0, 0)
        progress.setTextVisible(False)
        progress.setFixedHeight(5)
        progress.setStyleSheet("QProgressBar {background:#32422b;border:0;border-radius:2px;}"
                                "QProgressBar::chunk {background:#b4df70;border-radius:2px;}")
        body.addWidget(progress)
        self.stage = label("", SAGE, 14, True, True, Qt.AlignLeft)
        body.addWidget(self.stage)
        body.addWidget(label(tr("تُحمّل النماذج مرة واحدة وتبقى جاهزة للفيديوهات التالية."),
                             MUTED, 14, align=Qt.AlignCenter))
        root.addWidget(panel, 0, Qt.AlignCenter)
        root.addStretch()
        self.elapsed = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)

    def start(self):
        self.elapsed.start()
        self.timer.start(250)
        self.loading("init")

    def tick(self):
        secs = self.elapsed.elapsed()//1000
        self.time.setText(f"{secs//60:02d}:{secs%60:02d}")

    def loading(self, module):
        stage, text = {
            "init": ("01 / 03     ENGINE", tr("تجهيز محرك التحليل")),
            "sadeem": ("02 / 03     SADEEM   S13", tr("تحميل سديم وفحص الأوزان")),
            "yamm": ("03 / 03     YAMM   V1", tr("تحميل يم وفحص الأوزان")),
        }[module]
        self.stage.setText(stage)
        self.title.setText(text)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#090f0c"))
        p.setPen(QColor("#142018"))
        for x in range(self.width()//2 % 48, self.width(), 48):
            p.drawLine(x,0,x,self.height())
        for y in range(self.height()//2 % 48, self.height(), 48):
            p.drawLine(0,y,self.width(),y)
