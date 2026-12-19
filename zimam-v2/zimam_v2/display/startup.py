"""Non-blocking progress strip. Source selection stays available during warm-up."""
from PyQt5.QtCore import QElapsedTimer,QTimer,Qt
from PyQt5.QtWidgets import QFrame,QProgressBar
from .skin import label,layout,SAGE,LIME,BRIGHT
from .i18n import tr

class Startup(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("inset")
        row = layout(self,gap=15,pad=(18,7,18,7))
        self.stage = label("",LIME,13,True,True,Qt.AlignLeft)
        self.time = label("00:00",SAGE,13,True,True)
        self.title = label("",BRIGHT,14,True)
        row.addWidget(self.stage)
        progress = QProgressBar()
        progress.setRange(0,0)
        progress.setTextVisible(False)
        progress.setFixedHeight(4)
        progress.setStyleSheet("QProgressBar {background:#32422b;border:0;border-radius:2px;}"
                              "QProgressBar::chunk {background:#b4df70;border-radius:2px;}")
        row.addWidget(progress,1)
        row.addWidget(self.time)
        row.addWidget(self.title)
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

    def loading(self,module):
        stage,text = {
            "init": ("01 / 04     ENGINE",tr("تجهيز محرك التحليل")),
            "yamm": ("02 / 04     YAMM   Y11",tr("تحميل يم وفحص الأوزان")),
            "sadeem": ("03 / 04     SADEEM   S13",tr("تحميل سديم وفحص الأوزان")),
            "athar": ("04 / 04     ATHAR   A02",tr("تحميل أثر وفحص الأوزان")),
        }[module]
        self.stage.setText(stage)
        self.title.setText(text)
