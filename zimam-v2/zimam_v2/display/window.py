"""ZIMAM monitoring window. Camera access starts only on an explicit run."""
import json
from datetime import datetime
from pathlib import Path
import sys

from PyQt5.QtCore import Qt, QTimer, QSaveFile, QIODevice
from PyQt5.QtGui import QKeySequence, QPixmap, QColor
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QFileDialog, QComboBox,
    QLineEdit, QSpinBox, QStackedWidget, QScrollArea, QButtonGroup, QTableWidget, QHeaderView,
    QTableWidgetItem, QAbstractItemView, QShortcut, QDialog, QListWidget, QSlider, QSizePolicy)

from .common import (EXAMPLES, MEDIA, NAMES, ERRORS, Problem,
                     source, timecode)
from .session import Session, example
from .startup import Startup
from .alarm import Alarm
from . import i18n
from .i18n import tr
from .skin import (button, label, pane, layout, icon, divider, Viewport, Readings,
                   percent, description, LIME, SAGE, DARK, BRIGHT, GOLD, MUTED, DANGER, STYLE, AQUA)


def badge(text, color=LIME):
    w = label(text, color, 13, True, align=Qt.AlignCenter)
    decorate(w, color)
    return w


def decorate(w, color):
    w.setStyleSheet(f"background:#1b281b;color:{color};"
                     "border:1px solid #415235;border-radius:5px;padding:4px 10px;"
                     "font-weight:600;font-size:13px;")


def pictogram(name, color=LIME, size=19):
    w = label()
    w.setPixmap(icon(name,color,size).pixmap(size,size))
    w.setFixedSize(size,size)
    return w


def title(text, symbol, size=16):
    row = layout(gap=8)
    row.addWidget(label(text, BRIGHT, size, True))
    row.addWidget(pictogram(symbol, SAGE, size+3))
    return row


class Window(QMainWindow):
    def __init__(self, initial_module="sadeem"):
        super().__init__()
        self.feed_unit = None
        self.setWindowTitle(tr("ZIMAM  •  زمام   |   المراقبة والإنقاذ")+"   2.2.0")
        self.setWindowIcon(icon("mark",size=48))
        self.setLayoutDirection(Qt.LeftToRight)
        self.setMinimumSize(930, 580)
        bounds = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1450,bounds.width()-40),min(887,bounds.height()-65))
        self.setAcceptDrops(True)
        self.session = None
        self.alarm = Alarm()
        self.runtime = Session(self)
        self.runtime.frame.connect(self.on_frame)
        self.runtime.picture.connect(self.on_picture)
        self.runtime.status.connect(self.on_status)
        self.runtime.done.connect(self.on_done)
        self.runtime.loading.connect(self.on_loading)
        self.runtime.prepared.connect(self.on_prepared)
        self.module = "sadeem"
        self.video_file = ""
        self.device = ""
        self.frames = []
        self.position = 0
        self.records = []
        self.pending = 0
        self.count = 0
        self.archived = False
        self.last = None
        self.zoom = False
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self.advance_preview)
        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self.clock_tick)
        self.clock_timer.start(1000)
        base = QWidget()
        base.setObjectName("base")
        self.pages = QStackedWidget()
        self.pages.addWidget(base)
        self.boot = Startup()
        self.boot.hide()
        self.setCentralWidget(self.pages)
        root = layout(base, vertical=True, gap=0)
        self.header = self.build_header()
        root.addWidget(self.header)
        root.addWidget(self.boot)
        self.body = layout(gap=12,pad=(14,12,14,12))
        root.addLayout(self.body,1)
        self.main_column = layout(vertical=True,gap=12)
        self.body.addLayout(self.main_column,1)
        self.main_column.addWidget(self.build_screen(),1)
        self.main_column.addWidget(self.build_log())
        self.sidebar = self.build_sidebar()
        self.body.addWidget(self.sidebar)
        from .fleet import FleetPanel
        self.fleet_panel=FleetPanel(self)
        self.fleet_panel.hide()
        self.body.addWidget(self.fleet_panel)
        self.camera.valueChanged.connect(self.unlink_feed)
        self.stream.textEdited.connect(self.unlink_feed)
        self.footer = self.build_footer()
        root.addWidget(self.footer)
        self.clock_tick()
        self.pick_module(initial_module)
        self.adjust_columns()
        for keys, handler in [("Ctrl+O",self.browse),("F11",self.expand),
                              ("Escape",self.restore),("Ctrl+S",self.snapshot)]:
            QShortcut(QKeySequence(keys),self,activated=handler)

    def prepare(self):
        self.boot.show()
        self.boot.start()
        self.runtime.warmup()
        self.controls()

    def on_loading(self, module):
        if self.runtime.warming:
            self.boot.loading(module)
        else:
            self.canvas.empty(tr("جارٍ تجهيز النموذج على المعالج المحدد…"))

    def on_prepared(self, devices, errors):
        self.boot.timer.stop()
        self.boot.hide()
        self.controls()
        if errors:
            names = {"sadeem":tr("سديم"), "yamm":tr("يم"), "athar":tr("أثر")}
            failed = " + ".join(names[key] for key in errors)
            reason = ERRORS.get(next(iter(errors.values())), ERRORS["analysis"])
            self.info(tr("تعذّر تجهيز") + f" {failed}. {reason}", DANGER)
        elif self.archived:
            self.info(tr("العقول الثلاثة جاهزة. هذه معاينة مسجّلة. اضغط «بدء التحليل» لتشغيل النموذج."), SAGE)

    def build_header(self):
        top = pane("top")
        row = layout(top,pad=(19,9,17,9),gap=11)
        row.addWidget(pictogram("mark",size=40))
        word = label("ZIMAM", LIME, 25, True, True)
        word.setStyleSheet("font: bold 25px 'Consolas';letter-spacing:3px;color:#c1ee79;")
        row.addWidget(word)
        row.addWidget(label("2.2.0", SAGE, 13, True, True))
        row.addSpacing(15)
        self.selector = QButtonGroup(self)
        self.modes = {}
        for key,text,sym,tone in [("yamm",tr(" يم"),"water","#69e3cb"),("sadeem",tr(" سديم"),"fire",GOLD),("athar",tr(" أثر"),"search",LIME)]:
            btn = button(sym,text,style="mode",color=tone,size=20)
            btn.setCheckable(True)
            btn.setMinimumWidth(94)
            btn.setStyleSheet("QPushButton#mode:checked{color:"+tone+";border:1px solid "+tone+
                              ";background:"+("#122d2b" if key=="yamm" else "#23331b" if key=="athar" else "#30281a")+";}")
            self.selector.addButton(btn)
            btn.clicked.connect(lambda checked,k=key:self.pick_module(k))
            self.modes[key] = btn
            row.addWidget(btn)
        row.addStretch()
        self.clock = label("",SAGE,15,True,True)
        row.addWidget(self.clock)
        row.addSpacing(6)
        self.fleet_btn = button("map",tr("الخريطة والأسطول"),tr("الخريطة والأسطول"),style="normal",color=AQUA)
        self.fleet_btn.setCheckable(True)
        self.fleet_btn.setStyleSheet("QPushButton:checked{background:#16332f;color:#78ead0;border-color:#52897b;}")
        self.fleet_btn.clicked.connect(self.show_fleet)
        row.addWidget(self.fleet_btn)
        self.languages = QComboBox()
        self.languages.addItems(i18n.LANGUAGES)
        self.languages.setCurrentIndex(i18n.language)
        self.languages.setFixedWidth(126)
        self.languages.setAccessibleName("Language")
        arrow = pictogram("arrow",SAGE,16)
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.setParent(self.languages)
        arrow.move(100,10)
        self.languages.currentIndexChanged.connect(lambda index:i18n.switch(self,index))
        row.addWidget(self.languages)
        return top

    def build_screen(self):
        box = pane()
        self.screen_panel = box
        col = layout(box,True,0)
        head = layout(gap=10,pad=(13,9,14,9))
        self.state = badge(tr("جاهز"))
        head.addWidget(self.state)
        self.filename = label("—",MUTED,13,False,True,Qt.AlignLeft)
        self.filename.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        head.addWidget(self.filename,1)
        self.role = label("",BRIGHT,15,True)
        self.role.setSizePolicy(QSizePolicy.Preferred,QSizePolicy.Preferred)
        head.addWidget(self.role)
        self.water_version = badge("Y11","#69e3cb")
        head.addWidget(self.water_version)
        self.land_version = badge("A02",LIME)
        head.addWidget(self.land_version)
        self.version = QComboBox()
        self.version.addItems(["S13","S12"])
        self.version.setFixedWidth(78)
        self.version.setAccessibleName(tr("وحدة التحليل"))
        arrow = pictogram("arrow",SAGE,16)
        arrow.setParent(self.version)
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.move(53,10)
        self.version.currentTextChanged.connect(self.pick_version)
        head.addWidget(self.version)
        col.addLayout(head)
        self.canvas = Viewport()
        self.canvas.setToolTip(tr("انقر مرتين لتوسيع العرض"))
        self.canvas.mouseDoubleClickEvent = lambda event: self.expand()
        col.addWidget(self.canvas,1)
        row = layout(pad=(11,6,11,6),gap=6)
        self.play = button("play",tip=tr("تشغيل المعاينة"),color=LIME,size=20)
        self.play.clicked.connect(self.pause_or_play)
        row.addWidget(self.play)
        self.stop_btn = button("stop",tip=tr("إيقاف التحليل"),color=DANGER)
        self.stop_btn.clicked.connect(self.stop)
        row.addWidget(self.stop_btn)
        self.counter = label("--:--",BRIGHT,14,True,True,Qt.AlignCenter)
        row.addWidget(self.counter)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0,1000)
        self.slider.setCursor(Qt.PointingHandCursor)
        self.slider.sliderPressed.connect(self.pause_preview)
        self.slider.valueChanged.connect(self.scrub)
        self.slider.setAccessibleName(tr("موضع المعاينة المسجّلة"))
        row.addWidget(self.slider,1)
        self.duration = label("--:--",MUTED,14,False,True,Qt.AlignCenter)
        row.addWidget(self.duration)
        self.speed = QComboBox()
        for v in (1,1.5,2,4):
            self.speed.addItem(f"{v}×",v)
        self.speed.setFixedWidth(76)
        self.speed.setToolTip(tr("سرعة عرض الملف"))
        self.speed.setAccessibleName(self.speed.toolTip())
        arrow = pictogram("arrow", SAGE, 14)
        arrow.setParent(self.speed)
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.move(53,11)
        self.speed.currentIndexChanged.connect(self.change_speed)
        row.addWidget(self.speed)
        self.draw_btn = button("boxes",tip=tr("إظهار مربعات الكشف وإخفاؤها"),color=LIME)
        self.draw_btn.setCheckable(True)
        self.draw_btn.setChecked(True)
        self.draw_btn.toggled.connect(self.overlay)
        row.addWidget(self.draw_btn)
        self.snap = button("snap",tip=tr("حفظ لقطة مع المربعات   Ctrl+S"))
        self.snap.clicked.connect(self.snapshot)
        row.addWidget(self.snap)
        wide = button("expand",tip=tr("توسيع العرض   F11"))
        wide.clicked.connect(self.expand)
        row.addWidget(wide)
        col.addLayout(row)
        return box

    def build_log(self):
        self.log_box = pane()
        col = layout(self.log_box,True,4,(13,7,13,9))
        head = layout(gap=9)
        more = button("list",tr(" السجل الكامل"))
        more.clicked.connect(self.history)
        head.addWidget(more)
        head.addStretch()
        self.review_count = badge("0")
        head.addWidget(self.review_count)
        head.addLayout(title(tr("طلبات المراجعة"),"alarm",15))
        col.addLayout(head)
        self.log_box.setObjectName("review")
        self.last_event = label()
        self.last_event.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.last_event.setMinimumHeight(28)
        row = layout(gap=12)
        self.ack = button("tick",tr(" تمّت المراجعة"),tr("تسجيل الاطلاع على جميع الطلبات المعلّقة محليًا"),"normal",LIME)
        self.ack.clicked.connect(self.mark_reviewed)
        row.addWidget(self.ack)
        row.addWidget(self.last_event,1)
        self.event_at = label("",GOLD,14,True,True)
        row.addWidget(self.event_at)
        col.addLayout(row)
        return self.log_box

    def build_sidebar(self):
        panel = pane()
        col = layout(panel,True,10,(15,13,15,12))
        row = layout()
        self.demo = button("restart",tr(" مثال"),tr("معاينة آخر تشغيل محفوظ من المثال المحلي"))
        self.demo.clicked.connect(self.reset_example)
        row.addWidget(self.demo)
        row.addStretch()
        row.addLayout(title(tr("مصدر الصورة"),"cam",15))
        col.addLayout(row)
        self.source_btns = {}
        self.source_group = QButtonGroup(self)
        row = layout(gap=4)
        for key,text,sym in [("rtsp",tr(" بث"),"link"),("camera",tr(" كاميرا"),"cam"),("file",tr(" ملف"),"folder")]:
            btn = button(sym,text,style="flat",size=16)
            btn.setCheckable(True)
            self.source_group.addButton(btn)
            self.source_btns[key] = btn
            btn.clicked.connect(lambda checked,k=key:self.select_input(k))
            row.addWidget(btn,1)
        col.addLayout(row)
        self.source_fields = QStackedWidget()
        self.source_fields.setFixedHeight(39)
        row = layout(gap=6)
        self.open_file = button("folder",tr(" فتح"),tip=tr("اختيار فيديو   Ctrl+O"),style="normal",color=LIME)
        self.open_file.clicked.connect(self.browse)
        row.addWidget(self.open_file)
        self.path = QLineEdit()
        self.path.setPlaceholderText(tr("اختر ملف فيديو"))
        self.path.setReadOnly(True)
        self.path.setCursor(Qt.PointingHandCursor)
        self.path.mouseReleaseEvent = lambda event: self.browse() if event.button()==Qt.LeftButton else None
        self.path.setMinimumWidth(30)
        self.path.setAlignment(Qt.AlignLeft)
        row.addWidget(self.path,1)
        fw = QWidget()
        fw.setLayout(row)
        self.source_fields.addWidget(fw)
        self.camera = QSpinBox()
        self.camera.setRange(0,255)
        self.camera.setPrefix("USB  /  ")
        self.camera.setToolTip(tr("رقم كاميرا الجهاز"))
        self.source_fields.addWidget(self.camera)
        self.stream = QLineEdit()
        self.stream.setEchoMode(QLineEdit.Password)
        self.stream.setPlaceholderText("rtsp://host:port/stream")
        self.stream.setToolTip(tr("عنوان البث مخفي ولا يُكتب في السجل"))
        self.source_fields.addWidget(self.stream)
        col.addWidget(self.source_fields)
        row = layout(gap=7)
        self.device_menu = QComboBox()
        self.device_menu.addItem(tr("تلقائي"), "auto")
        self.device_menu.addItem("CPU", "cpu")
        self.device_menu.addItem("CUDA", "cuda")
        self.device_menu.setFixedWidth(116)
        arrow = pictogram("arrow", SAGE, 16)
        arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        arrow.setParent(self.device_menu)
        arrow.move(84, 10)
        self.device_menu.setToolTip(tr("تلقائي يختار بطاقة CUDA المتاحة أو المعالج"))
        row.addWidget(self.device_menu)
        row.addStretch()
        row.addWidget(label(tr("المعالج"),SAGE,14,True))
        row.addWidget(pictogram("chip",SAGE,17))
        col.addLayout(row)
        self.start = button("play",tr("  بدء التحليل"),tr("تشغيل تحليل جديد للمصدر المحدد"),"primary",DARK)
        self.start.clicked.connect(self.run)
        self.start.setMinimumHeight(44)
        col.addWidget(self.start)
        col.addWidget(divider())
        row = layout()
        self.nbox = badge("0")
        row.addWidget(self.nbox)
        row.addStretch()
        row.addLayout(title(tr("الرصد الحالي"),"boxes",15))
        col.addLayout(row)
        self.box_table = QListWidget()
        self.box_table.setItemDelegate(Readings(self.box_table))
        self.box_table.setLayoutDirection(Qt.RightToLeft)
        self.box_table.setFocusPolicy(Qt.NoFocus)
        self.box_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.box_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.box_table.setMinimumHeight(55)
        self.box_table.setStyleSheet("QListWidget{background:#0d1510;border-radius:5px;}"
                                     "QListWidget::item{padding:0 6px;font-size:14px;}")
        self.box_table.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Ignored)
        col.addWidget(self.box_table,1)
        self.sound = button("silent",tr("  تنبيه صوتي"),tr("نغمة متدرجة حسب درجة الطلب الجديد"))
        self.sound.setCheckable(True)
        self.sound.toggled.connect(self.toggle_sound)
        row = layout(gap=4)
        row.addWidget(self.sound)
        row.addStretch()
        self.sound_state = label(tr("صامت"),MUTED,13,True)
        self.sound.setChecked(True)
        row.addWidget(self.sound_state)
        col.addLayout(row)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setFixedWidth(318)
        self.side_layout = col
        return scroll

    def build_footer(self):
        foot = pane("top")
        row = layout(foot,gap=12,pad=(20,7,20,7))
        self.footer_text = label("",SAGE,13,True,True,Qt.AlignLeft)
        row.addWidget(self.footer_text)
        self.notice = label("",MUTED,13)
        self.notice.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        row.addWidget(self.notice,1)
        return foot

    def clock_tick(self):
        self.clock.setText(datetime.now().strftime("%H:%M:%S"))

    def info(self, message="", color=MUTED):
        self.notice.setText(message or tr("النتائج للمراجعة البشرية ولا تؤكد وقوع حادث أو زوال الخطر."))
        self.notice.setToolTip(self.notice.text())
        self.notice.setStyleSheet(f"font-size:13px;color:{color}")

    def status(self, text, color=LIME):
        if getattr(self,"_status",None) != (text,color) or text!=self.state.text():
            self.state.setText(text)
            decorate(self.state,color)
            self._status = text,color

    def toggle_sound(self, enabled):
        self.sound.setIcon(icon("sound" if enabled else "silent",LIME if enabled else SAGE))
        self.sound_state.setText(tr("مفعّل") if enabled else tr("صامت"))

    def overlay(self, show):
        self.canvas.show_boxes = show
        self.canvas.update()

    def controls(self):
        if hasattr(self,"fleet_panel"):self.fleet_panel.refresh()
        active = self.session is not None
        for w in (*self.modes.values(),*self.source_btns.values(),self.source_fields,
                  self.demo,self.device_menu,self.version,self.start):
            w.setEnabled(not active)
        self.demo.setVisible(EXAMPLES[self.module].is_file())
        self.start.setText(tr("  التحليل جارٍ") if active else tr("  بدء التحليل"))
        if self.runtime.warming:
            self.start.setText(tr("تجهيز محرك التحليل"))
            self.start.setEnabled(False)
        self.speed.setEnabled(getattr(self,"kind","file")=="file")
        self.stop_btn.setEnabled(active)
        self.play.setEnabled(self.archived or
                             (active and self.kind=="file" and self.last is not None))
        playing = self.preview_timer.isActive() or (active and not self.session.paused)
        self.play.setIcon(icon("pause" if playing else "play",LIME,20))
        self.play.setToolTip(tr("إيقاف مؤقت") if playing else tr("تشغيل المعاينة") if self.archived else tr("متابعة"))
        self.slider.setEnabled(self.archived)
        self.slider.setToolTip(tr("تنقّل في المعاينة") if self.archived else tr("تقدّم التحليل بالتسلسل"))
        self.snap.setEnabled(self.last is not None)
        self.ack.setEnabled(bool(self.pending))
        self.ack.setVisible(bool(self.pending))
        self.ack.setText(tr(" مراجعة الكل") + f" ({self.pending})" if self.pending>1 else tr(" تمّت المراجعة"))

    def clear_view(self):
        self.preview_timer.stop()
        self.frames.clear()
        self.archived = False
        self.records.clear()
        self.pending = self.count = 0
        self.last = None
        self.position = 0
        self.last_timestamp = None
        self.canvas.empty(tr("اختر مصدر الصورة ثم ابدأ التحليل"))
        self.filename.setText("")
        self.counter.setText("--:--")
        self.duration.setText("--:--")
        self.bar(0)
        self.nbox.setText("0")
        self.box_table.clear()
        self.box_table.addItem(tr("بانتظار الصورة"))
        self.reset_log()
        self.status(tr("جاهز"),SAGE)
        self.footer_text.setText("ZIMAM    /    MONITOR")
        self.info()
        self.controls()

    def reset_log(self):
        self.last_event.setText(tr("لم يَرِد طلب مراجعة في هذه الجلسة."))
        self.review_count.setText("0")
        self.review_highlight(False)
        self.event_at.setText("")
        self.ack.setEnabled(False)

    def review_highlight(self,active):
        decorate(self.review_count, DANGER if active else SAGE)
        self.log_box.setStyleSheet("QFrame#review{background:#2b1d17;border:1px solid #bc6548;border-radius:9px;}"
                                   if active else "QFrame#review{background:#111c19;border:1px solid #2a3c35;border-radius:9px;}")

    def pick_version(self):
        if self.session or self.module != "sadeem":
            return
        if self.archived or self.video_file == str(EXAMPLES["sadeem"]) and self.kind=="file":
            self.reset_example()
        else:
            self.clear_view()
            self.set_source_label()

    def pick_module(self, module):
        if self.session or (hasattr(self, "kind") and module == self.module):
            return
        self.module = module
        self.modes[module].setChecked(True)
        self.land_version.setVisible(module=="athar")
        self.water_version.setVisible(module=="yamm")
        self.start.setStyleSheet("QPushButton#primary:enabled{background:#6ce4ca;color:#08221b;}"
                                 "QPushButton#primary:hover:enabled{background:#96efda;}" if module=="yamm" else "")
        self.version.setVisible(module=="sadeem")
        self.role.setText(tr("مراقبة الحرائق والدخان") if module=="sadeem" else tr("البحث البري عن المفقودين") if module=="athar" else tr("مراقبة حالات الإنقاذ المائي"))
        if not hasattr(self, "kind") or self.archived or (
                self.kind == "file" and self.video_file in [str(f) for f in EXAMPLES.values()]):
            self.reset_example()
        else:
            self.clear_view()
            self.set_source_label()

    def reset_example(self):
        if self.session:
            return
        self.pick_source("file")
        self.frames = example(self.module,self.version.currentText())
        if not self.frames and not EXAMPLES[self.module].is_file():
            self.video_file=""
            self.path.clear()
            self.set_source_label()
            self.canvas.empty(tr("اختر مصدر الصورة ثم ابدأ التحليل"))
            self.controls()
            return
        self.set_path(EXAMPLES[self.module])
        if not self.frames:
            self.canvas.empty(tr("المعاينة غير متوفرة. اختر فيديو محليًا لبدء التحليل."))
            self.info(tr("لا يوجد سجل معاينة مطابق للمثال المحلي."),GOLD)
            return
        self.archived = True
        self.present_sample(min(8 if self.module=="sadeem" else 19, len(self.frames)-1))
        self.status(tr("معاينة مسجّلة"),SAGE)
        self.info(tr("معاينة من نتائج محفوظة. اضغط «بدء التحليل» لتشغيل النموذج على الملف."))
        self.controls()

    def select_input(self, key):
        if key == "file":
            self.browse()
        elif key != self.kind:
            self.pick_source(key)

    def pick_source(self, key):
        if self.session:
            return
        self.feed_unit=None
        self.kind = key
        self.source_btns[key].setChecked(True)
        self.source_fields.setCurrentIndex(["file","camera","rtsp"].index(key))
        self.clear_view()
        self.set_source_label()
        if key == "rtsp":
            self.stream.setFocus()

    def set_source_label(self):
        self.filename.setText(Path(self.video_file).name if self.kind=="file" else
                              "USB CAMERA" if self.kind=="camera" else "RTSP STREAM")
        if self.feed_unit and self.kind!="file":
            self.filename.setText(f"D-{self.feed_unit:02}   /   "+self.filename.text())
        self.filename.setToolTip(self.filename.text())

    def set_path(self, file):
        self.video_file = str(file)
        self.path.setText(Path(file).name)
        self.path.setCursorPosition(0)
        self.path.setToolTip(str(file))
        self.set_source_label()

    def accept_file(self, file):
        if self.session:
            self.info(tr("أوقف الجلسة الحالية قبل تغيير المصدر."),GOLD)
            return
        try:
            path = source("file",str(file))
        except Problem as ex:
            self.info(ERRORS[str(ex)],DANGER)
            return
        self.pick_source("file")
        self.show_fleet(False)
        self.set_path(path)
        self.canvas.empty(tr("الملف جاهز. اضغط «بدء التحليل» لعرض النتائج."))

    def browse(self):
        if self.session:
            self.info(tr("أوقف الجلسة الحالية قبل تغيير المصدر."),GOLD)
            return
        self.pause_preview()
        file,_ = QFileDialog.getOpenFileName(self,tr("اختيار فيديو"), str(EXAMPLES[self.module].parent),
                                               "Video ("+" ".join("*"+s for s in MEDIA)+")")
        if file:
            self.accept_file(file)

    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if not self.session and len(urls)==1 and urls[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.accept_file(e.mimeData().urls()[0].toLocalFile())
        e.acceptProposedAction()

    def run(self):
        if self.session or self.runtime.warming:
            return
        value = {"file":self.video_file,"camera":str(self.camera.value()),
                 "rtsp":self.stream.text()}[self.kind]
        try:
            normalized = source(self.kind,value)
            if self.kind == "file":
                value = normalized
        except Problem as ex:
            if self.archived:
                self.clear_view()
                self.set_source_label()
            self.fail(str(ex))
            return
        self.clear_view()
        self.set_source_label()
        self.device = ""
        self.status(tr("فتح المصدر"),GOLD)
        self.canvas.empty(tr("جارٍ فتح المصدر ومعالجة أول لقطة…"))
        self.footer_text.setText("ZIMAM    /    INIT")
        self.session = self.runtime
        self.controls()
        self.session.launch(dict(kind=self.kind,source=value,module=self.module,
                                 device=self.device_menu.currentData(),version=self.model_version()))
        self.change_speed()

    def model_version(self):
        return {"yamm":"Y11","athar":"A02"}.get(self.module,self.version.currentText())

    def change_speed(self):
        speed = self.speed.currentData()
        if self.runtime.player:
            self.runtime.player.set_speed(speed)
        if self.preview_timer.isActive() and len(self.frames)>1:
            self.preview_timer.setInterval(max(1,round(1000*(self.frames[1][0]["at"]-self.frames[0][0]["at"])/speed)))

    def on_status(self, state):
        self.device = state.upper()
        self.canvas.empty(tr("جارٍ فتح المصدر ومعالجة أول لقطة…"))
        self.status(tr("فتح المصدر"),GOLD)

    def on_picture(self, index, stamp, image):
        # Only pixels and the video clock change between inference samples.
        self.last_timestamp = stamp
        self.canvas.image = image
        self.canvas.caption = f"F {index:04d}    /    AI {self.last['frame']:04d}"
        self.canvas.update()
        if int(self.last["at"]) != int(stamp):
            self.counter.setText(timecode(stamp))
        if self.last["total"]:
            self.bar(index/max(1, self.last["total"]-1))

    def on_frame(self, data, image):
        self.present(data,image)
        self.status(tr("متوقف مؤقتًا") if self.session.paused else
                    tr("تحليل ملف") if self.kind=="file" else tr("بث مباشر"),
                    GOLD if self.session.paused else LIME)
        self.events(data["events"])
        if not self.play.isEnabled() or data["events"]:
            self.controls()

    def bar(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(int(max(0,min(1,value))*1000))
        self.slider.blockSignals(False)

    def present(self, data, image):
        self.last = data
        self.last_timestamp = data["at"]
        w,h = data["shape"]
        tag = ("SADEEM   /   "+self.version.currentText() if self.module=="sadeem" else "ATHAR   /   A02" if self.module=="athar" else "YAMM   /   Y11")
        frame_id = data["frame"]
        caption = (f"F {frame_id:04d}    /    AI {frame_id:04d}" if self.runtime.player else
                   f"{w} x {h}    /    F {frame_id:04d}")
        self.canvas.display(image, data["boxes"], tag, caption)
        self.counter.setText(timecode(data["at"]))
        if self.archived:
            self.bar(self.position/max(1,len(self.frames)-1))
            self.duration.setText(timecode(self.frames[-1][0]["at"]))
            self.footer_text.setText(f"ARCHIVE    /    {self.position+1:02d}   —   {len(self.frames):02d}")
        else:
            frame, total = data["frame"], data["total"]
            self.bar(frame/max(1,total-1) if total else 0)
            self.duration.setText("LIVE" if self.kind!="file" else timecode(data.get("duration")))
            fps = self.runtime.player.display_fps if self.runtime.player else 0
            speed = f"    /    {fps:.1f} FPS" if fps else ""
            self.footer_text.setText(f"{self.device}{speed}    /    AI {data['elapsed']*1000:.0f} ms    /    {w} × {h}")
        self.nbox.setText(str(len(data["boxes"])))
        self.box_table.clear()
        if not data["boxes"]:
            self.box_table.addItem(tr("لا توجد مربعات في هذه اللقطة"))
        for i,row in enumerate(data["boxes"]):
            self.box_table.addItem(f"{description(row)}   {percent(row['score'])}")
            self.box_table.item(i).setData(Qt.UserRole, row)
            self.box_table.item(i).setToolTip(description(row))

    def events(self, events):
        for event in events:
            self.records.append(event)
            if event["event"] == "review_requested":
                self.count += 1
                if not self.archived:
                    self.pending += 1
                    self.review_highlight(True)
                self.review_count.setText(str(self.count))
                self.event_at.setText(timecode(event["time_s"]))
                self.event_text(event)
                if not self.archived and self.sound.isChecked():
                    self.alarm.play(event["score"])
        if len(self.records) > 2000:
            self.records = self.records[-2000:]
        self.ack.setEnabled(bool(self.pending))
        self.ack.setVisible(bool(self.pending))

    def event_text(self, event):
        if event["event"] == "acknowledged":
            self.last_event.setText(tr("طلبات تمت مراجعتها محليًا") + f"  ·  {event['count']}")
            return
        name = NAMES.get(event["label"], tr("إشارة"))
        what = tr("دخان خفيف") if event.get("route")=="light_motion" else name
        prefix = tr("طلب مسجّل") if self.archived else tr("طلب مراجعة")
        score = tr("درجة النموذج")
        self.last_event.setText(f"{prefix}  ·  {what}   —   {score} {percent(event['score'])}")

    def mark_reviewed(self):
        if not self.pending:
            return
        self.records.append(dict(event="acknowledged",time_s=self.last_timestamp,count=self.pending))
        self.records = self.records[-2000:]
        self.event_text(self.records[-1])
        self.pending = 0
        self.review_highlight(False)
        self.controls()

    def present_sample(self, i):
        self.position = i
        self.records.clear()
        self.count = self.pending = 0
        self.reset_log()
        self.present(*self.frames[i])
        for obj,_ in self.frames[:i+1]:
            self.events(obj["events"])

    def scrub(self, value):
        if self.archived:
            self.present_sample(round(value/1000*(len(self.frames)-1)))

    def advance_preview(self):
        if self.position+1 < len(self.frames):
            self.present_sample(self.position+1)
        if self.position+1 >= len(self.frames):
            self.pause_preview()

    def pause_preview(self):
        if self.preview_timer.isActive():
            self.preview_timer.stop()
            self.controls()

    def pause_or_play(self):
        if self.archived:
            if self.preview_timer.isActive():
                self.pause_preview()
            else:
                if self.position == len(self.frames)-1:
                    self.present_sample(0)
                self.preview_timer.start(max(1,round(1000*(self.frames[1][0]["at"]-self.frames[0][0]["at"])/self.speed.currentData())))
        elif self.session and self.kind == "file" and self.last:
            self.session.pause(not self.session.paused)
            self.status(tr("متوقف مؤقتًا") if self.session.paused else tr("تحليل ملف"),
                        GOLD if self.session.paused else LIME)
        self.controls()

    def stop(self):
        if self.session:
            self.stop_btn.setEnabled(False)
            self.status(tr("إيقاف"),GOLD)
            self.session.stop()

    def fail(self, code):
        msg = ERRORS.get(code, ERRORS["analysis"])
        self.status(tr("تعذّر التشغيل"),DANGER)
        self.canvas.empty(msg,True)
        self.info(msg,DANGER)
        self.footer_text.setText("ZIMAM    /    "+code.upper())
        self.nbox.setText("—")
        self.box_table.clear()
        self.box_table.addItem(tr("لا توجد صورة متاحة"))
        self.last = None
        self.records.append(dict(event="error",code=code,time_s=self.last_timestamp))
        self.records = self.records[-2000:]
        self.controls()

    def on_done(self, status, events):
        self.session = None
        self.events(events)
        if status=="done":
            self.status(tr("اكتمل التحليل"))
            self.bar(1)
            self.info(tr("انتهى التسجيل. يظهر رقم إطار العرض بجانب رقم آخر إطار حلّله النموذج."))
        elif status=="stopped":
            self.status(tr("متوقف"),SAGE)
            if self.last is None or self.kind != "file":
                self.canvas.empty(tr("توقف العرض. يمكنك إعادة التشغيل أو تغيير المصدر."))
                self.last = None
                self.box_table.clear()
                self.nbox.setText("—")
                self.footer_text.setText("ZIMAM    /    STOP")
            self.info(tr("تم إيقاف التحليل. تبقى الطلبات في السجل حتى بدء جلسة جديدة."))
        else:
            self.fail(status)
        self.controls()

    def resizeEvent(self, e):
        self.adjust_columns()
        super().resizeEvent(e)

    def adjust_columns(self):
        if hasattr(self,"sidebar"):
            self.clock.setVisible(self.width()>=1210)
            self.fleet_btn.setText(tr("الخريطة والأسطول") if self.width()>=1070 else "")
            if hasattr(self,"fleet_panel"):
                self.fleet_panel.setFixedWidth(min(550,max(350,int(self.width()*.377))))
            compact = self.height() < 765
            self.sidebar.setFixedWidth((288 if i18n.language==0 else 305) if self.width()<1160 else 320 if self.width()<1370 else 340)
            short = self.height() < 686
            self.side_layout.setContentsMargins(*((13,7,13,7) if short else (15,13,15,12)))
            self.box_table.itemDelegate().compact = short
            self.box_table.doItemsLayout()
            self.side_layout.setSpacing(6 if short else 9 if compact else 12)
            self.main_column.setSpacing(8 if compact else 13)
            self.body.setSpacing(10 if compact else 15)

    def expand(self):
        self.zoom = not self.zoom
        self.sidebar.setVisible(not self.zoom and not self.fleet_btn.isChecked())
        self.fleet_panel.setVisible(not self.zoom and self.fleet_btn.isChecked())
        for w in [self.header,self.log_box,self.footer]:
            w.setVisible(not self.zoom)
        if self.zoom:
            self.original_state = self.windowState()
            self.showFullScreen()
        else:
            self.setWindowState(self.original_state)

    def restore(self):
        if self.zoom:
            self.expand()
        elif self.fleet_btn.isChecked():
            if self.fleet_panel.deck.currentIndex():self.fleet_panel.cancel()
            else:self.show_fleet(False)

    def closeEvent(self, event):
        self.preview_timer.stop()
        self.fleet_panel.shutdown()
        self.runtime.shutdown()
        self.session = None
        event.accept()

    def save_bytes(self, path, data):
        file = QSaveFile(path)
        if not file.open(QIODevice.WriteOnly) or file.write(data)!=len(data) or not file.commit():
            file.cancelWriting()
            self.info(ERRORS["disk"], DANGER)
            return
        self.info(tr("تم الحفظ في ")+str(path), LIME)

    def snapshot(self):
        if not self.last:
            return
        self.pause_preview()
        from PyQt5.QtCore import QByteArray, QBuffer
        picture = self.canvas.grab()
        file,_ = QFileDialog.getSaveFileName(self,tr("حفظ لقطة"),
            f"ZIMAM-{self.module}-{datetime.now():%Y%m%d-%H%M%S}.png","PNG (*.png)")
        if not file:
            return
        data = QByteArray()
        buf = QBuffer(data)
        buf.open(QIODevice.WriteOnly)
        if not picture.save(buf,"PNG"):
            self.info(ERRORS["disk"],DANGER)
            return
        self.save_bytes(file,data)

    def history(self):
        self.pause_preview()
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("سجل المراجعة   /   ZIMAM"))
        dialog.resize(820,495)
        col = layout(dialog,True,12,16)
        kind = tr("معاينة مسجّلة") if self.archived else tr("جلسة التحليل")
        col.addWidget(label(f"{kind}   /   {self.module.upper()}   {self.model_version()}",LIME,18,True))
        col.addWidget(label(tr("لقطة من آخر 2000 حدث حتى فتح السجل. التصدير محلي دون عناوين البث."),SAGE,13))
        data = list(reversed(self.records))
        names = {"incident_update":tr("تحديث الحادثة"),"review_requested":tr("طلب مراجعة"),"evidence_lost":tr("انقطع التتبّع"),
                 "source_gap":tr("فجوة زمنية"),"source_ended":tr("نهاية التسجيل"),
                 "source_error":tr("خطأ في المصدر"),"acknowledged":tr("تمّت المراجعة"),"error":tr("خطأ تشغيل")}
        table = QTableWidget(len(data),4)
        table.verticalHeader().setDefaultSectionSize(38)
        table.setHorizontalHeaderLabels([tr("الدرجة"),tr("الوصف"),tr("الحدث"),tr("زمن المصدر")])
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for i,event in enumerate(data):
            typ = event["event"]
            title_text = tr("دخان خفيف") if event.get("route")=="light_motion" else NAMES.get(event.get("label"),"—")
            if "incident_id" in event:
                title_text += "   /   "+event["incident_id"]
            if "track_id" in event and self.module in ("yamm","athar"):
                title_text += f"  #{event['track_id']}"
            if typ=="error":
                title_text = ERRORS.get(event["code"],"—")
            if typ=="acknowledged":
                title_text = str(event["count"])
            for j,text in enumerate((f"{event['score']:.0%}" if "score" in event else "—",
                                     title_text, names.get(typ,typ),timecode(event.get("time_s")))):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                cell.setToolTip(text)
                if typ == "review_requested":
                    cell.setForeground(QColor(GOLD))
                table.setItem(i,j,cell)
        col.addWidget(table)
        if not data:
            col.addWidget(label(tr("لم تُسجّل أي أحداث في هذه الجلسة."),SAGE,14))
        row = layout()
        close = button("x",tr(" إغلاق"),style="normal")
        close.clicked.connect(dialog.accept)
        row.addWidget(close)
        row.addStretch()
        download = button("save",tr(" تصدير السجل"),style="normal",color=LIME)
        download.setEnabled(bool(data))
        def export():
            file,_ = QFileDialog.getSaveFileName(dialog,tr("تصدير سجل الجلسة"),
                          f"ZIMAM-{self.module}-{datetime.now():%Y%m%d-%H%M%S}.json","JSON (*.json)")
            if file:
                record = dict(module=self.module, version=self.model_version(), archived=self.archived, events=data[::-1])
                self.save_bytes(file,json.dumps(record,ensure_ascii=False,indent=2).encode("utf-8"))
                dialog.accept()
        download.clicked.connect(export)
        row.addWidget(download)
        col.addLayout(row)
        dialog.exec_()

    def show_fleet(self, checked=None):
        if self.zoom:self.expand()
        if checked is None:checked=self.fleet_panel.isHidden()
        self.fleet_btn.setChecked(checked)
        self.sidebar.setVisible(not checked)
        self.fleet_panel.setVisible(checked)
        if checked:
            self.fleet_panel.refresh()
            self.fleet_panel.query.setFocus()
        self.adjust_columns()

    def unlink_feed(self,*_):
        if self.feed_unit is not None:
            self.feed_unit=None
            self.set_source_label()

def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling,True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps,True)
    i18n.restore()
    app = QApplication(sys.argv)
    app.setApplicationName("ZIMAM")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window(initial_module="athar")
    if len(sys.argv)>1:
        window.accept_file(sys.argv[1])
    window.show()
    window.prepare()
    return app.exec_()
