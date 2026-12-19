"""One side panel for the fleet, map and source selection. No nested event loop."""
from pathlib import Path
import time
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QWidget, QLineEdit, QListWidget, QStackedWidget,
    QSpinBox, QSizePolicy, QScrollArea, QFileDialog)
from .skin import label, layout, pane, button, LIME, SAGE, MUTED, AQUA, BRIGHT, GOLD, DARK, DANGER
from .i18n import tr
from .common import LEGACY, Problem
from .chart import Chart, location
from .telemetry import Receiver, unit, settings_path, load_config, write_config, address, endpoint

STATUS={"waiting":"بانتظار البيانات","stale":"بيانات قديمة","gps":"بانتظار الموقع",
        "live":"متصل","off":"غير متصل","error":"تعذّر الاتصال"}

class FleetPanel(QWidget):
    def __init__(self,window,path=None):
        super().__init__(window)
        self.owner=window
        self.setObjectName("fleetPanel")
        self.setStyleSheet("#fleetPanel QPushButton{font-size:13px;padding:1px 5px;min-height:29px;}"
                           "#fleetPanel QListWidget::item{padding:5px 7px;font-size:13px;}"
                           "#fleetPanel QListWidget::item:selected{background:#324a3e;border-left:3px solid #68e5c1;}")
        self.links={}
        self.failed=set()
        self.n=1
        self.file=path or settings_path()
        self.units={n:unit(n) for n in range(1,51)}
        self.load_error=False
        fallback=LEGACY/"zimam_fleet_config.json"
        initial=self.file if self.file.exists() else fallback
        if initial.is_file():
            try:self.units=load_config(initial)
            except (OSError,ValueError,RecursionError):self.load_error=True
        base=layout(self,True,8)
        chart=pane()
        col=layout(chart,True,6,9)
        top=layout(gap=5)
        self.counter=label("",AQUA,13,True,True,Qt.AlignLeft)
        top.addWidget(self.counter,1)
        self.street=button("map",tr("شوارع"),tr("يرسل نطاق الخريطة الظاهر إلى OpenStreetMap عند التفعيل"))
        self.street.setCheckable(True)
        top.addWidget(self.street)
        self.chart=Chart()
        self.street.toggled.connect(self.chart.toggle)
        self.chart.picked.connect(self.from_map)
        for text,tip,fn in [("−","تصغير",lambda:self.chart.zoom(-1)),("+","تكبير",lambda:self.chart.zoom(1))]:
            w=button("",text,tr(tip),style="normal")
            w.setFixedWidth(31)
            w.clicked.connect(fn)
            top.addWidget(w)
        focus=button("fleet",tip=tr("توسيط على الدرون"),style="normal",color=AQUA)
        focus.clicked.connect(self.chart.focus)
        top.addWidget(focus)
        col.addLayout(top)
        col.addWidget(self.chart,1)
        self.readout=label("",BRIGHT,13,True,True,Qt.AlignCenter)
        self.readout.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
        col.addWidget(self.readout)
        base.addWidget(chart,5)
        self.deck=QStackedWidget()
        self.deck.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        self.deck.setMinimumHeight(207)
        self.deck.addWidget(self.list_page())
        self.deck.addWidget(self.editor())
        base.addWidget(self.deck,4)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)
        self.list.setCurrentRow(0)
        self.refresh()
        if self.load_error:self.tell("تعذّرت قراءة الإعدادات",DANGER)

    def list_page(self):
        frame=pane()
        col=layout(frame,True,5,9)
        row=layout(gap=5)
        self.query=QLineEdit()
        self.query.setPlaceholderText(tr("البحث باسم الوحدة"))
        self.query.setClearButtonEnabled(True)
        row.addWidget(self.query,1)
        self.open_file=button("folder",tip=tr("فتح ملف الأسطول"),style="normal")
        self.open_file.clicked.connect(self.open_config)
        self.export_file=button("save",tip=tr("تصدير إعدادات الأسطول"),style="normal")
        self.export_file.clicked.connect(self.export_config)
        row.addWidget(self.open_file)
        row.addWidget(self.export_file)
        col.addLayout(row)
        self.list=QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setMinimumHeight(45)
        for n in self.units:self.list.addItem("")
        self.list.currentRowChanged.connect(self.select)
        self.query.textChanged.connect(self.search)
        col.addWidget(self.list,1)
        self.note=label("",SAGE,13,False,False,Qt.AlignCenter)
        self.note.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
        col.addWidget(self.note)
        row=layout(gap=5)
        self.edit=button("gear",tip=tr("تعديل الوحدة"),style="normal",color=LIME)
        self.edit.clicked.connect(self.edit_unit)
        self.listen=button("link",tr("اتصال"),style="normal",color=AQUA)
        self.listen.clicked.connect(self.toggle)
        self.use=button("monitor",tr("اختيار المصدر"),style="primary",color=DARK)
        self.use.clicked.connect(self.apply_feed)
        row.addWidget(self.edit)
        row.addWidget(self.listen,1)
        row.addWidget(self.use,1)
        col.addLayout(row)
        return frame

    def editor(self):
        panel=pane()
        col=layout(panel,True,6,10)
        self.name=QLineEdit();self.name.setMaxLength(40)
        self.name.setPlaceholderText(tr("اسم الوحدة"))
        self.link=QLineEdit();self.link.setPlaceholderText("udpin:127.0.0.1:14550  /  COM3")
        self.link.setMaxLength(260)
        self.feed=QLineEdit();self.feed.setPlaceholderText("RTSP / USB 0–255")
        self.feed.setEchoMode(QLineEdit.Password)
        self.feed.setMaxLength(2048)
        self.baud=QSpinBox();self.baud.setRange(300,4000000)
        self.baud.setPrefix("Baud ")
        for text,field in [("اسم الوحدة",self.name),("MAVLink",self.link),("RTSP / USB",self.feed)]:
            row=layout(gap=6)
            row.addWidget(label(tr(text),SAGE,13,True))
            row.addWidget(field,1)
            col.addLayout(row)
        col.addWidget(self.baud)
        self.warning=label(tr("يحمي Windows روابط البث محلياً. تُستبعد من التصدير."),GOLD,12)
        self.warning.setWordWrap(True)
        col.addWidget(self.warning)
        row=layout()
        cancel=button("x",tr("إلغاء"),style="normal")
        cancel.clicked.connect(self.cancel)
        save=button("tick",tr("حفظ"),style="primary",color=DARK)
        save.clicked.connect(self.commit)
        row.addWidget(cancel)
        row.addWidget(save)
        col.addLayout(row)
        col.addStretch()
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        return scroll

    def tell(self,key,color=SAGE):
        self.note.setText(tr(key));self.note.setToolTip(tr(key))
        self.note.setStyleSheet(f"font-size:13px;color:{color}")

    def search(self,text):
        found=[]
        for i,row in self.units.items():
            ok=text.strip().casefold() in (str(i).zfill(2)+" "+row["name"]).casefold()
            self.list.item(i-1).setHidden(not ok)
            if ok:found.append(i)
        if self.n not in found:
            self.list.setCurrentRow(found[0]-1 if found else -1)
        self.refresh()

    def from_map(self,n):
        if self.deck.currentIndex():return
        self.query.clear()
        self.list.setCurrentRow(n-1)
        self.chart.focus()

    def select(self,index):
        self.n=index+1
        if self.n:
            self.tell("مصدر محفوظ" if self.units[self.n]["rtsp"] else "دون مصدر")
        else:self.tell("لا توجد نتائج")
        self.chart.follow=True
        self.refresh()

    def refresh(self):
        now=time.monotonic()
        states={k:v.state for k,v in self.links.items()}
        count=0
        for n,unitdata in self.units.items():
            r=self.list.item(n-1)
            status=states[n].status(now) if n in states else "error" if n in self.failed else "off"
            if status in ("gps","live"):count+=1
            color=AQUA if status=="live" else GOLD if status in ("gps","waiting","stale") else DANGER if status=="error" else MUTED
            stream="   •   "+tr("بث") if unitdata["rtsp"] else ""
            title=f"{n:02}    {unitdata['name']}    /    {tr(STATUS[status])}{stream}"
            if title!=r.text():
                r.setText(title);r.setToolTip(title)
                r.setForeground(QColor(color))
        self.counter.setText(f"\u200e{count:02} / 50\u200e   "+tr("متصل"))
        busy=self.owner.session is not None
        self.open_file.setEnabled(not self.links and not busy)
        self.edit.setEnabled(bool(self.n) and self.n not in states and not busy)
        self.listen.setEnabled(bool(self.n))
        self.listen.setText(tr("قطع الاتصال" if self.n in states else "اتصال"))
        self.use.setEnabled(not busy and bool(self.n) and bool(self.units[self.n]["rtsp"]))
        if busy:self.use.setToolTip(tr("أوقف الجلسة الحالية قبل تغيير المصدر."))
        else:self.use.setToolTip(tr("اختيار بث من وحدات زمام"))
        self.chart.sync(self.units,states,self.n,self.owner.feed_unit if self.owner.pending else None)
        st=states.get(self.n)
        msg=tr("اختر وحدة للاتصال")
        if st:
            status=st.status(now)
            batt=f"{st.battery}%" if st.battery is not None and now-st.powered<=6 else "—"
            pos="  ".join(f"{z:.5f}" for z in st.position) if st.position and status=="live" else tr(STATUS[status])
            alt=f"{st.altitude:.0f} m" if status=="live" else "—"
            msg=f"{pos}  /  {alt}  /  {batt}"
        elif self.n in self.failed:msg=tr("تعذّر الاتصال")
        self.readout.setText(msg)
        self.readout.setToolTip(msg)
        self.owner.fleet_btn.setText(tr("الخريطة والأسطول")+(f"  {count}" if count else ""))

    def edit_unit(self):
        if not self.n or self.n in self.links:return
        x=self.units[self.n]
        self.name.setText(x["name"]);self.link.setText(x["connection"])
        self.baud.setValue(x["baud"]);self.feed.setText(x["rtsp"])
        self.warning.setText(tr("يحمي Windows روابط البث محلياً. تُستبعد من التصدير."))
        self.deck.setCurrentIndex(1)

    def cancel(self):
        self.feed.clear()
        self.deck.setCurrentIndex(0)
        self.refresh()

    def commit(self):
        try:
            if self.owner.session is not None or not self.n or self.n in self.links:raise ValueError()
            row=dict(name=self.name.text().strip() or unit(self.n)["name"],
                     connection=self.link.text().strip(),rtsp=self.feed.text().strip(),baud=self.baud.value())
            if row["rtsp"]:address(row["rtsp"])
            if row["connection"] and row["connection"]!=self.units[self.n]["connection"]:endpoint(row["connection"])
            if not row["name"].isprintable():raise ValueError()
            table={**self.units,self.n:row}
            write_config(self.file,table)
        except (ValueError,Problem,OSError):
            self.warning.setText(tr("تحقّق من العنوان وإمكانية الحفظ"))
            return
        self.units=table
        if self.owner.feed_unit==self.n:self.owner.unlink_feed()
        self.cancel();self.query.clear()
        self.tell("تم الحفظ",LIME)

    def open_config(self):
        if self.links or self.owner.session:return
        name,_=QFileDialog.getOpenFileName(self,tr("فتح ملف الأسطول"),"","JSON (*.json)")
        if not name:return
        try:units=load_config(Path(name))
        except (ValueError,OSError,RecursionError):
            self.tell("تعذّرت قراءة الإعدادات",DANGER);return
        self.units=units
        self.owner.unlink_feed()
        self.failed.clear();self.query.clear()
        self.list.setCurrentRow(0)
        self.refresh()
        self.tell("تم الاستيراد لهذه الجلسة",LIME)

    def export_config(self):
        name,_=QFileDialog.getSaveFileName(self,tr("يحمي Windows روابط البث محلياً. تُستبعد من التصدير."),"zimam_fleet_config.json","JSON (*.json)")
        if not name:return
        try:
            if Path(name).resolve() == self.file.resolve():
                raise ValueError("Choose a separate export file")
            write_config(Path(name),self.units,export=True)
        except (OSError,ValueError,Problem):self.tell("تحقّق من العنوان وإمكانية الحفظ",DANGER);return
        self.tell("تم الحفظ",LIME)

    def toggle(self):
        n=self.n
        if not n:return
        if n in self.links:
            self.disconnect_unit(n);self.refresh();return
        link=Receiver(self)
        self.links[n]=link
        self.failed.discard(n)
        link.failed.connect(lambda:self.failure(n))
        try:link.start(self.units[n])
        except (ImportError,OSError,ValueError,RuntimeError,OverflowError):
            self.failure(n);return
        self.chart.follow=True
        self.tell("دون مصدر" if not self.units[n]["rtsp"] else "مصدر محفوظ",SAGE)
        self.refresh()

    def failure(self,n):
        self.disconnect_unit(n)
        self.failed.add(n)
        if n==self.n:self.tell("تحقّق من منفذ الاتصال",DANGER)
        self.refresh()

    def disconnect_unit(self,n):
        link=self.links.pop(n,None)
        if link:
            link.close()
            link.deleteLater()
        if n==self.n:self.tell("غير متصل")

    def shutdown(self):
        self.timer.stop()
        self.chart.toggle(False)
        for n in list(self.links):self.disconnect_unit(n)

    def apply_feed(self):
        if not self.n or self.owner.session:return
        row=self.units[self.n]
        try:kind,value=address(row["rtsp"])
        except Problem:
            self.tell("تحقّق من العنوان وإمكانية الحفظ",DANGER);return
        w=self.owner
        w.pick_source(kind)
        if kind=="camera":w.camera.setValue(value)
        else:w.stream.setText(value)
        w.feed_unit=self.n
        w.set_source_label()
        w.show_fleet(False)
        w.info(tr("تم اختيار مصدر الوحدة ")+row["name"]+tr(" دون بدء الاتصال."),LIME)
