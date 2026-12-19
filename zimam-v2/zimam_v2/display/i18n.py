"""Seven local display languages. Model labels and exported event codes stay stable."""
from pathlib import Path

LANGUAGES = ("العربية", "English", "简体中文", "Deutsch", "Français", "Italiano", "Español")
FILE = Path(__file__).resolve().parents[2]/".local/viewer/language.txt"
TABLE = {}
for line in Path(__file__).with_name("strings.txt").read_text("utf-8").splitlines():
    values = tuple(s.replace("¦","|") for s in line.split("|"))
    if len(values) != len(LANGUAGES) or not all(values) or values[0] in TABLE:
        raise ValueError("Invalid translation table")
    TABLE[values[0]] = values

language = 0


def restore():
    global language
    try:
        language = LANGUAGES.index(FILE.read_text("utf8").strip())
    except (OSError,ValueError):
        language = 0


def tr(text):
    if not text:
        return text
    key = text.strip()
    row = TABLE.get(key)
    return text.replace(key, row[language]) if row else text


class Translated(dict):
    def __getitem__(self, key):
        return tr(super().__getitem__(key))

    def get(self, key, default=None):
        return tr(super().get(key, default))


def switch(w, index):
    """Update an open console without losing the source, process or review history."""
    from PyQt5.QtWidgets import QLabel, QAbstractButton, QLineEdit, QWidget
    global language
    if not 0 <= index < len(LANGUAGES) or index == language:
        return
    old, language = language, index
    try:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(LANGUAGES[index],"utf8")
    except OSError:
        pass
    def change(text):
        if not text:
            return text
        for row in TABLE.values():
            if text.strip() == row[old]:
                return text.replace(row[old],row[index])
        return text
    w.setWindowTitle(tr("ZIMAM  •  زمام   |   المراقبة والإنقاذ")+"   2.2.0")
    for widget in w.findChildren(QWidget):
        if isinstance(widget,(QLabel,QAbstractButton)) and widget.text() and widget is not w.filename:
            widget.setText(change(widget.text()))
        if isinstance(widget,QLineEdit):
            widget.setPlaceholderText(change(widget.placeholderText()))
        widget.setToolTip(change(widget.toolTip()))
        widget.setAccessibleName(change(widget.accessibleName()))
    w.device_menu.setItemText(0,tr("تلقائي"))
    w.canvas.message = change(w.canvas.message)
    w.canvas.update()
    w.box_table.viewport().update()
    for i in range(w.box_table.count()):
        item = w.box_table.item(i)
        item.setText(change(item.text()))
    for e in reversed(w.records):
        if e["event"] in ("review_requested","acknowledged"):
            w.event_text(e)
            break
    w.controls()
    w.fleet_panel.refresh()
    w.adjust_columns()
