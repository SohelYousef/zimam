"""Shared file locations, input validation and compact display records."""
from pathlib import Path
from .i18n import Translated
from urllib.parse import urlsplit
import json
import math
import hashlib

BASE = Path(__file__).resolve().parents[2]
LEGACY = BASE.parent / "zimam"
S12 = BASE / ".local/sadeem/S12"
CACHE = BASE / ".local/viewer"
EXAMPLES = {"athar": BASE / ".local/athar/exercise.mp4", "sadeem": S12 / "media/PALE12.mp4", "yamm": BASE.parent / "shark.mp4"}
MEDIA = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
NAMES = {
    "SAR person": "شخص محتمل", "SAR animal": "حيوان محتمل",
    "smoke": "دخان", "steam": "بخار", "dust": "غبار", "fog": "ضباب", "flame": "لهب",
    "cloud": "غيوم", "Person drowning": "اشتباه غرق", "Boat": "قارب",
    "Person in water": "شخص في الماء", "Person out of water": "شخص خارج الماء",
    "Fire-Smoke": "مؤشر حريق",
    "Repeated reach": "رفع ذراع متكرر", "Low movement": "حركة محدودة",
}
ERRORS = {
    "source": "اختر ملف فيديو محليًا صالحًا، أو اسحب الملف إلى الشاشة.",
    "camera": "أدخل رقم الكاميرا، مثل 0 أو 1.",
    "stream": "تحقق من عنوان بث RTSP واسم المضيف ورقم المنفذ.",
    "empty": "لا يوجد بث محفوظ لهذه الوحدة. أدخل عنوان البث يدويًا.",
    "open": "تعذّر فتح المصدر. تحقق من الملف أو اتصال الكاميرا وأذونات استخدامها.",
    "broken": "تعذّرت قراءة الفيديو كاملًا. تحقق من سلامة الملف وترميزه.",
    "lost": "انقطعت الصورة. تحقق من المصدر وأعد الاتصال.",
    "fps": "توقيت الفيديو غير صالح للتحليل. استخدم تسجيلًا بمعدل إطارات ثابت.",
    "weights": "ملفات النموذج ناقصة أو لم تتطابق بصمتها. راجع حزمة النموذج المحلية.",
    "packages": "مكتبات التحليل غير مكتملة. راجع ملف متطلبات الواجهة.",
    "gpu": "تعذّر تشغيل المعالجة الرسومية. اختر CPU ثم أعد المحاولة.",
    "memory": "الذاكرة غير كافية. أغلق التطبيقات الثقيلة وأعد المحاولة.",
    "timeout": "توقفت الاستجابة. تحقق من المصدر والموارد ثم أعد المحاولة.",
    "analysis": "توقفت المعالجة. تحقق من الملفات والتبعيات وجرّب المعالج CPU.",
    "format": "وصلت بيانات عرض غير صالحة. أوقفنا الجلسة لتجنّب عرض نتائج خاطئة.",
    "disk": "تعذّر حفظ الملف. تحقق من المساحة المتاحة وأذونات المجلد.",
    "viewer": "تعذّر بدء عملية التحليل. تحقق من تثبيت بايثون ومتطلبات العرض.",
}


NAMES = Translated(NAMES)
ERRORS = Translated(ERRORS)


class Problem(Exception):
    """Only these public codes may cross the worker boundary."""


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def source(kind, raw):
    if not isinstance(raw, str) or len(raw)>32767 or any(not c.isprintable() for c in raw):
        raise Problem({"rtsp":"stream", "camera":"camera"}.get(kind, "source"))
    raw = raw.strip()
    if kind == "file":
        p = Path(raw.strip('"'))
        try:
            if (str(p).startswith(("\\\\", "//")) or ":" in str(p)[len(p.drive):]
                    or p.suffix.lower() not in MEDIA or not p.is_file() or not p.stat().st_size):
                raise Problem("source")
            local = p.resolve(strict=True)
            if str(local).startswith(("\\\\", "//")) or local.suffix.lower() not in MEDIA:
                raise Problem("source")
            return str(local)
        except (OSError, ValueError):
            raise Problem("source") from None
    if kind == "camera":
        if not raw.isdecimal() or len(raw) > 3 or int(raw) > 255:
            raise Problem("camera")
        return int(raw)
    if kind == "rtsp":
        try:
            url = urlsplit(raw)
            if (len(raw)>2048 or "\\" in raw or url.fragment or url.netloc.count("@")>1
                    or "%" in (url.hostname or "") or url.netloc.endswith(":")
                    or url.scheme not in ("rtsp", "rtsps") or not url.hostname or url.port == 0
                    or any(s.isspace() or not s.isprintable() for s in raw)):
                raise Problem("stream")
        except ValueError:
            raise Problem("stream") from None
        return raw
    raise Problem("source")


def fleet(path=LEGACY / "zimam_fleet_config.json"):
    try:
        if path.stat().st_size > 1_000_000:
            return []
        table = json.loads(path.read_bytes())
        if not isinstance(table, dict):
            raise ValueError()
        result = []
        for n in range(1, 51):
            row = table.get(str(n), {})
            if not isinstance(row, dict):
                raise ValueError()
            feed = str(row.get("rtsp") if row.get("rtsp") is not None else "").strip()
            result.append((str(row.get("name") or f"D-{n:02}")[:40], feed))
        return result
    except (OSError, UnicodeError, ValueError, RecursionError):
        return []


def timecode(t):
    if t is None or not math.isfinite(t) or t < 0:
        return "--:--"
    h, rest = divmod(int(t), 3600)
    return (f"{h:02d}:" if h else "") + f"{rest // 60:02d}:{rest % 60:02d}"


def overlay(primary, secondary, tracked):
    # Raw smoke and smoke_tracks must never both be rendered.
    return list(tracked) + [d for stream in (primary, secondary)
                            for d in stream if d["label"] != "smoke"]


def check_row(row):
    if not isinstance(row, dict):
        raise ValueError("Invalid detection")
    score = row["score"]
    x, y, r, b = row["box_xyxy"]
    if (row["label"] not in NAMES or not (0 <= score <= 1 and
            0 <= x < r <= 1 and 0 <= y < b <= 1)):
        raise ValueError("Invalid detection")
    return row


def check_events(events):
    if not isinstance(events, list):
        raise ValueError("Invalid event list")
    for event in events:
        if (not isinstance(event, dict) or event["event"] not in
                ("review_requested", "incident_update", "source_gap", "evidence_lost", "source_ended", "source_error")
                or not math.isfinite(event["time_s"]) or event["time_s"] < 0
                or not 0 <= event["score"] <= 1 or event["label"] not in NAMES):
            raise ValueError("Invalid event")
    return compact(events)


def check_sample(sample):
    if not isinstance(sample, dict):
        raise ValueError("Invalid sample")
    width, height = sample["shape"]
    if (not all(isinstance(n, int) and n > 0 for n in (width, height))
            or not isinstance(sample["frame"], int) or sample["frame"] < 0
            or not math.isfinite(sample["at"]) or sample["at"] < 0
            or not isinstance(sample["boxes"], list)):
        raise ValueError("Invalid metadata")
    for row in sample["boxes"]:
        check_row(row)
    sample["events"] = check_events(sample["events"])
    return sample


def compact(events):
    # Don't include paths, addresses or connection details in the exported log.
    keys = ("event", "case_id", "label", "score", "time_s", "box_xyxy", "route",
            "track_id", "incident_id", "first_seen_s", "last_seen_s")
    return [{k: e[k] for k in keys if k in e} for e in events]
