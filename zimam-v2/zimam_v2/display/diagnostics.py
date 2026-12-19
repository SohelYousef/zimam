"""Offline desktop self-test. Plays only the three bundled recordings. No sound or camera."""
import json,sys,time,statistics,traceback
from pathlib import Path
start=time.perf_counter()
out=Path(__file__).resolve().parents[4]/"diagnostics.json"
result={"version":"2.2.0-A02","state":"starting","runs":[]}
def save():
    out.write_text(json.dumps(result,indent=2),"utf8")
def elapsed():
    return round(time.perf_counter()-start,3)
def fatal(typ,why,tb):
    result.update(state="failed",error=str(why),trace=traceback.format_tb(tb))
    save()
    sys.exit(1)
sys.excepthook=fatal
save()

from . import window,i18n
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QFontDatabase
app=window.QApplication([])
for font in ("segoeui.ttf","segoeuib.ttf","consola.ttf","consolab.ttf","msyh.ttc"):
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+font)
app.setStyle("Fusion")
app.setStyleSheet(window.STYLE)
w=window.Window(initial_module="yamm")
w.resize(1120,680)
w.sound.setChecked(False)
w.show()
app.processEvents()
result.update(window_s=elapsed(),state="warming",water_preview=w.archived)
save()
plans=[("athar",1),("sadeem",1),("yamm",1),("athar",1)]
costs=[]
def begin():
    if not plans:
        result.update(state="passed",total_s=elapsed())
        save()
        w.close()
        app.exit(0)
        return
    module,speed=plans.pop(0)
    w.pick_module(module)
    w.reset_example()
    assert w.archived
    assert w.model_version()=={"yamm":"Y11","sadeem":"S13","athar":"A02"}[module]
    w.speed.setCurrentIndex(w.speed.findData(speed))
    result['runs'].append(dict(module=module,speed=speed,model=w.model_version(),
                               start=elapsed(),frames=0,samples=0,pid=int(w.runtime.proc.processId())))
    costs.clear()
    result.update(state="playing")
    save()
    w.run()

def frame(obj,pixmap):
    r=result['runs'][-1]
    if not r["frames"]:
        r.update(first_s=round(elapsed()-r['start'],3),device=w.device)
        save()
    r["frames"]+=1
    r["samples"]+=1
    costs.append(1000*obj['elapsed'])
    if r['samples']%120==0:
        save()
    if r['module']=="athar":
        r['person_samples']=r.get('person_samples',0)+int(any(d["label"]=="SAR person" for d in obj['boxes']))
    if len(result["runs"])==3 and obj["at"]>=4:
        w.stop()
def picture(*args):
    result["runs"][-1]["frames"]+=1

def done(status,events):
    r=result["runs"][-1]
    r.update(status=status,seconds=round(elapsed()-r["start"],3),requests=w.count,
             median_step_ms=round(statistics.median(costs),2) if costs else None)
    save()
    assert r['pid']==result['runs'][0]['pid'] and r['samples']>=2
    if len(result['runs'])==1:
        assert r['frames']==180 and r['samples']==36
    assert status==('stopped' if len(result['runs'])==3 else 'done')
    QTimer.singleShot(200,begin)
def ready(devices,errors):
    result.update(ready_s=elapsed(),devices=devices,errors=errors)
    save()
    assert not errors and len(devices)==3
    QTimer.singleShot(50,begin)
def timeout():
    result.update(state="timeout")
    save()
    w.close()
    app.exit(1)
w.runtime.frame.connect(frame)
w.runtime.picture.connect(picture)
w.runtime.prepared.connect(ready)
w.runtime.done.connect(done)
QTimer.singleShot(220000,timeout)
w.prepare()
sys.exit(app.exec_())
