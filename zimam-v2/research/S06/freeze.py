from pathlib import Path
import shutil
from zimam_v2.sadeem_s05 import verify_finished,PREVIOUS
from zimam_v2.sadeem_scene import S05_SHA,SCENE_SHA
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S06')
prev=p.parent/'S05'
print(verify_finished(prev),flush=True)
snap=read(prev/'previous.json')
for f in prev.rglob('*'):
 if f.is_file():snap[f.as_posix()]=sha(f)
write(p/'previous.json',snap)
(p/'backups').mkdir()
for key,digest in {**PREVIOUS,'S05':S05_SHA,'S05-scene':SCENE_SHA}.items():
 f=prev/'backups'/(key+'.pt') if key in PREVIOUS else (prev/'finetune/weights/best.pt' if key=='S05' else prev/'scene/classes.pt')
 dest=p/'backups'/(key+'.pt')
 shutil.copyfile(f,dest)
 assert sha(f)==sha(dest)==digest
print(len(snap),'prior files, 6 weights')
