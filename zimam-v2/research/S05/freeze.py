import hashlib,json,shutil
from pathlib import Path
from zimam_v2.sadeem_data import sha
from zimam_v2.sadeem_four import checkpoints
from zimam_v2.video import S04_SHA
p=Path('.local/sadeem/S05')
prev=p.parent/'S04'
weights=checkpoints(prev,S04_SHA)
(p/'backups').mkdir()
for name,path in weights.items():
 f=p/'backups'/(name+'.pt')
 shutil.copyfile(path,f)
 assert sha(f)==sha(path)
print('Backups checked',list(weights))
before=json.loads((prev/'previous.json').read_bytes())
for f in prev.rglob('*'):
 if f.is_file():before[f.as_posix()]=sha(f)
for f,d in before.items():assert sha(Path(f))==d,f
with (p/'previous.json').open('x') as f:json.dump(before,f,indent=1)
print('Prior files checked',len(before))
