from pathlib import Path
import shutil
from zimam_v2.sadeem_s11 import verify_finished
from zimam_v2.sadeem_compare import read,sha,write
p=Path('.local/sadeem/S12')
old=p.parent/'S11'
for d in ['zimam_v2','tests']:
 shutil.copytree(d,p/'source-S11'/d,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(old/'selected',p/'selected')
print('Source + selected S11 snapshot saved',flush=True)
print(verify_finished(old),flush=True)
snap=read(old/'previous.json')
for parent in [old,p/'source-S11']:
 for f in parent.rglob('*'):
  if f.is_file():snap[f.as_posix()]=sha(f)
write(p/'previous.json',snap)
checks={str(old/'backups'/name):v for name,v in read(old/'backup-hashes.json').items()}
for f in (old/'selected').rglob('*'):
 if f.is_file():
  file=p/'selected'/f.relative_to(old/'selected')
  assert sha(file)==sha(f)
  checks[str(file)]=sha(file)
write(p/'backup-hashes.json',checks)
print(len(snap),len(checks),shutil.disk_usage('.').free)
