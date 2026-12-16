from pathlib import Path
from shutil import copyfile
from zimam_v2.sadeem_s09 import verify_finished
from zimam_v2.sadeem_compare import read,sha,write
p=Path('.local/sadeem/S10')
old=p.parent/'S09'
print(verify_finished(old),flush=True)
snap=read(old/'previous.json')
for f in old.rglob('*'):
 if f.is_file():snap[f.as_posix()]=sha(f)
write(p/'previous.json',snap)
checks=read(old/'backup-hashes.json')
for name in ['detector.pt','fusion.npz','dino/model.safetensors','plumes.pt','masks.pt']:
 checks['S09/'+name]=sha(old/'selected'/name)
for name,exp in checks.items():
 src=old/'selected'/name[4:] if name.startswith('S09/') else old/'backups'/name
 dst=p/'backups'/name
 dst.parent.mkdir(parents=True,exist_ok=True)
 copyfile(src,dst)
 assert sha(dst)==exp
write(p/'backup-hashes.json',checks)
print(len(snap),len(checks))
