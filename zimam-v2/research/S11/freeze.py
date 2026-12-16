from pathlib import Path
from shutil import copyfile
from zimam_v2.sadeem_s10 import verify_finished
from zimam_v2.sadeem_compare import read,sha,write
p=Path('.local/sadeem/S11')
old=p.parent/'S10'
print(verify_finished(old),flush=True)
snap=read(old/'previous.json')
for f in old.rglob('*'):
 if f.is_file():snap[f.as_posix()]=sha(f)
write(p/'previous.json',snap)
checks=read(old/'backup-hashes.json')
for name in ['detector.pt','fusion.npz','dino/model.safetensors','plumes.pt','masks.pt','mist.pt','context.npz']:
 checks['S10/'+name]=sha(old/'selected'/name)
for name,exp in checks.items():
 src=old/'selected'/name[4:] if name.startswith('S10/') else old/'backups'/name
 dst=p/'backups'/name
 dst.parent.mkdir(parents=True,exist_ok=True)
 copyfile(src,dst)
 assert sha(dst)==exp
write(p/'backup-hashes.json',checks)
print(len(snap),len(checks))


from shutil import copytree
copytree(p/'backups/S10',p/'selected')
for d in ['zimam_v2','tests']:
 copytree(d,p/'source-S10'/d,ignore=__import__('shutil').ignore_patterns('__pycache__'))
print('S10 bundle and previous source saved')
