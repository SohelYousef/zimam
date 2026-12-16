from pathlib import Path
import shutil
from zimam_v2.sadeem_s07 import verify_finished,S07_SHA
from zimam_v2.sadeem_patches import PATCH_SHA,DINO_SHA
from zimam_v2.sadeem_dense import DENSE_SHA
from zimam_v2.sadeem_compare import read,sha,write
p=Path('.local/sadeem/S08')
old=p.parent/'S07'
print(verify_finished(old),flush=True)
snap=read(old/'previous.json')
for f in old.rglob('*'):
 if f.is_file():snap[f.as_posix()]=sha(f)
write(p/'previous.json',snap)
dest=p/'backups'
dest.mkdir()
copies={f.name:f for f in (old/'backups').glob('*.pt')}
copies.update({'S07.pt':old/'finetune/weights/best.pt','S07-boxes.pt':old/'regions/boxes.pt','S07-dense.pt':old/'regions/dense.pt','dino/model.safetensors':old/'regions/dino/model.safetensors'})
checks={'S07.pt':S07_SHA,'S07-boxes.pt':PATCH_SHA,'S07-dense.pt':DENSE_SHA,'dino/model.safetensors':DINO_SHA}
for name,src in copies.items():
 dst=dest/name
 dst.parent.mkdir(exist_ok=True,parents=True)
 shutil.copyfile(src,dst)
 assert sha(dst)==sha(src)==checks.get(name,sha(src))
write(p/'backup-hashes.json',{name:sha(f) for name,f in copies.items()})
print(len(snap),'previous files',len(copies),'weights')
