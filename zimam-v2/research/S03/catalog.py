"""Local inventory and previews for manual review of the selected web sources."""
from pathlib import Path
import subprocess, csv, json, re
from zimam_v2.sadeem_s03 import check_media
from zimam_v2.sadeem_compare import read
from zimam_v2.sadeem_data import sha
p=Path(__file__).resolve().parent
sources=check_media(p,read(p/'annotations.json'))
previews=p/'previews'
previews.mkdir(exist_ok=True)
with (p/'sources.csv').open('w',newline='',encoding='utf-8-sig') as stream:
 w=csv.writer(stream)
 w.writerow(['ID','Include','Title','Source','Download','Credit','License','SHA256 or frame list','Local path'])
 for path in sorted((p/'media').glob('*.json')):
  s=read(path)
  key=path.stem
  part=sources.get(key,{}).get('split','excluded')
  a=s['author']
  local=next((f for f in (p/'media').glob(key+'.*') if f.suffix in ('.mp4','.avi')),p/'media'/key)
  w.writerow([key,part,s['event'],s['source'],s['url'],', '.join(a) if isinstance(a,list) else a,s['license'],
              s.get('sha256') or ('media/'+key+'.json'),local.relative_to(p).as_posix()])
  if key[0]!='D' or part=='excluded':continue
  files=sorted(local.glob('*.jpg'),key=lambda f:int(re.search(r'(\d+)\.jpg',f.name)[1]))
  if key=='D008':files.sort(key=lambda f:int(f.stem.split('_')[-2]))
  target=previews/(key+'.mp4')
  if not target.exists():
   # Presentation only, not the original timing or a training input.
   subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','image2pipe','-framerate','3',
                   '-vcodec','mjpeg','-i','-','-pix_fmt','yuv420p','-vcodec','libx264','-threads','2',
                   '-crf','18',str(target)],input=b''.join(f.read_bytes() for f in files),check=True)
  print(key,len(files),target.stat().st_size)
