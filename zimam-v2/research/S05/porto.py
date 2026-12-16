import requests,concurrent.futures as cf, re, json, sys
from pathlib import Path
p=Path('.local/sadeem/S05')
cache=p/'research'
cache.mkdir(parents=True,exist_ok=True)
def get(url,name,limit=10**7):
 path=cache/name
 if path.is_file():return path.read_bytes()
 with requests.get(url,headers={"User-Agent":"SadeemResearch/0.5 (offline educational computer-vision research; Python requests)"},timeout=20,stream=True) as r:
  r.raise_for_status()
  b=b''
  for data in r.iter_content(65536):
   b+=data
   if len(b)>limit:raise ValueError('large')
  path.write_bytes(b)
  return b
z=json.loads((cache/'smoke.html').read_bytes())['files'][0]
def part(start,end,name):
 dest=cache/name
 if dest.exists():return dest.read_bytes()
 with requests.get(z['links']['self'],headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=60) as r:
  r.raise_for_status()
  assert r.status_code==206 and r.headers['Content-Range']==f"bytes {start}-{end}/{z['size']}"
  data=r.content
  assert len(data)==end-start+1
  dest.write_bytes(data)
  return data

import hashlib,struct,zlib
b=(cache/'last.rar').read_bytes()
marker=b'BurnedAreaUAV_dataset/MP4_video/original_prescribed_burn_video.mp4'
q=b.find(marker)
assert q>0
head=b[q-30:q+len(marker)+11]
start=910657519-591735478
small=part(start-16,start+156,'probe.rar')
i=small.find(marker)
assert i>=0
idx=small.index(bytes.fromhex('68070bc1660203'))
start+=idx-16
assert small[idx+4]==102
size=107+219435085
print(start,size,flush=True)
def one(a):
 end=min(size,a+16_000_000)
 import time
 for trial in range(4):
  try:
   f=part(start+a,start+end-1,'por%09d.part'%a)
   break
  except (AssertionError,requests.RequestException) as e:
   if trial==3:raise
   time.sleep(5*2**trial)
 print(a,len(f),flush=True)
 return f
parts=list(range(0,size,16_000_000))
with cf.ThreadPoolExecutor(2) as t:
 segments=list(t.map(one,parts))
# Standard RAR5 main header without a quick-open index. Only the public MP4 entry is included.
body=bytes([3,1,0,0])
hdr=b'Rar!\x1a\x07\x01\x00'+struct.pack('<I',zlib.crc32(body))+body
assert marker in segments[0][:112]
with (cache/'porto.rar').open('wb') as f:
 f.write(hdr)
 for piece in segments:f.write(piece)
 f.write(b[-8:])
print('done',flush=True)
