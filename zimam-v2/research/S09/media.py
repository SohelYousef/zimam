"""Assemble consecutive published RGB frames. Never fill gaps or blend images."""
from pathlib import Path
import cv2,numpy as np,struct,subprocess,sys,hashlib,io
from zimam_v2.sadeem_compare import sha,read,write
p=Path('.local/sadeem/S09')
md=p/'media';md.mkdir(exist_ok=True)
def rawvideo(folder):
 import av
 meta=read(folder/'meta.json')
 d=(p/'research/1.endmp4').read_bytes()
 def u32(i):return int.from_bytes(d[i:i+4],'big')
 def values(sig,kind,skip):
  i=d.index(sig)+skip
  return struct.unpack_from('>'+str(u32(i))+kind,d,i+4)
 offsets=values(b'co64','Q',8)
 sizes=values(b'stsz','I',12)
 keys=values(b'stss','I',8)
 begin=meta['start']*30
 anchor=max(t-1 for t in keys if t<=begin+1)
 end=next(t-1 for t in keys if t>begin+1)
 assert (anchor,end)==(8684,8984)
 assert offsets[begin-1]==meta['first'] and offsets[begin+299]==meta['end']
 x=d.index(b'avcC')
 decoder=av.CodecContext.create('h264','r')
 decoder.thread_count=4
 decoder.extradata=d[x+4:x-4+u32(x-4)]
 data=b''.join((folder/str(i)).read_bytes() for i in range(meta['first'],meta['end'],3500000))
 assert len(data)==meta['end']-meta['first']
 first=offsets[anchor-1]
 data=b''.join((folder/('lead'+str(i))).read_bytes() for i in range(first,meta['first'],1500000))+data
 assert len(data)==meta['end']-first
 for i in range(anchor,end):
  start=offsets[i-1]-first
  assert sizes[i]<=offsets[i]-offsets[i-1]
  packet=av.Packet(data[start:start+sizes[i]])
  for f in decoder.decode(packet):yield f.reformat(960,540,format='bgr24').to_ndarray()
 for f in decoder.decode():yield f.reformat(960,540,format='bgr24').to_ndarray()
def encode(name,images,n,fps,source,extra):
 out=md/(name+'.mp4')
 if out.with_suffix('.json').exists():return
 gen=iter(images);first=next(gen);h,w=first.shape[:2]
 import itertools
 ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','13','-threads','3','-preset','veryfast',str(out)],stdin=subprocess.PIPE)
 count=0;digest=hashlib.sha256()
 try:
  for im in itertools.chain([first],gen):
   assert im.shape==first.shape
   digest.update(im.tobytes());ff.stdin.write(im.tobytes());count+=1
 finally:
  ff.stdin.close();rc=ff.wait()
 assert not rc and count==n
 cap=cv2.VideoCapture(str(out))
 assert cap.get(5)==fps and cap.get(7)==n and cap.read()[0]
 cap.release()
 rec=dict(id=name,path=out.as_posix(),frames=n,fps=fps,source=source,sha256=sha(out),rgb_input_hash=digest.hexdigest(),**extra)
 write(out.with_suffix('.json'),rec)
 print(name,n,w,h,flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:
  if name.startswith('AZ'):
   start,n={'AZ1':(15000,210),'AZ2':(36830,210),'AZ3':(39390,240)}[name]
   frames=[p/'frames'/f'az-{i:05d}.jpg' for i in range(start,start+n)]
   assert all(t.exists() for t in frames)
   encode(name,(cv2.imread(str(f)) for f in frames),n,30,'https://experts.nau.edu/en/datasets/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-d/',dict(dataset='FLAME 2',first=start,last=start+n-1,mirror='https://huggingface.co/datasets/hanvithSai/gavin-flame2-raw-partial',item='254p RGB images, consecutive numbered frames, replay at nominal 30 fps'))
  if name=='IG1':
   folder=p/'chunks/IG1t290'
   encode(name,rawvideo(folder),300,30,'https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset',dict(dataset='IGNITE',first_packet_0=8684,last_packet_0=8983,requested_byte_range=read(folder/'meta.json')))
  if name=='IG4':
   import datetime
   frames=[next((p/'frames').glob(f'ign4-{i:06d}_*.png')) for i in range(213,238)]
   times=[datetime.datetime.strptime(f.stem.split('_',1)[1],'%Y%m%d_%H%M%S') for f in frames]
   assert all((a-b).total_seconds()==1 for a,b in zip(times[1:],times))
   encode(name,(cv2.imread(str(f)) for f in frames),len(frames),1,'https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset',dict(dataset='IGNITE',item='0004 aligned RGB frames',first=213,last=237))
