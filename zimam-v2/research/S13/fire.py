from pathlib import Path
import cv2,numpy as np,struct,requests,hashlib,io,time,json,concurrent.futures as cf,av
p=Path('.local/sadeem/S13');p.mkdir(exist_ok=True)
src="https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset/resolve/main/0004/raw/video.mp4"
d=(p.parent/'S09/research/4.endmp4').read_bytes()
def u(i):return int.from_bytes(d[i:i+4],'big')
def table(code,skip,fmt):
 i=d.index(code)+skip
 return struct.unpack_from('>'+str(u(i))+fmt,d,i+4)
offs=table(b'co64',8,'Q')
sizes=table(b'stsz',12,'I')
keys=table(b'stss',8,'I')
def getpair(a,b):
 for n in range(3):
  try:
   with requests.get(src,headers={'Range':f'bytes={a}-{b-1}'},stream=True,timeout=40) as r:
    if r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b-1}/') and len(r.content)==b-a:return r.content
    print('status',r.status_code,flush=True)
  except Exception as e: print(type(e),flush=True)
  time.sleep(2)
 raise RuntimeError(a)
def go(start,count,name):
 if (p/(name+'.json')).exists():return
 assert start+1 in keys
 low,high=offs[start-1],offs[start+count-1]
 print(name,low,high,flush=True)
 step=3500000
 with cf.ThreadPoolExecutor(4) as pool: data=b''.join(pool.map(lambda a:getpair(a,min(high,a+step)),range(low,high,step)))
 x=d.index(b'avcC');dec=av.CodecContext.create('h264','r');dec.thread_count=3;dec.extradata=d[x+4:x-4+u(x-4)]
 def read():
  for i in range(start,start+count):
   k=offs[i-1]-low;assert sizes[i]<=offs[i]-offs[i-1]
   yield from dec.decode(av.Packet(data[k:k+sizes[i]]))
  yield from dec.decode()
 out=cv2.VideoWriter(str(p/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,720));assert out.isOpened()
 n=0
 for frame in read():
  im=frame.reformat(1280,720,format='bgr24').to_ndarray();out.write(im);n+=1
 out.release()
 assert n==count
 (p/(name+'.json')).write_text(json.dumps(dict(source=src,first_packet=start,bytes=[low,high],frames=n,digest=hashlib.sha256(data).hexdigest(),video_sha=hashlib.sha256((p/(name+'.mp4')).read_bytes()).hexdigest()),indent=2))
 print('ok',name,n,flush=True)
go(2700,92,'front')
go(8393,82,'burn')
go(4499,64,'brush')
