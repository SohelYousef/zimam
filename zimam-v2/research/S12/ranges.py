from acquire import *
import struct,zlib
archive=zipfile.ZipFile(q/'dir')
def start(k):return archive.getinfo(source(k)).header_offset+13067911168
def end(k):return start(k)+archive.getinfo(source(k)).compress_size+240
def block(keys):
 a=start(keys[0]);b=end(keys[-1])
 for retry in range(3):
  try:
   with requests.get(base,stream=True,headers={'Range':f'bytes={a}-{b}'},timeout=80) as r:
    if r.status_code!=206:raise ValueError(r.status_code)
    assert r.headers.get('Content-Range','').startswith('bytes '+str(a)+'-')
    data=r.content
   for k in keys:
    pos=start(k)-a
    assert data[pos:pos+4]==b'PK\x03\x04'
    l,m=struct.unpack_from('<HH',data,pos+26)
    pos+=30+l+m
    item=archive.getinfo(source(k))
    raw=data[pos:pos+item.compress_size]
    convert(k,zlib.decompress(raw,-15) if item.compress_type==8 else raw)
   print(keys[0],len(keys),'verified',flush=True)
   return
  except Exception as e:print(keys[0],str(e)[:80],flush=True);time.sleep(3)
def download(keys,n=4):
 tasks=[]
 for k in sorted([a for a in keys if a in records and not (out/a).exists() and source(a) in archive.NameToInfo],key=start):
  if not tasks or start(k)>end(tasks[-1][-1])+1000 or end(k)-start(tasks[-1][0])>25000000:tasks.append([])
  tasks[-1].append(k)
 print('blocks',len(tasks),sum(end(x[-1])-start(x[0]) for x in tasks)//1000000,'MB',flush=True)
 with cf.ThreadPoolExecutor(n)as pool:list(pool.map(block,tasks))
if __name__=='__main__':
 cv2.setNumThreads(1)
 download([f for f in records if f.endswith('.txt') and '_frame'in f and f.split('_frame')[0]in groups])
 download(ids({'h25':[15,90],'h28':[30,180],'h33':[88],'r80':[10,120],'r81':[50],'r85':[25],'r86':[87],'r88':[105],'k1':range(61,74),'k3':range(20,33),'k8':range(115,127)},['jpg']))
