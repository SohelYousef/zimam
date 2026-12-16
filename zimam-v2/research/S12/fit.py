from zimam_v2.sadeem_s12 import regions
"""Light smoke adapter trained on the sparse Finnish video tracks and replay of the parent training set."""
from pathlib import Path
import cv2,numpy as np,torch,torch.nn.functional as F
from zimam_v2.sadeem_s09 import mask_head,HEIGHT as H,WIDTH as W,features
from zimam_v2.sadeem_s10 import MIST_SHA
from zimam_v2.sadeem_s11 import QUALITY_SHA
from zimam_v2.core import iou
from zimam_v2.sadeem_patches import DINO_SHA,visual,encode
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S12');cache=p.parent/'S09/learn';out=p/'selected'
prev=p.parent/'S10/train'
torch.manual_seed(3212);torch.set_num_threads(2);cv2.setNumThreads(1)
cv2.setRNGSeed(3212)
base=read(cache/'data.json')
older=base+read(prev/'labels.json')
new=[];frames=[]
for key in ['FIR12','CUT12','MOVE12','FAR12','CROWN12','PINE12']:
 meta=read(p/'media'/(key+'.json'))
 assert meta['group']=='learn12' and meta['source'].startswith(('karkkila','ruokolahti'))
 cap=cv2.VideoCapture(meta['path'])
 assert sha(Path(meta['path']))==meta['sha256']
 for j,z in enumerate(meta['samples']):
  ok,im=cap.read();assert ok
  frames.append(im)
  new.append(dict(source=key,clip=meta['source'],path=meta['path'],frame=j,sha256=meta['sha256'],labels=[[0,*b] for b in z['boxes']],split='train',origin=z['name']))
 cap.release()
print('New data',len(new),flush=True)
rows=older+new
train=[i for i,r in enumerate(rows) if r['split']=='train']
valid=[i for i,r in enumerate(rows) if r['split']=='valid']
assert len(valid)==59 and len(train)==702+len(new)
x=torch.empty((len(rows),768,H,W),device='cuda',dtype=torch.float16)
for i in range(0,len(base),8):x[i:i+8]=torch.from_numpy(np.load(cache/f'{i:04d}.npy'))
x[len(base):len(older)]=torch.from_numpy(np.load(prev/'new.npy'))
backbone=visual(out/'dino','cuda')
with torch.inference_mode():
 for i in range(0,len(new),6):
  x[len(older)+i:len(older)+i+6]=features(encode(backbone,frames[i:i+6]))
del backbone
print('GPU features ready',flush=True)
y,xg=np.mgrid[:H,:W]+.5
target=np.zeros((len(rows),2,H,W),np.float32)
weights=np.ones_like(target)
for j,r in enumerate(rows):
 for c,l,t,u,b in r['labels']:
  if c not in [0,2]:continue
  c=c//2;w,h=(u-l)*W,(b-t)*H
  dx=abs((xg-(l+u)*.5*W)/max(.6,w/2));dy=abs((y-(t+b)*.5*H)/max(.6,h/2))
  delta=np.maximum(dx,dy);inside=delta<=1
  target[j,c,inside]=1
  weights[j,c,inside]=np.clip(np.sqrt(52/(w*h)),1,4.2)*np.clip((1.17-delta[inside])*2,.32,1.)
t=torch.tensor(target,device='cuda');wt=torch.tensor(weights,device='cuda')
ids=torch.tensor(train+list(range(len(older),len(rows)))*3,device='cuda')
net=mask_head().cuda()
assert sha(out/'mist.pt')==MIST_SHA and sha(out/'quality.npz')==QUALITY_SHA
net.load_state_dict(torch.load(out/'mist.pt',map_location='cpu',weights_only=True)['state'])
opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.025)
posw=torch.tensor([4.,4.],device='cuda')[None,:,None,None]
history=[];best=-1e9
for epoch in range(1,17):
 net.train();opt.param_groups[0]['lr']=.00055*(1-.74*epoch/16)
 for ix in ids[torch.randperm(len(ids),device='cuda')].split(16):
  z=net(F.dropout2d(x[ix].float(),.15)*10)
  loss=F.binary_cross_entropy_with_logits(z,t[ix],weight=wt[ix],pos_weight=posw)
  opt.zero_grad();loss.backward();opt.step()
 if epoch%2:continue
 net.eval()
 with torch.inference_mode():pred=net(x[valid].float()*10).sigmoid().cpu().numpy()
 for cut in [.28,.38,.48,.58,.68,.78]:
  tp=fp=fn=bg=0
  for i,m in zip(valid,pred):
   refs=[box for c,*box in rows[i]['labels'] if c==0]
   pred_boxes=regions(m,cut)
   bg+=int(not refs and len(pred_boxes)>0)
   for d in pred_boxes:
    if refs and max(iou(d['box'],b)for b in refs)>=.30:
     refs.remove(max(refs,key=lambda b:iou(d['box'],b)));tp+=1
    else:fp+=1
   fn+=len(refs)
  f2=5*tp/max(1,5*tp+4*fn+fp)
  rank=f2-.016*bg-.004*fp
  history.append(dict(epoch=epoch,cut=cut,tp=tp,fp=fp,fn=fn,bg=bg,f2=f2,rank=rank))
  if rank>best:
   best=rank;chosen=history[-1]
   state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 print(epoch,chosen,flush=True)
def unit(z):return F.normalize(z.float().mean((2,3)),dim=1).cpu()
smoke=[i for i in train if i>=len(older) and rows[i]['labels']]
negative=[i for i in train if not any(o[0]==0 for o in rows[i]['labels'])]
refs=unit(x[smoke]);neg=unit(x[negative])
fn=out/'light.pt'
with fn.open('xb') as f:torch.save(dict(state=state,cut=chosen['cut'],forest=refs,negative=neg,quality=QUALITY_SHA,mist=MIST_SHA,backbone=DINO_SHA),f)
doc=dict(train=len(train),valid=len(valid),new=len(new),plumes=len(smoke),chosen=chosen,sha256=sha(fn),epochs=16,parent=QUALITY_SHA,replay=[sha(cache/'data.json'),sha(prev/'labels.json')],history=history,samples=new)
write(p/'fit.json',doc);print(sha(fn),flush=True)
