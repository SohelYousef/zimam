from assess import *
locked=read(p/'locked.json')
assert sha(Path('zimam_v2/sadeem_s12.py'))==locked['impl'] and locked['light']==LIGHT_SHA
out=p/'release';out.mkdir(exist_ok=True)
clips={}
for k in keys:
 log=compute(k)
 assert sha(Path(log['path']))==log['sha256']
 a=summary(k,log)
 if k in archive['clips']:
  oldvals=archive['clips'][k]['metrics']['S11']
  for name,v in a['metrics']['S11'].items():assert oldvals[name]==v,(k,name,oldvals[name],v)
 if k in fresh:
  a.update(source=fresh[k]['source'],index=[r['index']for r in fresh[k]['samples']])
 a['file']=log['path']
 clips[k]=a
 f=out/(k+'.json')
 if not f.exists():write(f,log)
 else:assert canonical(log)==canonical(read(f))
table={}
for v in names:
 def counts(kind):return [z['versions'][v]['count']for z in clips.values() if z['kind']==kind]
 def hit(kind):return sum(n>0 for n in counts(kind))
 row=dict(positive=hit('positive'),negative=hit('negative'),wrong=sum(counts('negative')),test=hit('test'),fire=hit('fire'),clear11=sum(counts('clear11')),learn=hit('learn12'),blind=hit('blind12'),clean=sum(counts('clear12')),entry=hit('entry12'))
 table[v]=row;print(v,list(row.values()))
groups={}
for g in sorted(set(a['kind']for a in clips.values())):
 rows=[a for a in clips.values() if a['kind']==g]
 groups[g]={v:{m:sum(a['metrics'][v][m] for a in rows) for m in ['labeled','boxes','localized','iou50','links','fast','opportunities']} for v in ['S11','S12']}
 if g in ['test','negative','fire','blind12','learn12','clear12']:print(g,groups[g])
total=sum(c['n']for c in clips.values())
print('Total',len(clips),total)
with (p/'all-versions.csv').open('x',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['key','group','version','samples','requests','first_request_video_s','source_frame_index','archive_offset_s','first_request_box','sha256'])
 for k,c in clips.items():
  for v,o in c['versions'].items():
   w.writerow([k,c['kind'],v,c['n'],o['count'],o['time'] if k not in fresh else None,c['index'][int(o['time'])] if k in fresh and o['count'] else None,o['offset'],o['box'],c['sha256']])
with (p/'all-tracks.csv').open('x',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['key','group','version',*clips['RAW2']['metrics']['S11']])
 for k,c in clips.items():
  for v,o in c['metrics'].items():w.writerow([k,c['kind'],v,*o.values()])
with (p/'all-sources.csv').open('x',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f);w.writerow(['key','group','source','raw_name','frame_index','image_sha256','annotation_sha256','resized_sha256','video_sha256','research','distribution','author','license'])
 for k,c in fresh.items():
  for s in c['samples']:w.writerow([k,c['group'],c['source'],s['name'],s['index'],s['source'][7:],s['label_sha'],s['sha256'],c['sha256'],'https://doi.org/10.23729/fd-72c6cf74-b8eb-3687-860d-bf93a1ab94c9','https://www.kaggle.com/datasets/mujtabaahmed000002/boreal-forest-fire-subset-a','Pesonen et al.','CC BY 4.0'])
write(p/'final.json',dict(versions=names,clips=clips,groups=groups,summary=table,total=total,light=LIGHT_SHA,locked=locked))
