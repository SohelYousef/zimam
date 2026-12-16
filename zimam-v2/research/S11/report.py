"""Preserve original S10 timings, then report paired eleven-way results and motion tests."""
from assess import *
from zimam_v2.sadeem_four import videos
def offset(k,j):
 if k not in ['W18','W12','H01','H03','H10']:return None
 r=videos(p.parent/'S04')[k]
 if 'offset' in r:return r['offset'][j]
 html=(p.parent/'S03/research'/(r['event']+'.html')).read_text('utf8')
 return [int(b) for a,b in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',html)][j]
def summarize(clips):
 tab={}
 for v in names:
  def members(g):return [z['versions'][v]['count'] for z in clips.values() if z['kind']==g]
  def hit(g):return sum(c>0 for c in members(g))
  row=dict(positive=hit('positive'),negative=hit('negative'),wrong=sum(members('negative')),
           test=hit('test'),fire=hit('fire'),clear11=sum(members('clear11')),
           fire_count=sum(members('fire')),training=hit('training'),dev=hit('development'))
  tab[v]=row;print(v,list(row.values()),flush=True)
 return tab
def report_all():
 clips={}
 for k in keys:
  d=compute(k)
  assert d==read(q/(k+'.json'))
  it=brief(k,d);clips[k]=it
  for v,z in it['versions'].items():
   if 'time'in z:z['offset']=offset(k,round(z['time']*it['fps']))
  report(k,it)
 tab=summarize(clips)
 data=dict(versions=names,summary=tab,clips=clips,quality=QUALITY_SHA)
 with (p/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['clip','group','version','samples','requests','first_request_video_s','archive_offset_s','first_request_box','sha256'])
  for k,c in clips.items():
   for name,z in c['versions'].items():
    w.writerow([k,c['kind'],name,c['n'],z['count'],z.get('time'),z.get('offset'),z.get('box'),c['sha256']])
 with (p/'tracking.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['clip','group','version',*clips['S7']['metrics']['S10']])
  for k,c in clips.items():
   for v,z in c['metrics'].items():w.writerow([k,c['kind'],v,*z.values()])
 with (p/'sources.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['key','source_id','link','author','license','start_s','end_s','sha256','source_sha256','source_fps'])
  for k in fresh:
   z=read(p/'media'/(k+'.json'));a=read(p/'media'/(z['origin']+'.json'))
   w.writerow([k,z['origin'],z['source'],z['author'],a.get('license','Public domain'),z['start'],z['end'],z['sha256'],z['parent'],a['fps']])
 print('samples',sum(c['n']for c in clips.values()))
 for g in ['negative','test','clear','fire','development','clear11']:
  print(g,[{k:sum(z['metrics'][v][k]for z in clips.values() if z['kind']==g) for k in ['boxes','localized','labeled','iou50','fast','opportunities','links','unmatched']}for v in ['S10','S11']])
 write(p/'results.json',data)
if __name__=='__main__':report_all()
