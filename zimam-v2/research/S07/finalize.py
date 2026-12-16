from pathlib import Path
from zimam_v2.sadeem_compare import read,write,sha,match
from zimam_v2.sadeem_s07 import verify_finished
import json,csv
p=Path('.local/sadeem/S07')
q=p/'comparison'
meta=verify_finished(p)
old=read(q/'seven.json')
audit=read(q/'audited.json')
dense=read(q/'dense.json')
assert audit['weights']==old['weights']
late=audit['stats']['late']
az=[json.loads(l) for l in (p/'azores-dense.jsonl').read_text().splitlines()]
assert az[0]['sha256']==meta['candidate_sha256'] and az[-1]['sampled']==199 and az[-1]['review_requests']==1
samples=[r for r in az if r['event']=='region_proposals']
assert [s['frame'] for s in samples]==[s['frame'] for s in read(q/'clip-M6.json')['samples']]
counts={k:sum(any(a['label']==k for a in r['regions']) for r in samples) for k in meta['classes']}
cross=list(csv.DictReader((p/'crosscheck.csv').open()))
assert len(cross)==134 and len([r for r in cross if float(r['gray correlation 64x36'])>.965])==10
def hit(r,who,label):
 return match([v['box'] for v in r['refs'] if v['label']==label],[v for v in r['outputs'][who] if v['label']==label])['tp']>0
both=sum(hit(r,'S07','smoke') and hit(r,'S07-extra','cloud') for r in audit['similar'])
assert both==5 and len(audit['similar'])==16
scores={k:v for k,v in audit['stats'].items() if k!='exposed'}
for name in ['light','fog','steam']:
 scores[name]=dict(**old['results'][name],dense=dense['metrics'][name])
final=dict(weights=old['weights'],verified=meta,video=old['video'],clips=old['clips'],historical_images=old['images'],
 supplemental_video=old['azores'],dense_azores=counts,box_scores=scores,
 excluded='val05 repeats D004, retained for inspection only',
 notes={'clean':'10 non-duplicate frames (5 smoke + 5 flame and smoke).','similar':'16 frames from train21, site may overlap D004. Separate diagnostic only.','curated':'62 S06 holdout + clean 10. Cloud class has no ground truth in this set.','late':'36 additional frames of smoke in four recordings. Count only fire/smoke localization.','light':'12 low-intensity frames in one recording.','both_layers_on_train21':both})
write(q/'final.json',final)
print('OK',meta['previous_files'],counts)
