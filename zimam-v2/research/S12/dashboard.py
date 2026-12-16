from pathlib import Path
import json,re
p=Path(__file__).resolve().parent
tpl=(p/'dashboard.tpl').read_text('utf8')
for slot,f in [('RESULTS_JSON','final.json'),('VIEWS_JSON','views.json')]:
 d=json.loads((p/f).read_bytes())
 if slot=='VIEWS_JSON':
  for list1 in d.values():
   for z in list1:assert (p/z['im']).is_file()
 tpl=tpl.replace(slot,json.dumps(d,separators=(',',':'),allow_nan=False))
for link in re.findall('href="([^"#]+)"',tpl):
 if not link.startswith('https:'):assert (p/link).is_file()
(p/'S12.html').write_text(tpl,'utf8')
print('verified all',sum(map(len,d.values())),'view references')
