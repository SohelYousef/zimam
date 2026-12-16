from pathlib import Path
import json
p=Path(__file__).resolve().parent
html=(p/'dashboard.tpl').read_text('utf8')
for k in ['results','views']:
 html=html.replace(k.upper()+'_JSON',json.dumps(json.loads((p/(k+'.json')).read_bytes()),separators=(',',':')))
(p/'S10.html').write_text(html,'utf8')
