import requests,json,sys
from pathlib import Path
p=Path(__file__).parent
id='1dce1023-493a-4d63-a906-f2a44f831898'
q=p/'catalog'
q.mkdir(exist_ok=True)
def get(i):
 file=q/f'{i}.json'
 if not file.exists():
  u=f'https://metax.fairdata.fi/v3/datasets/{id}/files?limit=1000&offset={i}'
  r=requests.get(u,timeout=25);r.raise_for_status()
  file.write_bytes(r.content)
 d=json.loads(file.read_bytes())['results']
 print(i,d[0]['pathname'],d[-1]['pathname'],flush=True)
 return d
if __name__=='__main__':
 for i in map(int,sys.argv[1:]):get(i)
