from catalog import *
files={a['filename']:a for i in [9000,10000] for a in json.loads((q/f'{i}.json').read_bytes())['results'] if 'Subset-B'in a['pathname']}
def link(k):
 row=files[k]
 r=requests.post('https://metax.fairdata.fi/v3/download/authorize',json=dict(dataset_id=id,scope=row['pathname'][1:]),timeout=35)
 if not r.ok:raise ValueError((r.status_code,r.text[:250]))
 return r.json()['download_url']
if __name__=='__main__':
 k='video-ground-truths.csv'
 import hashlib
 f=requests.get(link(k),timeout=30)
 print(f.status_code,len(f.content),f.content[:240])
 assert 'sha256:'+hashlib.sha256(f.content).hexdigest()==files[k]['checksum']
 (q/k).write_bytes(f.content)
