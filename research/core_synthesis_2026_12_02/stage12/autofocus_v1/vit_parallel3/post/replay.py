from common import *
import collections
r=P('../vit_parallel2/private/batch/REAL');i=int(sys.argv[1]);pins=[['f537a84af51551dff254024c5f6af755b7b9dda515a7dceaf4d3c881249ab42b','6326909ff9c423cb1352b6bd0c6438eff8c053762a71da79e8ce75b9be07e395','c6ad639f440dd678a4578c5dee157605d903e220cfe9965f88695051eb1edde0'],['fd06df873a69ea20455f0620f654fe2056eefb81ceecafdb5abb7fa86f6d0381','e9c359324d22bdc3d1baaa11f897320ab8a4a9c65e9859b978f69129602fe74c','ba92eede6139d40a57c39090284966f98d75c7ba9106d3b9e97a7605d3c955a3']][i]
assert [sha(r/f) for f in ['manifest.json','rank/receipt.json','event/receipt.json']]==pins
m=load(r/'manifest.json');recs={n:load(r/n/'receipt.json')['files'] for n in ['rank','event']};assert m['files'].keys()==m['truth'].keys()==recs['rank'].keys()==recs['event'].keys()
from localize import seed_order
arms=['DONLY_RAW','L4_RAW','DONLY_LOCK2','L4_LOCK2'];base=['M2','N0','W2_L4']
def one(k):
 p=r/'pred'/k;assert sha(p/'seal.json')==m['files'][k];seal=load(p/'seal.json');assert all(sha(p/f)==h for f,h in seal['files'].items());q=r/'labels'/(k+'.npz');assert sha(q)==m['truth'][k];truth=readz(q);y=truth['y'];w=int(truth['w']);assert seal['T']==len(y) and w>0
 def read(n):
  f=r/n/k/'result.json.gz';assert sha(f)==recs[n][k];return json.loads(gzip.decompress(f.read_bytes()))['tables']
 a=read('rank');b=read('event');events=intervals(y);vs=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));out={}
 with np.load(p/'scores.npz',allow_pickle=False) as z:
  d=z['M2'];h=hcurve(d,'Bi');grid=vs['grids']['Bi','0.1'];assert [[l,u] for l,u,t,n in grid]==bounds(h>thresh(h,.1)) and all(t==l+np.argmax(d[l:u]) for l,u,t,n in grid)
  for name in base:
   if name not in z:assert name=='N0' and int(k[1:])>350;continue
   x=z[name];row,=[v for v in a['files'] if v['arm']==name and v['smooth']=='NONE'];assert row['status']=='OK' and row['w']==w and row['T']==len(y) and row['hash']==hashlib.sha256(x.astype('<f8').tobytes()).hexdigest() and row['check']<=1e-9
   out[name]=row['VUS-PR']
  for name in arms:
   slots=vs['detail']['Bi','0.1','K'][name];ps=[s[2] for _,v in slots for s in v];hits=hit(ps,events);row,=[v for v in b['local'] if v[:4]==['Bi','0.1','K',name]];assert hits==row[-1] and len(ps)==row[4]==sum(n for l,u,t,n in grid);out[name]=sum(events[j][1]-events[j][0]<=60 for j in hits)
 return k,dict(values=out,slots=len(ps),w=w,T=len(y),truth=m['truth'][k],seal=m['files'][k],alarms=[[v[n] for n in ['arm','alpha','tp','fp','fn']] for v in a['alarms'] if v['arm'] in base and v['smooth']=='Bi' and v['alpha'] in ALPHAS])
if __name__=='__main__':
 rows={}
 with get_context('fork').Pool(6) as pool:
  for k,v in pool.imap_unordered(one,sorted(m['files'])):
   rows[k]=v
   if len(rows)%50==0:print(len(rows),stamp())
 dump(O/'replay.json',dict(files=rows,pins=pins,code=sha(__file__),time=stamp()));print('DONE',len(rows))
