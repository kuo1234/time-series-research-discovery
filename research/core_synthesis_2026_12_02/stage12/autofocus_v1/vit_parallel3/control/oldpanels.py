from common import *
import csv,hmac
pr=P('../vit_parallel2');meta=pr/'export2/public';assert sha(meta.parent/'transfer.json')=='0dc8492709cea76f29b2776d5a87102d36cf288259e70549cf772e2e578658e9';assert sha(meta/'roster.csv')==load(meta.parent/'transfer.json')['roster.csv'];salt=(meta.parent/'private.key').read_bytes();src={r['key']:r['source'] for r in csv.DictReader(open(meta/'roster.csv')) if r['split']=='REAL'}
assert sha(pr/'out/REAL_opened.json')=='15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887';truth=load(pr/'out/REAL_opened.json')['truth'];groups={}
for i in [0,1]:
 assert sha(B/f'replay{i}.json')==load(O/'B0.json')['shards'][i]
 for k,r in load(B/f'replay{i}.json')['files'].items():
  source=src[hmac.digest(salt,('REAL:'+k).encode(),'sha256').hex()[:20]]
  if source not in ('OPPORTUNITY','UCR','Exathlon','YAHOO'):continue
  f=pr/'private/REAL/labels'/(k+'.npz');assert sha(f)==truth[k];y=readz(f)['y'].astype(bool);t=pr/'private/REAL/pred'/k;assert sha(t/'seal.json')==r['seal'] and sha(t/'scores.npz')==load(t/'seal.json')['files']['scores.npz'];T=len(y);events=bounds(y);scenario=("U350" if int(k[1:])<=350 else "New472" if int(k[1:])<=822 else "Tuning48",source,T>24000,any(b-a>60 for a,b in events));zone=np.full(T,2);zone[y]=1
  for a,b in events:zone[a:min(a+2,b)]=0;zone[max(a,b-2):b]=0
  with np.load(t/'scores.npz') as z:
   h=hcurve(z['M2'],'Bi');n=int((h>thresh(h,.1)).sum());u=top(z['M2'],n);v=top(z['W2_L4'],n);gain=v&~u;loss=u&~v;assert gain.sum()==loss.sum();groups.setdefault(scenario,np.zeros(8,int))[:] +=np.r_[1,n,np.bincount(zone[gain],minlength=3),np.bincount(zone[loss],minlength=3)]
with (O/'old_panels.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['panel','source','T_gt_24k','any_long','files','B','in_edge','in_inner','in_normal','out_edge','out_inner','out_normal'])
 for group,values in sorted(groups.items()):w.writerow([*group,*values])
print('OLD',len(groups),stamp())
