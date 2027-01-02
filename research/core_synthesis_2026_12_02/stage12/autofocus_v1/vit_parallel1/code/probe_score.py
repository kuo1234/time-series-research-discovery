import probe as p
from evalutil import truth,metric,get_context,fastvus,average_precision_score
from pipeline import *
from TSB_AD.evaluation.metrics import get_metrics
pin=load('out/probe_pred.json');assert pin['lock']==sha('out/probe_lock.json') and load('out/probe_lock.json')['probe']==sha('code/probe.py') and len(pin['files'])==129
def run(k):
 q=p.out/(k+'.json');assert sha(q)==pin['files'][k];j=load(q);t=q.with_suffix('.npz');assert sha(t)==j['sha'];y,w=truth(k);ev=bounds(y);short={i for i,(a,b) in enumerate(ev) if b-a<=60};ids=np.full(len(y),-1,int)
 for i,(a,b) in enumerate(ev):ids[a:b]=i
 def hits(rows):return {int(ids[x]) for *_,v,_ in rows for x in v if y[x]}
 result=[];rows=j['rows']
 for n,v in rows.items():
  base=hits(rows['K_BASE' if n.startswith('K_') else 'REFINE_RAW']);cur=hits(v);pp=[s for *_,ps,_ in v for s in ps];old=[s for *_,ps in v for s in ps];assert len(old)==len(pp);rec=dict(key=k,arm=n,exact=len(cur),slots=len(pp),unique=len(cur-base),lost=len(base-cur),short=len(cur&short),new_short=len((cur-base)&short),lost_short=len((base-cur)&short),normal=len(pp)-int(y[pp].sum()),common=j['common'],images=j['original'],extra=j['extra'] if n.endswith(('PHASE','WRONG')) else 0)
  for a in range(4):
   v=[(o,x) for o,x in zip(old,pp) if o%4==a];rec['n'+str(a)]=len(v);rec['delta'+str(a)]=sum(int(y[x])-int(y[o]) for o,x in v)
  result.append(rec)
 with np.load(t) as data:
  for n,x in data.items():
   for sm in ['NONE','Bi','CAP240']:
    a=x if sm=='NONE' else hcurve(x,sm);z=(a-a.min())/np.ptp(a) if np.ptp(a) else a*0;metrics={key:float(val) for key,val in get_metrics(z,y,slidingWindow=w,pred=None,version='opt',thre=250).items()};assert abs(fastvus.vus_pr(z,y,w)-metrics['VUS-PR'])<=1e-9;result.append(dict(key=k,arm='RANK_'+n,smooth=sm,AP=float(average_precision_score(y,z)),full=float(fastvus.vus_pr(z,y,w,len(y))),**{a:b if np.isfinite(b) else None for a,b in metrics.items()}))
 f=P('private/OLD/score7')/(k+'.json');save(f,result);return k,sha(f)
if __name__=='__main__':
 P('private/OLD/score7').mkdir();save('out/score7_lock.json',dict(time=time.time(),code=sha(__file__),pred=sha('out/probe_pred.json')));files={}
 with get_context('fork').Pool(4,maxtasksperchild=6) as pool:
  for k,h in pool.imap_unordered(run,pin['files']):
   files[k]=h;print('SCORED',len(files))
 save('out/score7.json',dict(time=time.time(),files=files,lock=sha('out/score7_lock.json')));print('DONE',len(files))
