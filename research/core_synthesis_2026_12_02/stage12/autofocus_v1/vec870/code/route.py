from core import *
from scipy.special import ndtri
from multiprocessing import get_context
sig=lock('route',['route.py']);meta=roster();B={};Q=P/'curves';verify_old();ps=load(V/'out/pred_seal.json');assert len(ps['files'])==350
assert sha(V/'out/receipts.csv.gz')==ps['receipts'];assert sha(V/'out/eligibility.csv')==ps['eligibility']
def ranked(x,n):
 m=np.zeros(len(x),bool);m[np.argsort(-x,kind='stable')[:int(n)]]=1;return m
def cols(q):return np.sort(np.asarray(q,float).reshape(-1,15,15),axis=1)[:,-4:].mean(1)
def robust(c):
 center=np.median(c,axis=0);scale=np.maximum(1.4826*np.median(abs(c-center),axis=0),.001);return (c-center)/scale
def curve(g,st,T,w=60):return rd.stitch(rd.columns(g,w),st,T,w)
def budget(d):
 def sm(x):return pd.Series(x,dtype=float).ewm(span=max(1,len(d)//100),adjust=True).mean().to_numpy()
 h=(sm(d)+sm(d[::-1])[::-1])/2;return int((h>h.mean()+ndtri(.9)*h.std()).sum())
def data(k,w=60):
 if w==60:
  with np.load(P/'raw'/(k+'.npz')) as a:return a['old'],a['st']
 with np.load(P/'maps'/(k+'.npz')) as a:return a['x'+str(w)],a['s'+str(w)]
def interpolate(c,w):return rd.columns(np.repeat(c[:,None,:],15,axis=1),w)
def witnesses(g,st,T,w):
 values=interpolate(robust(cols(g)),w);first=np.full(T,-np.inf);second=first.copy()
 for x,start in zip(values,st):
  sl=slice(start,start+w);second[sl]=np.maximum(second[sl],np.minimum(first[sl],x));first[sl]=np.maximum(first[sl],x)
 assert np.isfinite(first).all() and (first>=second).all();return first,second

def run(k,fp,path):
 T=int(meta.at[k,'T'])
 with np.load(fp) as q:z={n:q[n] for n in q.files}
 cs=[];views=[]
 for w in ([480,240] if T>=2640 else [240]):
  g,st=data(k,w);cs.append(curve(g,st,T,w));views.append(witnesses(g,st,T,w))
 single,coarse=np.max(views,axis=0);g,st=data(k);x=curve(g,st,T);d=rd.fuse(cs+[x]);B[k]=budget(d)
 def stitch(c):return rd.stitch(interpolate(c,60),st,T,60)
 hs=np.stack([robust(c) for c in z['halves']]);stable=stitch(np.sort(hs,0)[1]);full=stitch(robust(cols(g)));half=stitch(hs[0]);assert np.isfinite(stable).all()
 rng=np.random.default_rng([20261229,int(k[1:])]);shifts=rng.integers(1,(T-1)//60+1,119)*60
 def gate(f,c):
  strong=f>=3;witness=c>=1.5;mask=strong&witness
  null=np.array([(strong&np.roll(witness,r)).sum() for r in shifts[:99]]);cut=np.quantile(null,.95);accept=bool(mask.sum()>cut and mask.any())
  return mask,accept,cut,null.mean()
 local,ok,cut,mean=gate(stable,coarse);active=local&ok
 flags={'STABLE':stable>=3,'HALF':half>=3,'UNSPLIT':full>=3,'COARSE':coarse>=1.5,'SINGLE':single>=1.5,'LOCAL':local,'ACTIVE':active}
 for i in range(8):flags['SPLIT'+str(i)]=stitch(hs[i])>=3
 out={'flag_'+n:np.packbits(m) for n,m in flags.items()};rows=[]
 def emit(tag,j,score,m=None):
  if m is None:m=np.ones(T,bool)
  assert np.isfinite(score).all() and np.array_equal(score[~m],d[~m]);name=tag+'_'+str(j);out[name]=score
  rows.append(dict(key=k,arm=tag,rep=j,eligible=m.sum(),changed=(score!=d).sum(),score_sha=ah(score,'<f8'),top_sha=ah(ranked(score,B[k]),'i1')))
 def add(tag,m,t='ADAPT',j=0):emit(tag,j,np.where(m,np.maximum(d,rd.mx(z[t])),d),m)
 emit('M2',0,d);emit('W60',0,x);emit('HIGH',0,z['high']);emit('ADAPT',0,z['ADAPT'])
 add('VEC',active);add('ALL',np.ones(T,bool));add('LOCAL',local);add('NO_COARSE',stable>=3)
 emit('NO_MASK',0,np.where(active,np.maximum(d,rd.mx(x)),d),active);add('FIXED',active,'high')
 for arm,f,c in [('HALF',half,coarse),('UNSPLIT',full,coarse),('SINGLE',stable,single)]:
  m,accepted,_,_=gate(f,c);add(arm,m&accepted)
 for tag in ['ROT','PERM']:
  for j in range(1,9):
   a0=tag+str(j);add(tag,active,a0,j);emit('RAW_'+tag,j,z[a0])
 for j,offset in enumerate(shifts[99:],1):add('MISALIGN',(stable>=3)&(np.roll(coarse,offset)>=1.5)&ok,j=j)
 emit('B0',0,cs[-1])
 arrays={v['score_sha']:out[v['arm']+'_'+str(v['rep'])] for v in rows};tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
 return dict(key=k,T=T,stable=int(stable.size and (stable>=3).sum()),coarse=int((coarse>=1.5).sum()),local=int(local.sum()),null_mean=float(mean),null95=float(cut),accept=bool(ok),active=int(active.sum()),private_sha=sha(path)),[{a:int(b) if isinstance(b,np.integer) else b for a,b in row.items()} for row in rows]
def one(k):
 dst=Q/(k+'.npz');flag=dst.with_suffix('.json')
 if not flag.exists():
  f=load(P/'fine'/(k+'.json'));fp=P/'fine'/(k+'.fine.npz');m=load(P/'maps'/(k+'.json'));raw=load(P/'raw'/(k+'.json'))
  assert f['private_sha']==sha(fp) and m['sha']==sha(P/'maps'/(k+'.npz')) and f['source']==raw['sha'] and f['base']==raw['base'] and raw['seal']==sha(O/'encoder.json') and m['seal']==sha(O/'coarse.json') and f['code']==sha('code/matcher2.py')
  assert ah(data(k)[0],'<f2')==raw['base'];t,rows=run(k,fp,dst);t.update(rows=rows,B=B[k],time=stamp(),sealed=sig,device=m['device'],fine=f['private_sha'],coarse_sha=m['sha'],raw_sha=raw['sha']);save(flag,t)
 j=load(flag);assert j['sealed']==sig and j['key']==k and len(j['rows'])==66 and j['private_sha']==sha(dst);return k
if __name__=='__main__':
 pending=list(meta[meta.scope!='old'].sort_values('T',kind='stable').index);print('START route',stamp())
 with get_context('fork').Pool(4) as pool:
  while pending:
   batch=[k for k in pending if all((P/a/(k+'.json')).exists() for a in ['fine','maps'])][:16]
   if not batch:time.sleep(4);continue
   for k in pool.map(one,batch,chunksize=1):pending.remove(k);print('SEALED',k,520-len(pending),stamp())
 files={k:sha(Q/(k+'.json')) for k in meta.index if k not in ps['files']};assert len(files)==520
 seal=dict(files=files,old=sha(V/'out/pred_seal.json'),locks={k:sha(O/(k+'.json')) for k in ['roster','prepare','encoder','fine','coarse','coarse_check','route']})
 if not (O/'pred_seal.json').exists():save(O/'pred_seal.json',dict(time=stamp(),**seal))
 assert all(load(O/'pred_seal.json')[n]==v for n,v in seal.items());print('DONE route',stamp())
