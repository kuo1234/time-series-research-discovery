from common import *
from grid import far,build,digest

def curves(k,z,g,f,c,m):
 d=z['d'];prior=rescore(k,z,f,c);scores={n:v for n,v in prior.items() if n in ('M2','N0','V4_UP','V4_DOWN','V4_BOTH','V4_Q60','V4_SHIFT','V4_INSIDE')}
 for n in ['L4','L8','L12','NATIVE','L4_12','SHIFT4']:
  a,b=updates(d,m[n],c);scores['W2_'+n]=d+a-b
  if n=='L4':scores['W2_UP4']=d+a
 def inc(v):return .25*d.std()*np.clip((v-2)/3,0,1)
 gain=inc(g['z4']);scores['R']=d+gain;scores['R_L12']=d+inc(g['z12']);scores['R_FULL8']=d+inc(g['full4']);scores['R_A']=d+.25*d.std()*np.clip((rank(g['a4'])-.9)/.1,0,1);scores['R_SHIFT']=d+np.roll(gain,len(d)//2)
 h=hcurve(d,'Bi');B=int((h>thresh(h,.1)).sum());v=d.copy();ix=np.flatnonzero(top(d,B));v[ix[np.argsort(-scores['R'][ix],kind='stable')]]=np.sort(d[ix])[::-1]
 if not np.array_equal(top(v,B),top(d,B)):
  ix=ix[d[ix]>d[ix].min()];v=d.copy();v[ix[np.argsort(-scores['R'][ix],kind='stable')]]=np.sort(d[ix])[::-1]
 assert np.array_equal(top(v,B),top(d,B));scores['R_INSIDE']=v;dec=(10*rank(d)).astype(int);groups=[np.flatnonzero(dec==i) for i in range(10)]
 for rep in range(20):
  rs=rng(k,rep);v=d.copy()
  for ix in groups:v[ix]+=gain[rs.permutation(ix)]
  scores['R_RAND%02d'%rep]=v
 assert all(np.isfinite(v).all() and v.dtype==np.float64 for v in scores.values());return scores

def legal(x,j):
 # If both sides are nonempty or a side spans >=2 gaps, every first far pick has a legal second.
 n=len(x);gap=max(180,n//10);a=(j-1)*60;stop=n-180
 if a<0 or a>stop or stop<2*gap:return False
 if min(a,stop-a)>=gap or max(a,stop-a)>=3*gap:return True
 return len(far(x,60,j) or [])==2

def diversify(k,x,d,g,q4):
 T=len(d);n=T//60;assert np.array_equal(g['s60'][:n],np.arange(n)*60);x=x-x.mean();valid=np.array([legal(x,i) for i in range(n)]);points=d[:n*60].reshape(n,60).argmax(1)+60*np.arange(n);values=d[points];h=hcurve(d,'Bi');outside=~(h[:n*60]>thresh(h,.1)).reshape(n,60).any(1);embed=g['embed'][:n].astype('f');assert np.isfinite(embed).all();arms={}
 def pick(pool,mode):
  size=min(16,len(pool));base=pool[:size]
  if mode=='TOP' or size<=4:return base
  locked=base[:-4];rest=pool[size-4:]
  if mode.startswith('RAND'):return locked+list(map(int,rng(k,int(mode[-2:])).choice(rest,4,replace=False)))
  chosen=locked.copy();ids=np.array(pool);delta=np.full(n,np.inf);cursor=0
  for _ in range(4):
   fresh=np.asarray(chosen[cursor:],int);cursor=len(chosen)
   if mode=='TIME':dist=np.min(abs(ids[:,None]-fresh),axis=1)
   else:
    shift=n//2 if mode=='SHIFT' else 0;dist=1-(embed@embed[(fresh+shift)%n].T).max(1)[(ids+shift)%n]
   delta[ids]=np.minimum(delta[ids],dist);left=np.array([a for a in pool if a not in chosen]);score=q4[points[left]] if mode=='Q4' else .7*rank(values[left])+.3*rank(delta[left]);chosen.append(int(left[score.argmax()]))
  return chosen
 for tag,mask in [('ALL',valid),('OUT',valid&outside)]:
  pool=sorted(np.flatnonzero(mask).tolist(),key=lambda i:(-values[i],i));arms[tag]={'pool':pool,'selected':{}}
  for mode in ['TOP','VIS','TIME','Q4','SHIFT']+['RAND%02d'%i for i in range(20)]:
   cells=pick(pool,mode);assert len(cells)==len(set(cells))==min(len(pool),16);arms[tag]['selected'][mode]=[(i,int(points[i])) for i in cells]
 return arms

def adopt(slot,ans,occupied):
 t,p,a,b,locked=slot
 return ans if not locked and type(ans)==int and a<=p<b and a<=ans<b and abs(ans-t)<=2 and ans not in occupied else t

def handoff(k,x,d,pp,slots):
 if k.startswith('u'):
  p=old/'private/handoff/M2'/(k+'.json.gz');assert sha(p)==h0[k]['M2']['sha'];base= json.loads(gzip.decompress(p.read_bytes()))
  assert base['curves']['d']['array']==hashlib.sha256(d.astype('<f8').tobytes()).hexdigest()
 else:base=build(d,x,[entry(w.i,w.a,w.b,[w.p],d) for w in pp])
 assert [(w.a,w.b,w.p) for w in pp]==[(*v['interval'],v['peak']) for v in base['parents']];cells={v['cell_id']:v for v in base['cells']};selected=set(base['selected']);assert len(selected)<=64;ledger=[]
 for i,rows in slots:
  par=base['parents'][i];w=par['level'];assert par['parent_id']==i
  for r in rows:
   order,t,proposed,idx,s,c,phase,l,h,a,b,reason,wl,wr=r;cid=f'{w}-{t//w}' if w else None;visible=cid in selected and cid in par['selected'];begin,end=cells[cid]['interval'] if visible else (0,0);lo=max(a,begin,wl);hi=min(b,end,wr);slot=(t,proposed,lo,hi,order==0);result=adopt(slot,proposed,set())
   assert abs(result-t)<=2 and (order or result==t) and all(adopt(slot,v,set())==t for v in [None,True,t-3,t+3,hi,lo-1,1.1,'bad']) and adopt(slot,proposed,{proposed})==t
   ledger.append(dict(parent_id=i,slot_id=order,raw_seed=t,proposed=proposed,locked=not order,view_start=s,col=c,responsibility=[l,h],allowed_original=[a,b],proposal_window=[wl,wr],cell_id=cid,visible=visible,offer=[lo,hi] if lo<hi else None,fallback=t,accepted=result))
 assert len({r['accepted'] for r in ledger})==len(ledger)
 return dict(H0=digest(base),views=digest([(cid,cells[cid]['ref_starts']) for cid in base['selected']]),selected=base['selected'],slots=ledger,H1=[r['raw_seed'] for r in ledger],H2=[r['accepted'] for r in ledger],answers='NOT_RUN')
if (old/'private/handoff/index.json').exists():
 assert sha(old/'private/handoff/index.json')=='8669dddbfc600bdbfaeffce6c4e57858db0262468bb13083c4e18b65378d6253';h0=load(old/'private/handoff/index.json')
