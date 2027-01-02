from core import *
import itertools
from multiprocessing import get_context

def count(s,e,L,R):
 # Ordered query endpoints imply consecutive, monotone ranges of eligible event IDs.
 next_id=n=0
 for i,j in zip(np.searchsorted(e,L,'right'),np.searchsorted(s,R)):
  t=max(i,next_id)
  if t<j:n+=1;next_id=t+1
 return n

def upper(s,e,parents,g):
 # Fixed count & width. DP across parents: lowest next event ID at each cardinality.
 # Inside a parent, enumerate which slots match; earliest feasible event and start
 # leave at least as much room as any later pair for this pattern.
 states={0:0}
 for l,r,k,w in parents:
  if np.searchsorted(e,l,'right')==np.searchsorted(s,r):continue
  nxt=states.copy()
  for n,ix in states.items():
   for mask in range(1,1<<k):
    x=l;j=ix
    for slot in range(k):
     if (mask>>slot)&1:
      j=max(j,np.searchsorted(e,max(l,x-g),'right'))
      if j==len(s) or s[j]>=r:break
      x=max(x,s[j]-g-w+1);j+=1
     x+=w
     if x>r:break
    else:
     m=n+mask.bit_count();nxt[m]=min(nxt.get(m,len(s)),j)
  states=nxt
 return max(states)

def run(k):
 z=read_sp(k);l,r=z['l'],z['r'];pred=get_npz(P/(k+'.npz'),ps['files'][k]);T=meta.at[k,'T']
 with np.load(Path(os.environ['U_WORK'])/'private/bundles/U350'/(k+'.npz')) as f:y=f['y'].astype(int)
 assert ah(y,'i1')==rr.at[k,'label_sha256'] and len(y)==T
 cs=np.r_[0,y.cumsum()];s,e=bounds(y);d=e-s;sets={'short':d<=60,'one':d==1,'long':d>60,'all':d>0};events={m:(s[sel],e[sel]) for m,sel in sets.items()}
 common=dict(key=k,source=rr.at[k,'source'],group='RRM23' if k in a.index else 'Transfer106');rows=[];cap=[]
 for budget,width in itertools.product(budgets,widths):
  prefix=f'{budget}_{width}_';raw=pred[prefix+'RAW'];n=np.bincount(raw[:,0],minlength=len(l));assert n.min()>=1 and n.max()<=4
  ws=np.minimum(width,(r-l)//n);parents=list(zip(l,r,n,ws));bo=dict(**common,budget=budget,width=width)
  for m,(a1,b1) in events.items():
   cap.append(dict(**bo,kind=m,total=len(a1),covered=((np.searchsorted(l,b1)-np.searchsorted(r,a1,'right'))>0).sum(),maximum=upper(a1,b1,parents,0),max4=upper(a1,b1,parents,4)))
  for name,arr in pred.items():
   if not name.startswith(prefix):continue
   arm=name[len(prefix):];i,u,v=arr.T;L=l[i];R=r[i];center=u+(v-u)//2;ref=rc.loc[(k,budget,width,arm)]
   assert ah(arr,'<i8')==ref.interval_sha and np.array_equal(i,raw[:,0]) and ((u>=L)&(v<=R)&(v-u==ws[i])).all() and (v[:-1]<=u[1:]).all()
   stats={};positive=cs[v]-cs[u];assert (v-u).sum()==ref.points
   for m,(a1,b1) in events.items():
    direct=np.searchsorted(u,b1)-np.searchsorted(v,a1,'right');stats[m+'_distinct']=(direct>0).sum();stats[m+'_mid']=count(a1,b1,center,center+1)
    for g in gaps:stats[m+str(g)]=count(a1,b1,np.maximum(u-g,L),np.minimum(v+g,R))
    stats[m+'_prox']=sum(stats[m+str(g)] for g in range(5))/5
    assert stats[m+'_mid']<=stats[m+'0']<=stats[m+'_distinct']
   rows.append(dict(**bo,arm=arm,slots=len(u),points=(v-u).sum(),empty=(positive==0).sum(),normal=(v-u-positive).sum(),shrunk=(v-u<width).sum(),moved=(u!=raw[:,1]).sum(),**stats))
 return rows,cap
if __name__=='__main__':
 print('START score',stamp());ps=load(O/'pred_seal.json');assert sha(O/'pred_seal.json')=='6e9a7b26f014bd4c14d6bf36dd1c20fa9fd838a5e82c8babc1a40c87efa7e4fa' and ps['time']<stamp() and ps['freeze']==sha(O/'freeze.json') and load(O/'freeze.json')['code']==seal('predict') and ps['receipts']==sha(O/'receipts.csv.gz')
 assert all(sha(P/(k+'.npz'))==ps['files'][k] for k in keys)
 save(O/'access.json',dict(time=stamp(),prediction=sha(O/'pred_seal.json'),code=sha(__file__)))
 rr=pd.read_csv(ro).set_index('key');rc=pd.read_csv(O/'receipts.csv.gz').set_index(['key','budget','width','arm']).sort_index()
 with get_context('fork').Pool(10) as pool:res=pool.map(run,keys,chunksize=1)
 rows=[u for x,_ in res for u in x];cap=[u for _,x in res for u in x];assert len(rows)==39990 and len(cap)==5160
 write(rows,'scores.csv.gz');write(cap,'capacity.csv.gz');save(O/'score_seal.json',dict(time=stamp(),access=sha(O/'access.json'),scores=sha(O/'scores.csv.gz'),capacity=sha(O/'capacity.csv.gz')));print('DONE score',stamp(),len(rows),len(cap))
