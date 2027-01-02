from core import *
from score import upper,count
from predict import project
from itertools import combinations,product
from multiprocessing import get_context
import gzip
# Independent prefix DP for ordered assignments. No reused ground-truth event.
def match(s,e,u,v):
 if len(s)*len(u)==0:return 0
 prev=np.zeros(len(s)+1,dtype=int)
 for x,z in zip(u,v):
  cur=prev.copy();good=(s<z)&(e>x);cur[1:]=np.maximum(cur[1:],prev[:-1]+good);prev=np.maximum.accumulate(cur)
 return int(prev[-1])
def small():
 rng=np.random.default_rng(32307)
 for i in range(1000):
  n=int(rng.integers(6,14));s,e=bounds(rng.random(n)<.36);cut=int(rng.integers(1,n-1));pr=[];proposals=[]
  for j,h in [(0,cut),(cut+1,n)]:
   k=int(rng.integers(1,min(4,h-j)+1));w=int(rng.integers(1,1+(h-j)//k));pr.append((j,h,k,w))
   feasible=[np.array(t) for t in combinations(range(j,h-w+1),k) if all(y-x>=w for x,y in zip(t,t[1:]))];targets=np.sort(rng.integers(j,h,k));opt=min(feasible,key=lambda t:np.abs(t-targets+w//2).sum());assert np.array_equal(project(targets,j,h,w),opt);proposals.append(feasible)
  for g in [0,1,4]:
   best=0
   for x,z in product(*proposals):
    u=np.r_[np.maximum(0,x-g),np.maximum(cut+1,z-g)];v=np.r_[np.minimum(cut,x+pr[0][3]+g),np.minimum(n,z+pr[1][3]+g)]
    nmatch=match(s,e,u,v);assert nmatch==count(s,e,u,v);best=max(best,nmatch)
   assert upper(s,e,pr,g)==best,(i,pr,g)

def run(k):
 z=read_sp(k);l,r=z['l'],z['r'];pred=get_npz(P/(k+'.npz'),ps['files'][k]);f=MP/'private'/(k+'.json.gz');assert sha(f)==mp[k];parents=json.loads(gzip.decompress(f.read_bytes()))['M2']['Bi']['0.1']['out']['P2'];seeds=np.concatenate([t[-1] for t in parents]);assert np.array_equal(pred['MULTI_1_RAW'][:,1],seeds)
 assert np.array_equal(pred['ONE_1_RAW'][:,1],z['p0']) and np.array_equal(pred['ONE_1_DUAL'][:,1],z['pk_DUAL'])
 with np.load(Path(os.environ['U_WORK'])/'private/bundles/U350'/(k+'.npz')) as raw:y=raw['y'].astype(int)
 assert ah(y,'i1')==truth.at[k,'label_sha256'];s,e=bounds(y);d=e-s;ev={name:(s[m],e[m]) for name,m in [('one',d==1),('short',d<=60),('long',d>60),('all',d>=1)]}
 tab=scores.loc[k];capa=caps.loc[k];ncheck=0;full=0
 for name,arr in pred.items():
  b,w,arm=name.split('_',2);w=int(w);i,u,v=arr.T;m=tab.loc[(b,w,arm)];cnt=np.array([len(row[-1]) for row in parents]) if b=='MULTI' else np.ones(len(l),int)
  assert np.array_equal(np.repeat(np.arange(len(l)),cnt),i) and np.array_equal(v-u,np.minimum(w,(r[i]-l[i])//cnt[i])) and (v[:-1]<=u[1:]).all() and ((l[i]<=u)&(v<=r[i])).all()
  positives=np.array([y[start:end].sum() for start,end in zip(u,v)]);assert m['empty']==(positives==0).sum() and m.normal==m.points-positives.sum()
  for kind,(a1,b1) in ev.items():
   assert m[kind+'0']<=capa.loc[(b,w,kind),'maximum'] and m[kind+'4']<=capa.loc[(b,w,kind),'max4']
   if w!=5 and arm not in ('RAW','CONS','DUAL'):continue
   full+=1
   for gap in gaps:
    A=np.maximum(u-gap,l[i]);B1=np.minimum(v+gap,r[i]);assert m[kind+str(gap)]==match(a1,b1,A,B1);ncheck+=1
   assert abs(sum(m[kind+str(gap)] for gap in range(5))/5-m[kind+'_prox'])<1e-10
   mid=(u+v)//2;assert m[kind+'_mid']==match(a1,b1,mid,mid+1)
 return dict(key=k,checked=len(tab),gap_checks=ncheck,mid_checks=full,parents=len(l),multi=len(seeds))
if __name__=='__main__':
 print('START audit',stamp());small();ps=load(O/'pred_seal.json');ss=load(O/'score_seal.json');assert sha(O/'score_seal.json')=='376ed315cae9b6bb40b4323fd1d1154a23e10152ade97cd58282792cc6f050b4'
 assert ss['scores']==sha(O/'scores.csv.gz') and ss['capacity']==sha(O/'capacity.csv.gz') and sha(O/'access.json')==ss['access'] and load(O/'access.json')['prediction']==sha(O/'pred_seal.json')
 truth=pd.read_csv(ro).set_index('key');scores=pd.read_csv(O/'scores.csv.gz').set_index(['key','budget','width','arm']).sort_index();caps=pd.read_csv(O/'capacity.csv.gz').set_index(['key','budget','width','kind']).sort_index()
 with get_context('fork').Pool(10) as pool:rows=pool.map(run,keys,chunksize=1)
 write(rows,'audit.csv');print('DONE audit',stamp(),pd.DataFrame(rows).sum(numeric_only=True).to_dict())
