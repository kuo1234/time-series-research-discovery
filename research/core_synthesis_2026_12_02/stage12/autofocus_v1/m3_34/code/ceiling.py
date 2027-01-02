# Post-score diagnostic only. Never export event or optimal cell positions.
from score import *
import itertools
assert sha(seal)=='cc051f9fcf5fe30269f837a7a7614cd283335423582d52ed999a15d6a7f9708b' and sha(O/'scores.json')=='2bfeaf0c16d1109ce7cc139deff645b34968db02c3051f0065b903d79465b752'
assert sha(O/'files.csv')==load(O/'scores.json')['tables']['files.csv']
lockid=lock('ceiling_lock',['score.py','ceiling.py']);assert sha('code/score.py')==load(O/'score_lock.json')['code']['score.py']
def solve(boxes,ev,K):
 # Each nonempty cell sees a consecutive event-index range [lo,hi). Both endpoints monotone.
 # An earlier cell can share at most the first event with the current one.
 # End-at-i DP: among prior states ending before lo, take prefix best. Others
 # share the first event; subtract one from unrestricted prefix best (dominated if disjoint).
 if not ev or not boxes:return [0]*(K+1),0
 l,r=np.array(ev).T;a,b=np.array(boxes).T
 lo=np.searchsorted(r,a,'right');hi=np.searchsorted(l,b,'left');ok=hi>lo;lo,hi=lo[ok],hi[ok]
 dis=np.searchsorted(hi,lo,'right');assert (dis<=np.arange(len(lo))).all()
 dp=np.zeros(len(lo)+1,int);out=[0]
 for _ in range(K):
  best=np.maximum(dp[dis],dp[:-1]-1)+hi-lo
  dp=np.r_[0,np.maximum.accumulate(best)];out.append(int(dp[-1]))
 return out,int((hi-lo-np.maximum(0,np.r_[0,hi][:-1]-lo)).sum())

def check():
 rng=np.random.default_rng(341)
 for _ in range(800):
  n=int(rng.integers(2,10))*4;boxes=[(i,i+4) for i in range(0,n,4) if rng.integers(4)]
  events=np.flatnonzero(np.diff(np.r_[False,rng.random(n)<rng.random(),False])).reshape(-1,2).tolist()
  out,allhits=solve(boxes,events,5);sets=[{j for j,(u,v) in enumerate(events) if a<v and b>u} for a,b in boxes]
  assert len(set().union(*sets))==allhits
  for k in range(6):assert out[k]==max(len(set().union(*s)) for s in itertools.combinations(sets,min(k,len(sets))))
 return 800
count=check();f=pd.read_csv(O/'files.csv').set_index('key');rows=[]
for k,t in f.iterrows():
 y=truth(k);n=len(y);obj=load(P/(k+'.json'));marks=np.zeros(n,bool)
 for a,b,*_ in obj['parents']:marks[a:b]=1
 g=max(180,n//10);assert n-180+1>2*(2*g-1) # any greedy first reference still leaves a second
 c=np.r_[0,marks.cumsum()];boxes=[(a,a+60) for a in range(60,n-119,60) if c[a+60]==c[a]]
 events=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2);row=dict(key=k,source=t.source,overlap=t.overlap,eligible=len(boxes),actual=t.ext_ok)
 for pre in ['s','l']:
  ev=[(a,b) for a,b in events if (b-a<=60)==(pre=='s') and c[a]==c[b]];assert len(ev)==t[pre+'miss']
  out,h=solve(boxes,ev,16);m=match(boxes,ev);v=out[t.ext_ok];assert t[pre+'add']<=v<=out[16]<=h<=t[pre+'lattice']<=len(ev) and t[pre+'add1']<=min(m,t.ext_ok)
  row.update({pre+name:q for name,q in dict(missed=len(ev),all=h,best16=out[16],bestK=v,observed=t[pre+'add'],one16=min(16,m),oneK=min(t.ext_ok,m),oneobs=t[pre+'add1']).items()})
 rows.append(row)
f=pd.DataFrame(rows);a=f.iloc[:350];b=f.iloc[350:822];u=f.iloc[:822];panels=dict(U350=a,U279=a[a.overlap==0],New472=b,New248=b[b.overlap==0],Full822=u,Full527=u[u.overlap==0],Tuning48=f.iloc[822:],All870=f)
agg=pd.DataFrame([dict(panel=name,**v.sum(numeric_only=True).to_dict()) for name,v in panels.items()]);tables={}
for name,v in [('ceiling',f),('bounds',agg)]:
 p=O/(name+'.csv');v.to_csv(p,index=False);tables[p.name]=sha(p)
save(O/'diagnostic.json',dict(time=stamp(),lock=lockid,scores=sha(O/'scores.json'),tests=count,tables=tables));print('DONE ceiling',stamp())
