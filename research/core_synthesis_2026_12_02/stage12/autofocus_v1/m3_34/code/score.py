from core import *
from multiprocessing import get_context
from collections import Counter
from itertools import groupby
seal=O/'pred.json';pred=load(seal);assert len(pred['files'])==870 and set(pred['files'])==set(keys) and pred['lock']==sha(O/'pred_lock.json')
sig=lock('score_lock',['cells.py','predict.py','run.sh','score.py']);old=load(O/'pred_lock.json');assert all(load(O/'score_lock.json')['code'][k]==v for k,v in old['code'].items()) and sha('PLAN.md')==old['plan']
for k,v in pred['files'].items():assert sha(P/(k+'.json'))==v
jobs={}
for i,h in enumerate(['6711957f4456a17d73b68c91995284b72fe9067f8b3f36b1b63d59fd3f70c664','1f4ad3bf711680ca35a3eed3e2d994267a8473f6292b85b4e0dade6fef796613']):
 path=F/f'private/cpu/job{i}.json';assert sha(path)==h;jobs.update(load(path)['jobs'])
path=Path('../m2_n0_cpu_v1/out/roster.csv');assert sha(path)=='079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58' and sha(F/'out/files.csv')=='b77ed1bdfda7e9048756f1dcfcd287465048dcabcf4da70e9c470fe5bb20362e';labels=pd.read_csv(path,index_col='key');prior=pd.read_csv(F/'out/files.csv',index_col='key')
def truth(k):
 if k in jobs:path=F/'private/truth'/(k+'.npz');label=jobs[k]['label']
 else:path=Path(os.environ['U_WORK'])/'private/bundles/U350'/(k+'.npz');label=labels.at[k,'label_sha256']
 with np.load(path) as z:y=z['y'].astype(int)
 assert ah(y,'i1')==label and len(y)==meta.at[k,'T'] and set(np.unique(y))<={0,1};return y

def match(boxes,events):
 j=n=0
 for a,b in sorted(boxes):
  while j<len(events) and events[j][1]<=a:j+=1
  if j<len(events) and events[j][0]<b:j+=1;n+=1
 return n

def tests():
 rng=np.random.default_rng(3434)
 for _ in range(1000):
  u,v=[np.flatnonzero(np.diff(np.r_[False,rng.random(30)<.5,False])).reshape(-1,2).tolist() for i in range(2)]
  t=np.zeros((len(u)+1,len(v)+1),int)
  for i,(a,b) in enumerate(u):
   for j,(l,r) in enumerate(v):t[i+1,j+1]=max(t[i,j+1],t[i+1,j],t[i,j]+int(a<r and l<b))
  assert t[-1,-1]==match(u,v)
 return 1000

def one(k):
 obj=load(P/(k+'.json'));p=obj['parents'];cells=obj['cells'];n=obj['n'];y=truth(k);assert n==len(y);cy=np.r_[0,y.cumsum()]
 def pos(a,b):return cy[b]>cy[a]
 l,r=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
 marks=np.zeros(n,bool)
 for a,b,h,w,part,v in p:marks[a:b]=1
 assert marks.sum()==prior.at[k,'B'];cum=np.r_[0,marks.cumsum()];miss=cum[r]==cum[l];short=r-l<=60;assert short.sum()==prior.at[k,'N_short']
 OK=[c for c in cells if c[-1]!=None];ready=[c for c in OK if len(c[-1])==2];sel=ready[:64]
 def tops(u):return [c for c in u if c[3]]
 def exterior(u):return [c for c in tops(u) if c[5]]
 def box(c):return (c[0]*c[1],c[0]*(c[1]+1))
 def boxes(u):return list(map(box,u))
 def near(g):return [(max(i*w,h-g),min((i+1)*w,h+g+1)) for w,i,h,*_ in exterior(sel)]
 for w,i,h,top,extra,out,refs in cells:
  a=w*i;b=a+w;assert a<=h<b<=n and out==(cum[b]==cum[a]) and (refs is None)==(a<w or b+w>n)
  if refs:
   s=sorted([a-w]+refs);assert s[0]>=0 and s[-1]+3*w<=n and min(np.diff(s))>=max(3*w,n//10)
 assert len(tops(cells))==16 and len(set((w,i) for w,i,*_ in cells))==len(cells)
 row=dict(key=k,source=prior.at[k,'source'],overlap=int(prior.at[k,'overlap']),files=1,parents=len(p),partial=sum(t[4] for t in p),tails=obj['tails'],round960=obj['rounded'],floor960=obj['floor'],pool=len(cells),context=len(OK),far=len(ready),sent=len(sel),q1=2*len(sel),extra=sum(c[4] for c in cells),outside=len(exterior(cells)),ext_ok=len(exterior(sel)),extra60=len(tops(cells)),top_ok=len(tops(sel)),empty=sum(not pos(a,b) for a,b,*_ in p),normal=int(marks.sum()-y[marks].sum()))
 for w in [60,240,960]:
  row['grid'+str(w)]=sum(c[0]==w for c in cells);row['boxes'+str(w)]=sum(t[3]==w for t in p)
 allout=[(a,a+60) for a in range(0,n-59,60) if cum[a]==cum[a+60]]
 stages=dict(lattice=allout,chosen=boxes(exterior(cells)),context=boxes(exterior(OK)),far=boxes(exterior(ready)),add=boxes(exterior(sel)),anytop=boxes(tops(sel)),seed2=near(2),seed12=near(12))
 for pre,which in [('s',short),('l',~short)]:
  m=miss&which;row[pre+'total']=which.sum();row[pre+'miss']=m.sum();ev=list(zip(l[m],r[m]))
  for name,regions in stages.items():
   mask=np.zeros(n,bool)
   for a,b in regions:mask[a:b]=True
   c=np.r_[0,mask.cumsum()];row[pre+name]=((c[r]>c[l])&m).sum()
   if name in ['add','seed2','seed12']:row[pre+name+'1']=match(regions,ev)
 good=[(a,b) for a,b in stages['add'] if pos(a,b)];row['addcells']=len(good);row['addnormal']=sum(b-a-cy[b]+cy[a] for a,b in good)
 for prefix,budget in [('cap',80-len(sel)),('free',len(sel))]:
  answers={};used=0
  for c in sel:
   if pos(*box(c)):answers[tuple(c[:2])]='D'
   elif used<budget:answers[tuple(c[:2])]='S';used+=1
  drops=splits=trims=full=0;removed=np.zeros(n,bool)
  for a,b,h,w,part,v in p:
   js=list(range(a//w,(b-1)//w+1));states=''.join(answers.get((w,j),'?') for j in js);assert part or js==v
   full+=int('?' not in states)
   if set(states)=={'S'}:
    assert not part and not pos(a,b);drops+=1;removed[a:b]=True;continue
   if 'D' not in states:continue
   trim=split=False;idx=0
   for state,run in groupby(states):
    left=idx;idx+=len(list(run))
    if state!='S':continue
    if left==0 or idx==len(js):trim=True
    elif not part and states[left-1]==states[idx]=='D':split=True
    else:continue
    removed[max(a,w*js[left]):min(b,w*(js[idx-1]+1))]=1
   splits+=split;trims+=trim
  assert not (removed&(~marks|(y==1))).any();row.update({prefix+x:u for x,u in dict(q2=2*used,drop=drops,split=splits,trim=trims,complete=full,removed=removed.sum(),net=removed.sum()-row['addnormal']).items()})
 return row

def summarize(name,t):
 row=dict(panel=name,**t.sum(numeric_only=True).to_dict())
 for a in ['s','l']:
  m=t[a+'miss']>0;row[a+'files']=int(m.sum());row[a+'macro']=(t.loc[m,a+'add']/t.loc[m,a+'miss']).mean() if m.any() else -1
 return row
if __name__=='__main__':
 check=tests();print('TESTED',check,stamp())
 with get_context('fork').Pool(8) as pool:t=pd.DataFrame(pool.map(one,sorted(keys)))
 a=t.iloc[:350];b=t.iloc[350:822];f=t.iloc[:822];panels=dict(U350=a,U279=a[a.overlap==0],New472=b,New248=b[b.overlap==0],Full822=f,Full527=f[f.overlap==0],Tuning48=t.iloc[822:],All870=t)
 agg=pd.DataFrame([summarize(name,v) for name,v in panels.items()]);src=pd.DataFrame([dict(source=s,**summarize(name,g)) for name,v in panels.items() for s,g in v.groupby('source')]);assert list(agg.files)==[350,279,472,248,822,527,48,870]
 assert [agg.iloc[1][c] for c in ['stotal','smiss']]==[13582,11731] and list(agg.iloc[0][['parents','partial','extra','outside']])==[1902,24,3184,1297]
 tables={}
 for name,v in [('files',t),('panels',agg),('source',src)]:
  path=O/(name+'.csv');v.to_csv(path,index=False);tables[path.name]=sha(path)
 save(O/'scores.json',dict(lock=sig,time=stamp(),pred=sha(seal),tests=check,tables=tables));print('DONE score',stamp())
