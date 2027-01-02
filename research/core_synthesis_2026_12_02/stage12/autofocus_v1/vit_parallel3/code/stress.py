from syn import *
from mother import stress_base

def make_stress(root,f,b):
 base,s=stress_base('confirm',root,f,b,False,200);full=base[len(base)//2-15000:len(base)//2+15000];assert len(full)==30000
 out={}
 for texture in range(2):
  bg=full.copy()
  if texture:
   for j in range(120,len(bg),120):
    if abs(j-15000)>600:bg[j-1:j+2]+=s*.12*pulse(3)
  for n in (0,1,5,600,601):
   v=bg.copy();h=min(600,n);a=15000-h//2
   if h:v[a:a+h]+=s*.14*(pulse(h) if h<600 else 1.)
   if n==601:v[14994:15006]=bg[14994:15006]
   y=v!=bg;assert int(y.sum())==(588 if n==601 else n)
   for length in (4800,30000):
    l=15000-length//2;r=l+length;out[(texture,n,length)]=(v[l:r],y[l:r])
 return out

def generate_stress():
 stage='STRESS3';root=load('plan/freeze.template.json')['roots'][stage];frozen=load(O/'freeze.json');assert frozen['status']=='FROZEN' and frozen['required_before_freeze']['code_hashes']==signature();seen,hist=history();base=B/stage;base.mkdir();(base/'x').mkdir();(base/'truth').mkdir();labels={};recs={};fresh=set();retrylog=[];ids=iter(np.random.default_rng([root,513]).permutation(480))
 for f in range(4):
  for b in range(4):
   for retry in range(32):
    group=make_stress(root+retry*100000,f,b);h=[digest(x,j) for x,y in group.values() for j in (None,6)]
    if len(set(h))==40 and not set(h)&(fresh|seen):break
   else:raise RuntimeError('STRESS collision')
   fresh.update(h);retrylog.append(retry)
   for (texture,n,T),(x,y) in group.items():
    for shared in range(1+int(T==4800)):
     from scipy.signal import detrend
     a=detrend(group[texture,n,30000][0] if shared else x);v=(a-a.min())/np.ptp(a);v=v[12600:17400] if shared else v;assert len(v)==T
     k='s%05d'%next(ids);p=base/'x'/(k+'.npy');np.save(p,v);recs[k]=sha(p);q=base/'truth'/(k+'.npz');np.savez(q,y=y.astype('i1'),original=x);labels[k]=dict(sha=sha(q),family=f,base=b,variant=f'{texture}_{n}_{T}_{shared}',shared=shared)
 with tarfile.open(base/'x.tar','x') as a:
  for k in sorted(recs):a.add(base/'x'/(k+'.npy'),arcname=k+'.npy')
 dump(base/'input.json',recs);dump(base/'truth.json',labels);dump(base/'digests.json',dict(exact=sorted(fresh),rounded=[]));dump(O/'STRESS3_input.json',dict(stage=stage,files=480,unique=320,render_controls=160,preprocessed=True,input=sha(base/'input.json'),truth=sha(base/'truth.json'),archive=sha(base/'x.tar'),history=hist,retries=retrylog,root=root,normalized=False,code=sha(__file__),time=stamp()))
if __name__=='__main__':generate_stress()
