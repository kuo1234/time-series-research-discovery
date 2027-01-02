from common import *
from mother import full_base,digest,runs,pulse,NORMAL
import tarfile
def make(stage,f,b,root,mode,shift):
 r=np.random.default_rng([root,f,b,71]);a=full_base(mode,root,f,b,shift);mother=a['mother'];par=a['params'];T=len(mother);sg=par['polarity'];w=par['reg_width'];out={k:(v['x'],v['label'],v['events']) for k,v in a['variants'].items()}
 # T0-T7 and all six additional variants fit even the shortest 20-cycle base.
 def put(k,x,base,physical):
  y=x!=base;assert np.isfinite(x).all();out[k]=(x,y,physical)
 x=mother.copy();z=x.copy();pairs=[];na=[];width=[(1,1),(1,3),(3,3),(5,5),(7,20),(20,7)]
 for i,g in enumerate([1,4,12,32,60,120]):
  l,h=width[(i+b)%6];kind=(i+b+f)%3;start=120+i*460;opts=np.arange(start,start+120);end=opts+l+g+h-1;ok=[opts//60==end//60,opts//60!=end//60,opts%60>=57][kind];na.append(not ok.any());p=int(r.choice(opts[ok] if ok.any() else opts));q=p+l+g;v=sg*(-1)**i*NORMAL*(.6 if (i+b)%2 else 1.)
  if pairs:assert p-pairs[-1][-1]>=240
  for y in [x,z]:y[p:p+l]+=v*pulse(l);y[q:q+h]+=v*pulse(h)
  z[p+l:q]+=v;pairs.append([p,p+l,q,q+h])
 assert np.array_equal(np.flatnonzero(x!=z),np.concatenate([np.arange(e,u) for _,e,u,_ in pairs]));put('D0',x,mother,pairs);put('D1',z,mother,pairs)
 normal=mother.copy()+.04*np.linspace(-1,1,T);normal[60:260]+=.12*np.sin(np.arange(200)*.12);put('D2',normal,normal,[]);weak=normal.copy();regs=np.flatnonzero(np.abs(mother-.5)>0)
 # Recover regular-pulse starts from the frozen generator parameters.
 from mother import period
 L=[period(par['mode'],i) for i in range(20)]
 if shift:L=[round(t*(.9 if i<10 else 1.1)) for i,t in enumerate(L)]
 def loc(i):return sum(L[:i])+L[i]//2+par['jitter'][i]-w//2
 p,q=loc(7),loc(12);weak[loc(3)+33]+=sg*.09;weak[p:p+w]-=sg*NORMAL*pulse(w);weak[q:q+w]-=sg*NORMAL*pulse(w);weak[q+12:q+12+w]+=sg*NORMAL*pulse(w);j=loc(17)+28;h=2+b%4;weak[j:j+h]+=sg*.09*pulse(h);put('D3',weak,normal,[[loc(3)+33],[p],[q,q+12],[j]])
 n=[300,600,900,1200][(f+b)%4];g=[60,120,240][b%3];p=int(r.integers(300,T-n-300));q=p+n;u=p+(n-g)//2;v=u+g;kind=(f+b//4)%4;x=mother.copy();slice0=x[p:q].copy()
 x[p:q]=[slice0+.14*sg,.5+.4*(slice0-.5),np.interp(np.arange(n)*1.5%n,np.arange(n),slice0)+sg*.001,slice0+r.normal(0,.08,n)][kind]
 z=x.copy();z[u:v]=mother[u:v];assert np.array_equal(np.flatnonzero(x!=z),np.arange(u,v));put('D4',x,mother,[[p,q]]);put('D5',z,mother,[[p,u],[v,q]])
 assert [len(runs(out['D'+str(i)][1])) for i in [0,1,2,4,5]]==[12,6,0,1,2] and np.any(out['D3'][1]);
 # All X variants share the new normal background. Cycles 2,4,...,16 (one-based).
 r=np.random.default_rng(np.random.SeedSequence([root,f,b,83]));bg=mother.copy()
 if shift:bg+=.04*np.sin(6*np.pi*np.arange(T)/T+r.uniform(0,2*np.pi))
 pts=[loc(i)+w//2+32 for i in range(1,17,2)];assert len(pts)==8 and pts[-1]+13<T
 for i in pts:bg[i-1:i+2]+=sg*.12*pulse(3)
 put('X0',bg,bg,[]);x=bg.copy();p=pts[3];q=loc(12)+w//2+32;x[p-1:p+2]-=sg*.12*pulse(3);x[p+11:p+14]+=sg*.12*pulse(3);x[q]-=.09*sg;put('X1',x,bg,[[p-1,p+2],[p+11,p+14],[q,q+1]])
 n=(300,600,900)[b%3];g=(1,4,12,32,60,120)[(f+b)%6];p=int(r.integers(240,T-n-239));q=p+n;u=p+(n-g)//2;v=u+g;x=bg.copy();x[p:q]+=.14*sg;x[u:v]=bg[u:v]+.035*sg;put('X2',x,bg,[[p,q]]);x=x.copy();x[u:v]=bg[u:v];put('X3',x,bg,[[p,u],[v,q]])
 for m in [0,1]:
  x=bg.copy();ed=[]
  for i,h in enumerate([1,2,3,5]):
   a=420+600*i+(b+i)%4+m*(-1)**i;assert 0<a<a+h<=T;x[a:a+h]+=sg*(-1)**i*.12*pulse(h);ed.append([a,a+h])
  put('X'+str(4+m),x,bg,ed)
 for i in range(6):
  x,y,physical=out['X'+str(i)];assert runs(y)==[tuple(g) for g in physical] and np.array_equal(x!=bg,y)
 for l,r in [('X2','X3'),('D0','D1'),('D4','D5'),('T4','T5')]:assert np.array_equal(out[l][0]!=out[r][0],out[l][1]^out[r][1])
 return out,na,digest(mother)

def history():
 s=set();manifest={}
 for p in sorted(list(P.home().glob('vlm-par-v*/private/synth/*/digests.json'))+list((old/'private').glob('*/digests.json'))+list(P('../vit_parallel2/private').glob('*/digests.json'))+list(B.glob('*/digests.json'))):
  j=load(p);s.update(j['exact']);s.update(j['rounded']);manifest[sha(p)]=len(j['exact'])
 n=0
 for p in P.home().glob('vlm-par-v1.*/inputs/synth/*/T/*.npy'):
  x=np.load(p,allow_pickle=False);s.update([digest(x),digest(x,6)]);n+=1
 assert n>=640 and len(manifest)>=11
 return s,dict(n=n,archives=manifest,hash=hashlib.sha256(json.dumps(sorted(s)).encode()).hexdigest())

def generate(stage):
 template=load('plan/freeze.template.json');root=template['roots'][stage];n=template['bases_per_family'][stage];base=B/stage;mode='dev' if stage=='DEV3' else 'confirm';shift=stage=='SHIFT3'
 if stage in ['CHECK3','SHIFT3']:
  j=load(O/'freeze.json');assert j['status']=='FROZEN' and j['required_before_freeze']['code_hashes']==signature()
 assert stage in ('DEV3','CHECK3','SHIFT3') and load(O/'B0.json')['status']=='PASS'
 seen,hist=history();base.mkdir();(base/'x').mkdir();(base/'truth').mkdir();records={};labels={};fresh=set();attempts=[];ids=iter(np.random.default_rng([root,513]).permutation(n*80))
 for f in range(4):
  for b in range(n):
   for retry in range(32):
    v,na,m=make(stage,f,b,root+100000*retry,mode,shift);assert set(v)==set(template['core_variants']);hs=[{digest(x),digest(x,6)} for x,_,_ in v.values()];u=set.union(*hs)
    if not u&(seen|fresh) and len(u)==sum(map(len,hs)):break
   else:raise ValueError('collision')
   fresh.update(u);attempts.append(retry)
   for name,(x,y,ev) in v.items():
    k='s%05d'%next(ids);p=base/'x'/(k+'.npy');np.save(p,x);records[k]=sha(p);q=base/'truth'/(k+'.npz');np.savez(q,y=y.astype('i1'));labels[k]=dict(sha=sha(q),family=f,base=b,variant=name,mother=m,physical=ev,events=len(runs(y)),na=na)
 with tarfile.open(base/'x.tar','w') as a:
  for k in sorted(records):a.add(base/'x'/(k+'.npy'),arcname=k+'.npy')
 dump(base/'input.json',records);dump(base/'truth.json',labels);dump(base/'digests.json',dict(exact=sorted(fresh),rounded=[]));cert=dict(stage=stage,input=sha(base/'input.json'),files=len(records),root=root,time=stamp(),archive=sha(base/'x.tar'),truth=sha(base/'truth.json'),code=sha(__file__),history=hist,retries=attempts,normalized=False);dump(O/(stage+'_input.json'),cert);print('SEALED',stage,len(records),stamp())
if __name__=='__main__':
 for stage in sys.argv[1:]:generate(stage)
