from core import *
from mother import full_base,digest,runs,pulse,NORMAL
import sys,tarfile
roots={'DEV':(7412401,4),'CHECK':(7412402,16),'SHIFT':(7412403,8)}
def make(stage,f,b):
 root=roots[stage][0];mode='dev' if stage=='DEV' else 'confirm';r=np.random.default_rng([root,f,b,71]);a=full_base(mode,root,f,b,stage=='SHIFT');mother=a['mother'];par=a['params'];T=len(mother);sg=par['polarity'];w=par['reg_width'];out={k:(v['x'],v['label'],v['events']) for k,v in a['variants'].items()}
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
 if stage=='SHIFT':L=[round(t*(.9 if i<10 else 1.1)) for i,t in enumerate(L)]
 def loc(i):return sum(L[:i])+L[i]//2+par['jitter'][i]-w//2
 p,q=loc(7),loc(12);weak[loc(3)+33]+=sg*.09;weak[p:p+w]-=sg*NORMAL*pulse(w);weak[q:q+w]-=sg*NORMAL*pulse(w);weak[q+12:q+12+w]+=sg*NORMAL*pulse(w);j=loc(17)+28;h=2+b%4;weak[j:j+h]+=sg*.09*pulse(h);put('D3',weak,normal,[[loc(3)+33],[p],[q,q+12],[j]])
 n=[300,600,900,1200][(f+b)%4];g=[60,120,240][b%3];p=int(r.integers(300,T-n-300));q=p+n;u=p+(n-g)//2;v=u+g;kind=(f+b//4)%4;x=mother.copy();slice0=x[p:q].copy()
 x[p:q]=[slice0+.14*sg,.5+.4*(slice0-.5),np.interp(np.arange(n)*1.5%n,np.arange(n),slice0)+sg*.001,slice0+r.normal(0,.08,n)][kind]
 z=x.copy();z[u:v]=mother[u:v];assert np.array_equal(np.flatnonzero(x!=z),np.arange(u,v));put('D4',x,mother,[[p,q]]);put('D5',z,mother,[[p,u],[v,q]])
 assert [len(runs(out['D'+str(i)][1])) for i in [0,1,2,4,5]]==[12,6,0,1,2] and np.any(out['D3'][1]);return out,na,digest(mother)
def run(stage):
 root,n=roots[stage];base=P/stage;assert not base.exists();base.mkdir();(base/'x').mkdir();(base/'truth').mkdir();seen=set();hist={}
 for path in list(Path.home().glob('vlm-par-v*/private/synth/*/digests.json'))+list(P.glob('*/digests.json')):
  t=load(path);seen.update(t['exact']);seen.update(t['rounded']);hist[sha(path)]=len(t['exact'])
 if stage!='DEV':
  f=load(O/'freeze.json');assert f['status']=='FROZEN' and all(sha(Path('code')/p)==h for p,h in f['artifacts_to_fill_before_freeze']['code_hashes'].items())
 files={};labels={};seen2=set();counts=[];meta={};rng=np.random.default_rng([root,513]);ids=iter(rng.permutation(4*n*14))
 for i in range(4):
  for b in range(n):
   v,na,m=make(stage,i,b)
   for name,(x,y,physical) in v.items():
    k='s%05d'%next(ids);pair={digest(x),digest(x,6)};assert not pair&(seen|seen2);seen2.update(pair);p=base/'x'/(k+'.npy');np.save(p,x);files[k]=sha(p);q=base/'truth'/(k+'.npz');atomic(q,y=y.astype('i1'));labels[k]=dict(family=i,base=b,variant=name,sha=sha(q),physical=physical,mother=m,na=na,events=len(runs(y)))
 assert len(files)==4*n*14;save(base/'truth.json',labels);save(base/'digests.json',dict(exact=sorted(seen2),rounded=[]));save(base/'input.json',files)
 with tarfile.open(base/'x.tar','w') as t:
  for k in sorted(files):t.add(base/'x'/(k+'.npy'),arcname=k+'.npy')
 save(O/(stage+'_input.json'),dict(root=root,files=len(files),input=sha(base/'input.json'),archive=sha(base/'x.tar'),truth=sha(base/'truth.json'),history=hist,time=stamp()));print('SEALED',stage,len(files),stamp())
if __name__=='__main__':run(sys.argv[1])
