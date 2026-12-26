from pipeline import *
import readout as rd
root=P('private/OLD');out=root/'pred7';pins=load('out/input_129.json')['files'];maps=load('out/OLD_maps.json')['files']
def align(st,v,T,offset):
 z=np.zeros(T);n=z.copy()
 for a,x in zip(st,v):
  l=int(a)+offset;u=max(0,l);r=min(T,l+60);z[u:r]+=x[u-l:r-l];n[u:r]+=1
 ok=n>0;z[ok]/=n[ok];return z,ok
def tests():
 for p in range(4):
  v=np.eye(60);st=np.arange(60)*60+p;T=3604;z,ok=align(st,v,T,0);assert np.array_equal(np.flatnonzero(z),st+np.arange(60)) and ok.sum()==3600 and not ok[-1]
  wrong,_=align(st,v,T,-2*p);assert not wrong[-1]
 return 240
def one(k):
 p=P('private/inputs')/(k+'.json');q=root/'maps'/(k+'.npz');assert sha(p)==pins[k] and sha(p.with_suffix('.npz'))==load(p)['sha'] and sha(q)==maps[k]['sha']
 with np.load(p.with_suffix('.npz')) as a,np.load(q) as b:z=dict(a);g=dict(b)
 d=z['d'];T=len(d);st=z['s60'];f,c=features(z);assert np.array_equal(st,g['s60']);raw=rank(g['w60']);A={'BASE':f,'NATIVE':raw};m=lambda xs:np.median(xs,axis=0)
 def layer(key):return rank(rd.stitch(rd.columns(g[key],60),st,T,60))
 a,b,last=[layer('layer'+str(i)) for i in [4,8,12]];A.update(EARLY=a,MIDDLE=b,LAST=last,MED=m([a,b,last]),NO4=m([b,last]),NO8=m([a,last]),NO12=m([a,b]),SHIFT=m([np.roll(a,T//2),b,last]),FIXED=m([layer('fixed4'),layer('fixed8'),last]))
 common=np.ones(T,bool);phase={}
 for mode,mult in [('PHASE',0),('WRONG',-2)]:
  vv=[raw];seen=np.ones(T,bool)
  for i in (1,2,3):
   s=g['p'+str(i)];assert np.array_equal(st[st+i+60<=T]+i,s);v,ok=align(s,rd.columns(g['phase'+str(i)],60),T,i*mult);seen&=ok;v[ok]=rank(v[ok]);vv.append(v)
  phase[mode]=np.where(seen,m(vv),raw)
  if not mult:common=seen
 # Same four reference subsets (first half of each independent balanced split), no re-encoding.
 ref=[rank(rd.stitch(rd.columns(np.tile(x[:,None,:],(1,15,1)),60),st,T,60)) for x in g['halves'][::2]]
 phase['REF4']=m(ref);A.update({name:np.where(common,v,raw) for name,v in phase.items()});scores={};boxes={};h=hcurve(d,'Bi');ctx=context(d,f,c);pp=parents(ctx,h,bounds(h>thresh(h,.1)),'.1');seeds=[entry(w.i,w.a,w.b,choose(ctx,w,'SPREAD',len(w.p2)),d) for w in pp]
 for name,v in A.items():
  ctx.f=v;boxes['K_'+name]=[entry(w.i,w.a,w.b,choose(ctx,w,'SPREAD',len(w.p2)),d) for w in pp];u,r=updates(d,v,c);scores[name]=d+u-r;assert [len(x[4]) for x in boxes['K_'+name]]==[len(x[4]) for x in seeds]
 for name in ['RAW','DUAL','PHASE','WRONG','REF4']:
  proxy=z if name in ('RAW','DUAL') else dict(s60=st,dual=np.asarray([A[name][s:s+60] for s in st]));mode='RAW' if name=='RAW' else 'DUAL';rows=next(r for tag,r,_ in dual_arms(proxy,seeds) if tag==mode)
  if name not in ('RAW','DUAL'):
   for j,(i,l,r,p,ss,old) in enumerate(rows):
    v=[t if common[x] and common[t] else x for x,t in zip(old,ss)];rows[j]=(i,l,r,v[old.index(seeds[j][3])],v,old)
  boxes['REFINE_'+name]=rows
 assert boxes['K_BASE']==seeds;dest=out/(k+'.npz');np.savez(dest,**scores);j=dest.with_suffix('.json');save(j,dict(rows=boxes,common=int(common.sum()),T=T,original=len(st),extra=int(g['images'])-len(st),sha=sha(dest)));return k,sha(j)
if __name__=='__main__':
 assert sha('out/OLD_maps.json')=='578a7e712d096f1446bafd55386cde9dda656c3e817b31252be9f9e217f56f5c' and set(pins)==set(maps);out.mkdir();cases=tests();print('IMPULSE',cases);sig=dict(code=codeid(),probe=sha(__file__),maps=sha('out/OLD_maps.json'),time=time.time());save('out/probe_lock.json',sig)
 with get_context('fork').Pool(4) as pool:files=dict(pool.imap_unordered(one,pins))
 assert len(files)==129;save('out/probe_pred.json',dict(files=files,time=time.time(),lock=sha('out/probe_lock.json')));print('DONE',len(files))
