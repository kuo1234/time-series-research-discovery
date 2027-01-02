from common import *
import tarfile,io,readout as rd

def robust(h):
 m=np.median(h,axis=1,keepdims=True);return (h-m)/np.maximum(.001,1.4826*np.median(abs(h-m),axis=1,keepdims=True))
def cellids(st,T):
 i=np.searchsorted(st+60,np.arange(T),'right');return i,(np.arange(T)-st[i])//4

def real(k):
 p=old/'private/inputs'/(k+'.json');assert sha(p)==pins[k] and sha(p.with_suffix('.npz'))==load(p)['sha'];return readz(p.with_suffix('.npz'))
def error(q,v):
 return dict(exact=np.array_equal(q,v),mae=float(np.abs(q-v).mean()),maximum=float(np.abs(q-v).max()),corr=float(np.corrcoef(q.flatten(),v.flatten())[0,1]) if np.ptp(q)*np.ptp(v)>0 else float(np.array_equal(q,v)))

def rebuild(g,k):
 st=g['s60'];T=int(st[-1]+60);n=len(st);assert np.array_equal(st,np.unique(np.r_[np.arange(0,T-59,60),T-60]));i,c=cellids(st,T);h=robust(g['halves']);assert h.shape==(8,n,15) and g['valid'].all()
 def stitch(key,w=60):return rd.stitch(rd.columns(g[key],w),g['s'+str(w)],T,w)
 z=dict(dual=g['dual'],s60=st,native=stitch('x60'),qstable=np.sort(h,axis=0)[1][i,c],hz=h,embed=g['embed'])
 for name in ['layer4','layer8','layer12','fixed4','fixed8','patch4']:z[name]=stitch(name)
 for nm in ['ref4','ref12','refconv','neg']:
  ids=g[nm];assert ids.shape==(n,15,8) and (abs(st[ids]-st[:,None,None])>=60).all() and (np.diff(np.sort(ids,axis=2),axis=2)>0).all();z[nm]=ids
 for nm in ['4','12']:
  a,b,v,w=g['contrast'+nm].astype(float).transpose(2,0,1);z['z'+nm]=np.minimum(v,w)[i,c];z['full'+nm]=b[i,c];z['a'+nm]=a[i,c]
 stat={}
 if k.startswith('u'):
  base=real(k);assert np.array_equal(base['s60'],st);stat['native']=error(z['native'],base['w60']);stat['stable']=error(z['qstable'],base['stable']);
  if 'dual' in base:
   stat['dual']=error(z['dual'],base['dual']);g0=old/'private/OLD/maps'/(k+'.npz');assert sha(g0)==bridge[k]['sha'];h0=readz(g0);stat['same_device']={nm:error(h0[nm].astype(float),g[nm].astype(float)) for nm in ['x60','layer4','layer8','layer12']};f,b=features(base);d=base['d'];ctx=context(d,f,b);sm=hcurve(d,'Bi');pp=parents(ctx,sm,bounds(sm>thresh(sm,.1)),'0.1');rows=[entry(w.i,w.a,w.b,choose(ctx,w,'SPREAD',len(w.p2)),d) for w in pp];v=[[s for t in rr for s in t[4]] for obj in [z,base] for name,rr,_ in dual_arms(obj,rows) if name=='DUAL'];stat.update(slots=len(v[0]),shift_disagree=sum(l!=r for l,r in zip(*v)))
 else:
  z.update(w60=z['native'],stable=z['qstable'],w240=stitch('x240',240))
  if T>=2640:z['w480']=stitch('x480',480)
  z['d']=rd.fuse([z[name] for name in ['w480','w240','w60'] if name in z]);assert np.isfinite(z['d']).all()
 return z,stat

def process(stage):
 d=B/stage;cert=wait(O/(stage+'_input.json'));p=B/'gpu3'/(stage+'.json');t0=time.monotonic()
 while not p.exists():
  assert not p.with_suffix('.failed.json').exists() and time.monotonic()-t0<86400,stage
  time.sleep(15)
 time.sleep(3);r=load(p);archive=p.with_suffix('.tar');assert sha(archive)==r['archive'] and r['code']==sha('code/gpu3.py' if stage=='DEV3' else 'code/confirmgpu.py') and sha(d/'input.json')==cert['input'];jobs=load(d/'input.json');assert len(jobs)==cert['files'] and set(jobs)==set(r['records']);maps=d/'maps';maps.mkdir(exist_ok=True);recs={}
 with tarfile.open(archive,'r:') as tb:
  assert len(tb.getmembers())==len(jobs)
  for k,v in sorted(jobs.items()):
   inp=r['records'][k];assert inp['input']==v and inp['code']==r['code'];m=tb.getmember(k+'.npz');assert m.isfile() and 0<m.size<800000000
   data=tb.extractfile(m).read();assert hashlib.sha256(data).hexdigest()==inp['sha'];g=readz(io.BytesIO(data));del data
   z,stat=rebuild(g,k);dest=maps/(k+'.npz');assert not dest.exists();np.savez(dest,**z);recs[k]=dict(sha=sha(dest),cost=inp,T=int(g['s60'][-1]+60),views=len(g['s60']),image=str(g['image_digest']),indices=str(g['index_digest']),bytes=dest.stat().st_size,**stat);del g,z
   if len(recs)%50==0:print(stage,len(recs),stamp())
 if stage=='OLD':
  assert sum(j['slots'] for j in recs.values())==1772;print('BRIDGE',sum(j['dual']['exact'] for j in recs.values()),sum(j['shift_disagree'] for j in recs.values()),max(j['dual']['maximum'] for j in recs.values()))
 dump(O/(stage+'_maps.json'),dict(files=recs,code=sha(__file__),input=sha(O/(stage+'_input.json')),gpu=sha(p),time=stamp()));print('READY',stage,len(recs),stamp())
if __name__=='__main__':
 assert sha(old/'out/input_870.json')=='2de072d446e315850cd24e26eef2305cb1bfe6bbe248281e98a50fb8357c11e2' and sha(old/'out/OLD_maps.json')=='578a7e712d096f1446bafd55386cde9dda656c3e817b31252be9f9e217f56f5c';pins=load(old/'out/input_870.json')['files'];bridge=load(old/'out/OLD_maps.json')['files']
 for stage in sys.argv[1:]:process(stage)
