import os,sys,time,hashlib,json,tarfile,subprocess as sp,io
from pathlib import Path as P
import numpy as np,torch,open_clip
from types import SimpleNamespace
from torch.nn.functional import normalize
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,sort_keys=True,allow_nan=False))
cache=P('../vec870/code')
for file,h in [('af350.py','a2b4655f92cee59614c4491960c9efd93077384a6776350544e328ce4d548c36'),('eng.py','e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee'),('frame.npy','276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9')]:assert sha(cache/file)==h
sys.path.append(str(cache.resolve()));import eng,af350 as af
assert sha('../clip.safetensors')=='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.81);net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True;eng._M=SimpleNamespace(model=net);layers=len(net.visual.transformer.resblocks);assert layers==12
print('GPU_READY',torch.__version__,open_clip.__version__,layers,torch.cuda.get_device_name())
def encode(x,st,w,probe=False):
 tok=torch.empty(len(st),225,896,dtype=torch.float16);res={};hooks=[]
 def hook(i):return lambda mod,inputs,y:res[i].append(y[:,1:].detach().half().cpu())
 if probe:
  for i in [4,8,12]:res[i]=[];hooks.append(net.visual.transformer.resblocks[i-1].register_forward_hook(hook(i)))
 try:af.encode(x,st,w,tok,bs=64)
 finally:
  for h in hooks:h.remove()
 return tok,{i:torch.cat(v) for i,v in res.items()}
def maps(tok,st,w,idx,layer=False,fixed=None):
 n=len(st);r=eng.ref_ids(n,1500);bad=abs(st[:,None]-st[r][None,:])<w
 if not layer:mu,W=af.fit(tok)
 def f(t):
  x=t.cuda().float();return normalize(x if layer else (x-mu)@W,dim=-1).half()
 bank=torch.cat([f(tok[r[i:i+128]]) for i in range(0,len(r),128)]);rng=np.random.default_rng([20261227,idx]);halves=[];grids=[];matches=[];constrained=[]
 if w==60 and not layer:
  masks=np.ones((8,n,len(r)),bool)
  for rep in range(4):
   for i in range(n):
    ids=rng.permutation(np.flatnonzero(~bad[i]));m=len(ids)//2;assert m>0;masks[2*rep,i,ids[:m]]=False;masks[2*rep+1,i,ids[m:2*m]]=False
 for i in range(0,n,16):
  sl=slice(i,i+16);q=f(tok[sl]);v=af.nearest(q,bank);mask=torch.as_tensor(bad[sl],device='cuda');assert (~mask).any(1).all()
  score=lambda m:af.x30(v,m,(1,3,10))[0].half().cpu().numpy();grids.append(score(mask))
  if layer:
   cnt=torch.ceil((~mask).sum(1).float()*.3).long();num=int(cnt.max());ind=v.masked_fill(mask[:,None],torch.inf).topk(num,dim=-1,largest=False).indices
   if fixed is not None:
    vals=v.gather(-1,fixed[i//16].cuda());keep=torch.arange(num,device='cuda')<cnt[:,None,None];constrained.append(((vals*keep).sum(-1)/cnt[:,None]).half().cpu().numpy())
   else:matches.append(ind.cpu())
  elif w==60:halves.append(np.stack([score(torch.as_tensor(m[sl],device='cuda')) for m in masks]))
 g=np.concatenate(grids);assert np.isfinite(g).all();out={'grid':g}
 if halves:out['halves']=np.sort(np.concatenate(halves,1).astype(float).reshape(8,n,15,15),2)[:,:,-4:].mean(2)
 if constrained:out['fixed']=np.concatenate(constrained)
 return out,matches
@torch.no_grad()
def run(k,x,probe):
 t=time.monotonic();z=eng.own(x);n=len(z);o={};idx=int(k[1:]);enc=0
 for w in ([60] if probe else [60,240]+([480] if n>=2640 else [])):
  st=eng.starts_of(n,w,120 if w==480 else 60,tail=True);tok,blocks=encode(z,st,w,probe);enc+=len(st);g,_=maps(tok,st,w,idx);o['s'+str(w)]=st;o['x'+str(w)]=g['grid']
  if w==60:o['halves']=g['halves']
  if probe:
   fixed=None
   for i in [12,4,8]:
    assert blocks[i].shape==tok.shape;res,inds=maps(blocks[i],st,w,idx,True,fixed);o['layer'+str(i)]=res['grid']
    if i==12:fixed=inds
    else:o['fixed'+str(i)]=res['fixed']
   for p in [1,2,3]:
    ss=st[st+p+60<=n]+p;tk,_=encode(z,ss,60);enc+=len(ss);o['p'+str(p)]=ss;o['phase'+str(p)]=maps(tk,ss,60,idx)[0]['grid']
 o.update(seconds=time.monotonic()-t,images=enc);return o
host=sys.argv[1]
def cmd(*args):sp.run(args,timeout=300,check=True)
def pull(path,out):cmd('scp','-q','-oBatchMode=yes',host+':vit_parallel1/'+path,str(out))
def process(stage):
 src=P('data')/stage;src.mkdir(exist_ok=True);dest=P('out')/stage;dest.mkdir(exist_ok=True);manifest=src/'seal.json';pull('out/'+stage+'_input.json',manifest);s=json.loads(manifest.read_bytes());pull('private/'+stage+'/input.json',src/'input.json');pull('private/'+stage+'/x.tar',src/'x.tar');assert sha(src/'input.json')==s['input'] and sha(src/'x.tar')==s['archive'];jobs=json.loads((src/'input.json').read_bytes());records={};probe=stage=='OLD';digest=sha(__file__)
 with tarfile.open(src/'x.tar') as tb:
  for k,h in sorted(jobs.items()):
   assert k[0] in 'su' and k[1:].isdigit();p=dest/(k+'.npz');q=p.with_suffix('.json');b=tb.extractfile(k+'.npy').read();assert hashlib.sha256(b).hexdigest()==h
   if not q.exists():
    arr=run(k,np.load(io.BytesIO(b),allow_pickle=False),probe);np.savez(p,**arr);save(q,dict(code=digest,input=h,sha=sha(p),images=arr['images'],seconds=arr['seconds']))
   r=json.loads(q.read_bytes());assert r['sha']==sha(p) and r['input']==h and r['code']==digest;records[k]=r
   if len(records)%10==0 or len(records)==1:print(stage,len(records),time.time())
 archive=P('out')/(stage+'.tar');seal=archive.with_suffix('.json')
 with tarfile.open(archive,'w') as t:
  for k in sorted(records):t.add(dest/(k+'.npz'),arcname=k+'.npz')
 save(seal,dict(code=digest,archive=sha(archive),records=records,layers=layers,device=torch.cuda.get_device_name(),torch=torch.__version__,peak=torch.cuda.max_memory_allocated()))
 for f in [archive,seal]:cmd('scp','-q','-oBatchMode=yes',str(f),host+':vit_parallel1/private/gpu/')
 print('DONE',stage,len(records),time.time())
for stage in sys.argv[2:]:process(stage)
