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
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.81);net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True;eng._M=SimpleNamespace(model=net);layers=len(net.visual.transformer.resblocks);assert layers==12
print('GPU_READY',torch.__version__,open_clip.__version__,layers,torch.cuda.get_device_name())
conv=net.visual.conv1
assert conv.kernel_size==conv.stride==(16,16) and conv.bias is None
G=conv.weight.detach().cpu().double().sum(1).reshape(896,256).numpy();basis=np.tile(np.eye(16),(16,1));dual,_,rank,svals=np.linalg.lstsq(G.T,basis,rcond=1e-9)
assert rank==256 and abs(G.T@dual-basis).max()<1e-6
blank=G.sum(1);pitch=240/59;centers=np.arange(60)*pitch
assert np.array_equal(np.minimum((centers//16).astype(int),14),np.arange(60)//4)
box=np.maximum(0,np.minimum(np.arange(240)+1,centers[:,None]+pitch)-np.maximum(np.arange(240),centers[:,None]-pitch));box/=box.sum(1,keepdims=True)
def stripe(v):
 # n,15,15,896 conv channels -> n,240 projected ink columns
 return ((15*blank-v.astype(float).sum(1))@dual).reshape(-1,240)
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
import gc,tempfile,re
# Rows in a reference bank are in increasing view-start order. Similarity is
# averaged over all unmasked same-location patches, not pooled CLS tokens.
def neighbours(query,refs,bad):
 b=len(query);m=len(refs);q=query.view(b,15,15,896);r=refs.view(m,15,15,896)
 cols=torch.stack([q[:,:,c].reshape(b,-1)@r[:,:,c].reshape(m,-1).T for c in range(15)],1).float()
 mask=(torch.arange(15)[:,None]-torch.arange(15)[None,:]).abs()>1
 sim=(mask.to('cuda',dtype=torch.float)@cols)/mask.sum(1).to('cuda')[:,None]/15
 best=sim.masked_fill(bad[:,None],-torch.inf).argsort(dim=-1,descending=True,stable=True)[:,:,:8]
 worst=sim.masked_fill(bad[:,None],torch.inf).argsort(dim=-1,stable=True)[:,:,:8]
 return best,worst

def contrasts(query,refs,ix):
 b=len(query);m=len(refs);q=query.view(b,15,15,896).transpose(1,2);r=refs.view(m,15,15,896).transpose(1,2);c=torch.arange(15,device='cuda')[None,:,None]
 rr=r[ix,c];h=torch.cat([q[:,:,None],rr],2).permute(0,1,3,2,4).contiguous();sim=h@h.transpose(-1,-2)
 d=(1-sim.float()).topk(4,dim=2).values.mean(2)
 def contrast(indices):
  sub=d[:,:,indices,:][:,:,:,indices];med=lambda v:v.sort(-1).values[...,(v.size(-1)-1)//2:v.size(-1)//2+1].mean(-1)
  a=med(sub[:,:,0,1:]);t=sub[:,:,1:,1:];n=len(indices)-1;t=med(t[:,:,~torch.eye(n,device='cuda',dtype=torch.bool)].view(b,15,n,n-1));u=med(t);return a,(a-u)/(1.4826*med(abs(t-u[...,None]))+.01)
 a,z=contrast(list(range(9)));return torch.stack([a,z,contrast([0,1,3,5,7])[1],contrast([0,2,4,6,8])[1]],-1).cpu().numpy()

def encode(z,st,tmp):
 n=len(st);keys=['conv','4','8','12','native'];arrays={};buf={};hooks=[];loads=[];rh=hashlib.sha256()
 for key in keys:
  if n<=1200:arrays[key]=torch.empty(n,225,896,dtype=torch.float16)
  else:arrays[key]=torch.from_numpy(np.memmap(P(tmp)/(key+'.dat'),mode='w+',shape=(n,225,896),dtype=np.float16))
 def layer(k):return lambda mod,arg,x:buf.update({k:x[:,1:].detach()})
 for i in (4,8,12):hooks.append(net.visual.transformer.resblocks[i-1].register_forward_hook(layer(str(i))))
 hooks.append(conv.register_forward_hook(lambda m,a,x:buf.update(conv=x.permute(0,2,3,1).reshape(len(x),225,896))))
 try:
  for a in range(0,n,64):
   t=st[a:a+64];im=eng.raster(torch.as_tensor(z[t[:,None]+np.arange(60)].astype('f'),device='cuda'));rh.update(im.cpu().numpy().tobytes())
   with torch.autocast('cuda',dtype=torch.float16):buf['native']=net.encode_image(im[:,None].expand(-1,3,-1,-1))[1]
   for k in keys:
    x=buf.pop(k);assert torch.isfinite(x).all();arrays[k][a:a+len(t)]=x.half().cpu()
   loads.append(stripe(arrays['conv'][a:a+len(t)].numpy().reshape(-1,15,15,896))@box.T)
 finally:
  for h in hooks:h.remove()
 return arrays,np.concatenate(loads),rh.hexdigest()

def layers_for(toks,st):
 n=len(st);r=eng.ref_ids(n,1500);z={};tr=hashlib.sha256();ar=torch.arange(15,device='cuda');norm=lambda x:normalize(x.cuda().float(),dim=-1).half()
 for name in ['12','4','8','conv']:
  tok=toks[name];bank=torch.cat([norm(tok[r[i:i+64]]) for i in range(0,len(r),64)]);parts={}
  def add(k,x):parts.setdefault(k,[]).append(x.cpu().numpy() if torch.is_tensor(x) else x)
  if name=='12':
   # temporary reference indices live on disk, per file only
   tmp=tempfile.TemporaryDirectory(dir='data')
  for a in range(0,n,8):
   sl=slice(a,a+8);q=norm(tok[sl]);bad=torch.as_tensor(abs(st[sl,None]-st[r][None])<60,device='cuda');valid=(~bad).sum(1)>=8;b=len(q);path=P(tmp.name)/str(a)
   if name!='8':
    nn,neg=neighbours(q,bank,bad);assert not bad[:,None].expand(-1,15,-1).gather(-1,nn)[valid].any();add('ref'+name,r[nn.cpu().numpy()].astype('i4'))
    if name=='4':
     add('neg',r[neg.cpu().numpy()].astype('i4'));add('valid',valid);add('embed',normalize(q.float().view(b,15,15,896).mean(1).reshape(b,-1),dim=-1).half())
    if name in ('4','12'):add('contrast'+name,contrasts(q,bank,nn))
   if name=='conv':continue
   if name=='12':d,m=eng.dist_block(q,bank,rb=128)
   else:d=af.nearest(q,bank,rb=128)
   add('layer'+name,af.x30(d,bad,(1,3,10))[0].half())
   cnt=torch.ceil((~bad).sum(1).float()*.3).long();num=int(cnt.max());keep=torch.arange(num,device='cuda')<cnt[:,None,None]
   if name=='12':
    indices=d.masked_fill(bad[:,None],torch.inf).topk(num,dim=-1,largest=False).indices;patch=m.gather(-1,indices);arr=torch.stack([indices.short(),patch]).cpu().numpy();tr.update(arr.tobytes());np.save(str(path)+'.npy',arr);del m
   else:
    inds,pats=torch.as_tensor(np.load(str(path)+'.npy'),device='cuda').long();assert not (bad[:,None].expand(-1,225,-1).gather(-1,inds)&keep).any();add('fixed'+name,((d.gather(-1,inds)*keep).sum(-1)/cnt[:,None]).half())
    if name=='4':
     fixed=torch.zeros_like(d[:,:,0]);
     for t in range(0,num,12):
      block=slice(t,t+12);v=bank[inds[:,:,block],pats[:,:,block]];sim=(q[:,:,None,:]*v).sum(-1,dtype=torch.float32);fixed+=((.5-.5*sim)*keep[:,:,block]).sum(-1)
     add('patch4',(fixed/cnt[:,None]).half())
   if a==0:add('sample'+name,q[:1]);
  for k,v in parts.items():z[k]=np.concatenate(v)
  del bank
 tmp.cleanup();z['index_digest']=tr.hexdigest();return z
@torch.no_grad()
def run(k,x,real,scaled=False):
 torch.cuda.reset_peak_memory_stats();start=time.monotonic();z=x if real or scaled else eng.own(x);T=len(z);idx=int(k[1:]);st=eng.starts_of(T,60,60,tail=True);enc=len(st)
 with tempfile.TemporaryDirectory(dir='data') as tmp:
  toks,loads,images=encode(z,st,tmp);g,_=maps(toks['native'],st,60,idx);o=dict(s60=st,dual=loads,image_digest=images,x60=g['grid'],halves=g['halves']);del toks['native'];o.update(layers_for(toks,st));del toks;gc.collect()
 if not real:
  for w in ([240,480] if T>=2640 else [240]):
   s=eng.starts_of(T,w,60 if w==240 else 120,tail=True);t=torch.empty(len(s),225,896,dtype=torch.float16);af.encode(z,s,w,t,bs=64);enc+=len(s);o['s'+str(w)]=s;o['x'+str(w)]=maps(t,s,w,idx)[0]['grid']
 assert all(o[key].shape==(len(st),225) for key in ('x60','layer4','layer8','layer12','fixed4','fixed8','patch4'));assert all(np.isfinite(v).all() for v in o.values() if not isinstance(v,str));o.update(images=enc,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated());return o
host=sys.argv[1];code=sha(__file__)
def transfer(src,dest,wait=False):
 for i in range(10080 if wait else 5):
  try:
   if not sp.run(['scp','-q','-oBatchMode=yes','-oConnectTimeout=10',str(src),str(dest)],timeout=1800,capture_output=True).returncode:return
  except sp.TimeoutExpired:pass
  time.sleep(20)
 raise IOError('transfer')
def process(stage):
 src=P('data')/stage;src.mkdir(exist_ok=True);dest=P('out3')/stage;dest.mkdir(exist_ok=True);remote=host+':vit_parallel3/';transfer(remote+'out/'+stage+'_input.json',src/'seal.json',True);s=json.loads((src/'seal.json').read_bytes());records={}
 for n,h in [('input.json',s['input']),('x.tar',s['archive'])]:
  p=src/n
  if not p.exists() or sha(p)!=h:transfer(remote+'private/'+stage+'/'+n,p)
  assert sha(p)==h
 jobs=json.loads((src/'input.json').read_bytes());assert len(jobs)==s['files'];print('START',stage,len(jobs))
 with tarfile.open(src/'x.tar') as tb:
  for k,h in sorted(jobs.items()):
   assert re.fullmatch('[su][0-9]+',k);p=dest/(k+'.npz');q=p.with_suffix('.json');b=tb.extractfile(k+'.npy').read();assert hashlib.sha256(b).hexdigest()==h
   if not q.exists():
    arr=run(k,np.load(io.BytesIO(b),allow_pickle=False),s['normalized'],s.get('preprocessed',False));np.savez(p,**arr);save(q,dict(code=code,input=h,sha=sha(p),images=arr['images'],seconds=arr['seconds'],peak=arr['peak']))
   j=json.loads(q.read_bytes());assert j['sha']==sha(p) and j['input']==h and j['code']==code;records[k]=j
   if len(records)%10==0 or len(records)==1:print(stage,len(records),time.time(),j['peak'])
 archive=P('out3')/(stage+'.tar');seal=archive.with_suffix('.json')
 with tarfile.open(archive,'w') as t:
  for k in sorted(records):t.add(dest/(k+'.npz'),arcname=k+'.npz')
 save(seal,dict(code=code,archive=sha(archive),records=records,layers=layers,torch=torch.__version__,clip=open_clip.__version__,size=archive.stat().st_size))
 for p in [archive,seal]:transfer(p,remote+'private/gpu3/'+p.name)
 print('DONE',stage,len(records),time.time())
for stage in sys.argv[2:]:
 try:process(stage)
 except Exception as exc:
  import traceback
  traceback.print_exc();fail=P('out3')/(stage+'.failed.json');save(fail,dict(status='FAILED',code=code,time=time.time(),cause=type(exc).__name__));transfer(fail,host+':vit_parallel3/private/gpu3/'+fail.name)
