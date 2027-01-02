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
# Whole-image readouts. No patch scores or reference retrieval.
import re
host,stage=sys.argv[1:];assert stage=='DEV3'
remote=host+':vit_parallel3/private/global3/'
root=P('data')/stage;out=P('global3');out.mkdir(exist_ok=True)
assert (P('out3')/(stage+'.json')).is_file()
s=json.loads((root/'seal.json').read_bytes());assert sha(root/'input.json')==s['input'] and sha(root/'x.tar')==s['archive']
@torch.inference_mode()
def embed(batch):
 result=[]
 for x in batch.split(64):
  with torch.autocast('cuda',dtype=torch.float16):
   v=net.encode_image(x[:,None].expand(-1,3,-1,-1))[0]
  assert v.ndim==2 and len(v)==len(x) and torch.isfinite(v).all() and (v.norm(dim=-1)>0).all()
  result.append(normalize(v.float(),dim=-1))
 return torch.cat(result)
blank=eng.frame().reshape(1,240,240);ref=embed(blank)
def take(x):return x.reshape(-1,240,8,30)
def seam(x):
 y=x.clone()
 for a in range(30,240,30):y[:,:,a-1:a+1]=blank[:,:,a-1:a+1]
 return y
def swap(x,j):
 y=x.clone();a=j*30;y[:,:,a:a+30]=x[:,:,a+30:a+60];y[:,:,a+30:a+60]=x[:,:,a:a+30];return y
def observe(im):
 batch=[]
 for x,template in [(im,blank),(im.flip(-1),blank.flip(-1))]:
  batch.append(x)
  for j in range(8):
   y=x.clone();take(y)[:,:,j]=take(template)[:,:,j];batch.append(y)
  batch.extend(swap(x,j) for j in range(7))
 for j in range(8):
  y=blank.expand_as(im).clone();take(y)[:,:,j]=take(im)[:,:,j];batch.append(y)
 batch.append(seam(im));batch.extend(seam(swap(im,j)) for j in range(7))
 for j in range(8):
  y=im.clone();take(y)[:,:,j]=take(im)[:,:,j].flip(-1);batch.append(y)
 assert len(batch)==56
 a=embed(torch.cat(batch)).reshape(56,len(im),-1)
 def dist(b,c):return (1-(b*c).sum(-1)).T.contiguous().cpu().numpy().astype(float)
 def adjacent(x):return np.column_stack((x[:,0],(x[:,1:]+x[:,:-1])/2,x[:,-1]))
 e=dist(a[0],a[1:9]);ef=dist(a[16],a[17:25])[:,::-1];b=adjacent(dist(a[0],a[9:16]));bf=adjacent(dist(a[16],a[25:32]))[:,::-1]
 return dict(R3=e,R3_FLIP=(e+ef)/2,R3_ONLY=dist(ref,a[32:40]),R3_SHIFT=np.roll(e,4,axis=1),R4=b,R4_FLIP=(b+bf)/2,R4_SEAM=adjacent(dist(a[40],a[41:48])),R4_WITHIN=dist(a[0],a[48:56]),R4_SHIFT=np.roll(b,4,axis=1))
def compute(x):
 z=eng.own(x);T=len(z);assert T>=240;st=eng.starts_of(T,240,120,tail=True);assert len(np.unique(st))==len(st);ix=st[:,None]+np.arange(240);bins=np.minimum(7,np.arange(240)*8//239);n=np.bincount(ix.ravel(),minlength=T);assert n.min()>=1
 v=observe(eng.raster(torch.as_tensor(z[ix],device='cuda',dtype=torch.float32)));scores={k:np.bincount(ix.ravel(),weights=q[:,bins].ravel(),minlength=T)/n for k,q in v.items()};assert all(np.isfinite(t).all() and t.shape==(T,) for t in scores.values());return scores,len(st)
start=time.monotonic();torch.cuda.reset_peak_memory_stats();blank_test=observe(blank);maximum={n:float(np.abs(x).max()) for n,x in blank_test.items()};print('EMPTY_CONTROLS',maximum);assert all(maximum[n]<1e-4 for n in maximum if n.startswith('R3')),maximum
periodic=observe(eng.raster(torch.tensor(.5+.17*np.sin(np.arange(240)*2*np.pi/30),device='cuda')[None]));records={};frames=0
with tarfile.open(root/'x.tar') as inp:
 for k,h in sorted(json.loads((root/'input.json').read_bytes()).items()):
  assert re.fullmatch('s[0-9]{5}',k);raw=inp.extractfile(k+'.npy').read();assert hashlib.sha256(raw).hexdigest()==h;t=time.monotonic();scores,n=compute(np.load(io.BytesIO(raw),allow_pickle=False));f=out/(k+'.npz');assert not f.exists();np.savez(f,**scores);frames+=56*n;records[k]=dict(input=h,sha=sha(f),seconds=time.monotonic()-t,windows=n,images=56*n)
  if len(records)%10==0 or len(records)==1:print(len(records),frames,time.monotonic()-start)
p=out/'DEV3.tar'
with tarfile.open(p,'x') as a:
 for k in records:a.add(out/(k+'.npz'),arcname=k+'.npz')
q=out/'DEV3.json';save(q,dict(code=sha(__file__),archive=sha(p),records=records,seconds=time.monotonic()-start,images=frames+113,peak=torch.cuda.max_memory_allocated(),blank=maximum,blank_bands={k:v.tolist() for k,v in blank_test.items()},periodic={k:v.tolist() for k,v in periodic.items()}))
for f in (p,q):sp.run(['scp','-q','-oBatchMode=yes',str(f),remote+f.name],check=True)
print('DONE',frames,len(records))
