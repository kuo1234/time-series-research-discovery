import hashlib,os,sys,time,io,json,tarfile
from pathlib import Path as P
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NX_DEV='cuda',HF_HUB_OFFLINE='1')
def sha(p):
    with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def read(p,h):
    assert sha(p)==h;return json.loads(P(p).read_bytes())
assert __debug__
config=read('freeze.json',sys.argv[1]);assert all(sha(p)==h for p,h in config['code'].items())
tasks=read('gpu.json',config['gpu']);assert len(tasks)==20
sys.path.insert(0,str(P(__file__).resolve().parent));import stream,compact
code=P('../vec870/code');assert sha(code/'eng.py')=='e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee' and sha(code/'frame.npy')=='276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
assert sha('../clip.safetensors')=='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
import numpy as np,torch,open_clip
sys.path.append(str(code.resolve()));import eng
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.60);assert torch.cuda.mem_get_info()[0]>5*1024**3
start=time.monotonic();net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True
blocks=net.visual.transformer.resblocks;assert len(blocks)==12
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
paper=eng.frame().cpu().numpy();cache={};t0=time.monotonic()
@torch.inference_mode()
def render(x,normalized,t):
    z=x if normalized else eng.own(x);st=eng.starts_of(len(z),60,60,tail=True);rh=hashlib.sha256();ask=[];images={}
    for p in t['ask']:
        i=int(np.searchsorted(st+60,p,side='right'));ask.append((i,int(p-st[i])))
    need={i for i,j in ask}
    for j in range(0,len(st),64):
        a=st[j:j+64];im=eng.raster(torch.as_tensor(z[a[:,None]+np.arange(60)].astype('f'),device='cuda')).cpu().numpy();rh.update(im.tobytes())
        for r in range(len(im)):
            if j+r in need:images[j+r]=im[r].copy()
    assert rh.hexdigest()==t['image'] and all(0<=j<60 for i,j in ask)
    return images,ask
pins={'OLD':'1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9','OVER':'889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3','REST':'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d'}
ans={};cnt=0
for stage,pin in pins.items():
    d=P('../vit_parallel2/data')/stage;s=read(d/'seal.json',pin);keys=read(d/'input.json',s['input']);assert sha(d/'x.tar')==s['archive']
    with tarfile.open(d/'x.tar') as tf:
        for k,t in tasks.items():
            if t['stage']!=stage:continue
            b=tf.extractfile(t['key']+'.npy').read();assert hashlib.sha256(b).hexdigest()==t['hash']==keys[t['key']]
            cache[k]=render(np.load(io.BytesIO(b),allow_pickle=False),s['normalized'],t);cnt+=len(cache[k][1])
    print('DONE',len(ans),cnt)
assert cache.keys()==tasks.keys() and cnt==70
@torch.inference_mode()
def process(model):
    torch.cuda.synchronize();t=time.monotonic();z={k:model.response(*args) for k,args in cache.items()};torch.cuda.synchronize()
    return z,time.monotonic()-t
quick=compact.Features(net,paper);fast,ft=process(quick);quick.close()
model=stream.Features(net,paper);ref,rt=process(model)
assert quick.views==model.views and quick.masked==model.masked==cnt
names=['L4','L8','L12','PIX'];slow={k:[{a:r[a] for a in names} for r in rows] for k,rows in ref.items()}
err=max(abs(r[a]-v[a]) for k,z in fast.items() for r,v in zip(z,slow[k],strict=True) for a in names)
# Standard path hook stays installed; avoid timing contamination: no warm repeats or speedup claim.
bill=dict(views=model.views,masked=cnt,compact_s=ft,full_s=rt,peak_bytes=torch.cuda.max_memory_allocated(),max_error=err,max_qk_cos=model.cos)
assert all(sha(p)==h for p,h in config['code'].items());print(bill)
with open('features.json','x') as f:json.dump(dict(pin=sys.argv[1],fast=fast,ref=slow,bill=bill),f,sort_keys=True,allow_nan=False)
print('SEALED',sha('features.json'))
