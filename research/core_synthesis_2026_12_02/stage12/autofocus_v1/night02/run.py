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
sys.path.insert(0,str(P(__file__).resolve().parent));import stream
code=P('../vec870/code');assert sha(code/'eng.py')=='e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee' and sha(code/'frame.npy')=='276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
assert sha('../clip.safetensors')=='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
import numpy as np,torch,open_clip
sys.path.append(str(code.resolve()));import eng
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.60);assert torch.cuda.mem_get_info()[0]>5*1024**3
start=time.monotonic();net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True
blocks=net.visual.transformer.resblocks;assert len(blocks)==12
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=stream.Features(net,eng.frame().cpu().numpy());t0=time.monotonic()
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
    return model.response(images,ask)
pins={'OLD':'1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9','OVER':'889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3','REST':'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d'}
ans={};cnt=0
for stage,pin in pins.items():
    d=P('../vit_parallel2/data')/stage;s=read(d/'seal.json',pin);keys=read(d/'input.json',s['input']);assert sha(d/'x.tar')==s['archive']
    with tarfile.open(d/'x.tar') as tf:
        for k,t in tasks.items():
            if t['stage']!=stage:continue
            b=tf.extractfile(t['key']+'.npy').read();assert hashlib.sha256(b).hexdigest()==t['hash']==keys[t['key']]
            ans[k]=render(np.load(io.BytesIO(b),allow_pickle=False),s['normalized'],t);cnt+=len(ans[k])
    print('DONE',len(ans),cnt)
assert ans.keys()==tasks.keys() and model.masked==506
real=dict(views=model.views,masked=model.masked);t1=time.monotonic()
assert sha('images.npz')==config['synthetic']
with np.load('images.npz',allow_pickle=False) as data:
    x=data['x'];hint=data['seedpos'];assert x.shape==(120,60) and hint.shape==(120,) and np.isfinite(x).all()
    im=eng.raster(torch.as_tensor(x,device='cuda')).cpu().numpy()
    queries=[(i,int(j)+offset) for i,j in enumerate(hint) for offset in range(-2,3)]
    synthetic=model.response(im,queries)
assert model.masked==1106 and len(synthetic)==600
for k,row in ans.items():assert len(row)==len(tasks[k]['ask'])
assert all(sha(p)==h for p,h in config['code'].items())
bill=dict(real=real,synthetic=dict(views=model.views-real['views'],masked=600),real_s=t1-t0,synth_s=time.monotonic()-t1,load_s=t0-start,gpu_peak_bytes=torch.cuda.max_memory_allocated(),max_qk_abs=model.diff,max_qk_cos=model.cos)
print(bill)
with open('features.json','x') as f:json.dump(dict(pin=sys.argv[1],real=ans,synthetic=synthetic,bill=bill),f,sort_keys=True,allow_nan=False)
print('FEATURES',sha('features.json'))
