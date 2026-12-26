import hashlib,os,sys,time,io,json,tarfile
from pathlib import Path as P
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NX_DEV='cuda',HF_HUB_OFFLINE='1')
def sha(p):
    with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def read(p,h):
    assert sha(p)==h;return json.loads(P(p).read_bytes())
assert __debug__ and sha(__file__)==sys.argv[1];tasks=read('tasks.json',sys.argv[2]);assert len(tasks)==20
code=P('../vec870/code');assert sha(code/'eng.py')=='e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee' and sha(code/'frame.npy')=='276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
assert sha('../clip.safetensors')=='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
import numpy as np,torch,open_clip
sys.path.append(str(code.resolve()));import eng
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.60);assert torch.cuda.mem_get_info()[0]>5*1024**3
start=time.monotonic();net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True
blocks=net.visual.transformer.resblocks;assert len(blocks)==12
feat={}
def hook(m,x,y):feat[4]=y.detach().clone()
handle=blocks[3].register_forward_hook(hook)
print('READY',torch.__version__,open_clip.__version__);t0=time.monotonic()
@torch.inference_mode()
def response(images,ask):
    # Query: original image index and time within that W60 view. No time-series input here.
    plain=sorted(set(i for i,j in ask));lookup={i:j for j,i in enumerate(plain)};batch=[images[i] for i in plain];off=[];pixel=[]
    for i,j in ask:
        a=images[i];b=a.copy();center=min(239,int(j*240/14));lo=max(0,center-8);hi=min(240,center+8);b[:,lo:hi]=eng.frame().cpu().numpy()[:,lo:hi];batch.append(b);off.append(center//16);pixel.append(float(np.abs(a-b).sum()))
    tensor=[]
    for j in range(0,len(batch),24):
        x=torch.as_tensor(np.stack(batch[j:j+24]),device='cuda',dtype=torch.float32)
        with torch.autocast('cuda',dtype=torch.float16):last=net.encode_image(x[:,None].expand(-1,3,-1,-1))[1]
        early=feat.pop(4);early=early.transpose(0,1) if early.shape[0]==226 else early
        assert early.shape==(len(x),226,896) and last.shape==(len(x),225,896)
        tensor.append(torch.nn.functional.normalize(torch.stack([early[:,1:],last],1).float(),dim=-1))
    z=torch.cat(tensor);base=z[[lookup[i] for i,j in ask]];dist=(.5*(z[len(plain):]-base).square().sum(-1)).view(len(ask),2,15,15).cpu().numpy();assert np.isfinite(dist).all()
    def top3(v):return float(np.sort(v)[-3:].mean())
    return [[top3(r[0,:,c]),top3(r[1,:,c]),float(r[1][:,np.abs(np.arange(15)-c)>1].mean()),top3(r[1,:,(c+7)%15]),p] for r,c,p in zip(dist,off,pixel)],len(plain)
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
    groups={};queries=[]
    for i,j in ask:
        lo=max(0,min(45,j-7));stride=(i,lo)
        if stride not in groups:groups[stride]=len(groups)
        queries.append((groups[stride],j-lo))
    zs=np.stack([z[st[i]+lo:st[i]+lo+15] for i,lo in groups]).astype('f')
    redraw=eng.raster(torch.as_tensor(zs,device='cuda')).cpu().numpy()
    interpolation=[]
    for i,lo in groups:
        pix=(lo+(np.arange(240)+.5)*14/240)*240/59-.5
        left=np.floor(pix).astype(int);weight=pix-left
        interpolation.append((images[i][:,left.clip(0,239)]*(1-weight)+images[i][:,(left+1).clip(0,239)]*weight).astype('f'))
    r,na=response(redraw,queries);s,nb=response(interpolation,queries);assert na==nb
    return [v+w for v,w in zip(r,s,strict=True)],na+nb
pins={'OLD':'1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9','OVER':'889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3','REST':'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d'}
ans={};cnt=0
for stage,pin in pins.items():
    d=P('../vit_parallel2/data')/stage;s=read(d/'seal.json',pin);keys=read(d/'input.json',s['input']);assert sha(d/'x.tar')==s['archive']
    with tarfile.open(d/'x.tar') as tf:
        for k,t in tasks.items():
            if t['stage']!=stage:continue
            b=tf.extractfile(t['key']+'.npy').read();assert hashlib.sha256(b).hexdigest()==t['hash']==keys[t['key']]
            ans[k],n=render(np.load(io.BytesIO(b),allow_pickle=False),s['normalized'],t);cnt+=n
    print('DONE',len(ans),cnt)
assert ans.keys()==tasks.keys();bill=dict(original=cnt,masked=2*sum(map(len,ans.values())),files=len(ans),seconds=time.monotonic()-t0,load=t0-start,peak=torch.cuda.max_memory_allocated());print(bill)
with open('zoom.json','x') as f:json.dump(dict(code=sha(__file__),tasks=sha('tasks.json'),features=ans,bill=bill),f,sort_keys=True,allow_nan=False)
print('SEALED',sha('zoom.json'))
