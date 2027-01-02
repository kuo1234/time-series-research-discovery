import hashlib,os,sys,time,io,json,tarfile
from pathlib import Path as P
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NX_DEV='cuda',HF_HUB_OFFLINE='1')
def sha(p):
    with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def read(p,h):
    assert sha(p)==h;return json.loads(P(p).read_bytes())
assert __debug__
config=read('freeze.json',sys.argv[1]);assert all(sha(p)==h for p,h in config['gpu_code'].items())
tasks=read('request.json',config['gpu']);assert len(tasks)==46
sys.path.insert(0,str(P(__file__).resolve().parent))

code=P('../vec870/code');assert sha(code/'eng.py')=='e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee' and sha(code/'frame.npy')=='276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
assert sha('../clip.safetensors')=='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
import numpy as np,torch,open_clip
sys.path.append(str(code.resolve()));import eng
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.60);assert torch.cuda.mem_get_info()[0]>5*1024**3
start=time.monotonic();net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True
blocks=net.visual.transformer.resblocks;assert len(blocks)==12
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
hidden={}
for layer in (4,8,12):
    blocks[layer-1].register_forward_hook(lambda m,x,y,i=layer:hidden.__setitem__(i,y.detach()))
F=torch.nn.functional
bill=dict(w240=0,w480=0,masked=0,rendered=0)

def encode(images,kind):
    assert images.ndim==3 and images.shape[1:]==(240,240) and torch.isfinite(images).all()
    net.encode_image(images[:,None].expand(-1,3,-1,-1));bill[kind]+=len(images)
    result=[]
    for layer in (4,8,12):
        h=hidden.pop(layer);h=h.transpose(0,1) if h.shape[0]==226 else h
        assert h.shape==(len(images),226,896) and torch.isfinite(h).all()
        result.append(F.normalize(h[:,1:],dim=-1).reshape(-1,15,15,896))
    return result

def bank(st,i,boxes):
    ids=np.flatnonzero(abs(st-st[i])>=60)
    def disjoint(pool):
        out=[]
        for j in pool:
            if not out or st[j]>=st[out[-1]]+60:out.append(int(j))
        return out
    all_ids=disjoint(ids);clean=disjoint([j for j in ids if not any(a<st[j]+60 and b>st[j] for a,b in boxes)])
    pool=clean if len(clean)>=4 else all_ids
    assert len(pool)>=4
    return [pool[j] for j in np.linspace(0,len(pool)-1,min(len(pool),24),dtype=int)],len(clean)<4

def short_score(im,col):
    lo=max(0,min(col-1,12));hi=lo+3
    visible=torch.ones(15,dtype=torch.bool,device=im.device);visible[lo:hi]=False
    masked=im.clone();masked[:,:,16*lo:16*hi]=eng.frame()[:,16*lo:16*hi]
    y=encode(masked,'masked')[0][:,:,visible,:].flatten(1);sim=y[1:]@y[0];j=1+int(sim.argmax())
    return float((im[0]-im[j])[:,16*col:16*(col+1)].abs().mean())

def long_map(z,w):
    st=eng.starts_of(len(z),w,w//4,tail=True);n=len(st);parts=[]
    for j in range(0,n,48):
        q=st[j:j+48];im=eng.raster(torch.as_tensor(z[q[:,None]+np.arange(w)].astype('f'),device='cuda'))
        h=encode(im,'w'+str(w));parts.append(torch.cat([F.normalize(t.mean(1),dim=-1) for t in h[1:]],-1))
    v=torch.cat(parts);ix=np.linspace(0,n-1,min(48,n),dtype=int);bank=v[ix].permute(1,2,0);res=[]
    for j in range(0,n,128):
        q=st[j:j+128];valid=abs(q[:,None]-st[ix][None,:])>=w;assert valid.sum(1).min()>=3
        sim=(v[j:j+128].transpose(0,1)@bank).transpose(0,1)*.5
        near=sim.masked_fill(~torch.as_tensor(valid,device='cuda')[:,None],-torch.inf).topk(3,dim=2).values
        res.append((1-near.mean(2)).clamp(0,2).cpu().numpy())
    scores=np.concatenate(res);assert scores.shape==(n,15) and np.isfinite(scores).all()
    return scores.tolist()

@torch.inference_mode()
def propose(raw,normalized,t):
    z=raw if normalized else eng.own(raw);st=eng.starts_of(len(z),60,60,tail=True);dig=hashlib.sha256();need=set();req=[];images={}
    for c in t['centers']:
        i=int(np.searchsorted(st+60,c,side='right'));offset=c-int(st[i]);assert 0<=offset<60
        col=min(14,int(offset*240/59)//16);refs,fallback=bank(st,i,t['boxes']);ids=[i]+refs
        assert np.diff(np.sort(st[ids])).min()>=60;need.update(ids);req.append((ids,col,fallback))
    for j in range(0,len(st),64):
        q=st[j:j+64];im=eng.raster(torch.as_tensor(z[q[:,None]+np.arange(60)].astype('f'),device='cuda'));dig.update(im.cpu().numpy().tobytes());bill['rendered']+=len(q)
        for b in range(len(q)):
            if b+j in need:images[b+j]=im[b].clone()
    assert dig.hexdigest()==t['image']
    return dict(short=[short_score(torch.stack([images[i] for i in ids]),c) for ids,c,_ in req],fallback=sum(f for _,_,f in req),maps={str(w):long_map(z,w) for w in (240,480) if w==240 or len(z)>=2640})
pins={'OLD':'1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9','OVER':'889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3','REST':'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d'}
pins['NORMAL4']='5187aa1cea8fd200814db3a96702c54fa9796e2966d53eea06791b3b105e4249'
ans={};total=0;t0=time.monotonic()
for stage,pin in pins.items():
    d=P('../vit_parallel4/data' if stage=='NORMAL4' else '../vit_parallel2/data')/stage;s=read(d/'seal.json',pin);keys=read(d/'input.json',s['input']);assert sha(d/'x.tar')==s['archive']
    with tarfile.open(d/'x.tar') as tf:
        for k,t in tasks.items():
            if t['stage']!=stage:continue
            raw=tf.extractfile(t['key']+'.npy').read();assert hashlib.sha256(raw).hexdigest()==t['hash']==keys[t['key']]
            ans[k]=propose(np.load(io.BytesIO(raw),allow_pickle=False),s['normalized'],t);total+=2;assert time.monotonic()-t0<600
    print('DONE',len(ans),total)
assert ans.keys()==tasks.keys() and all(sha(p)==h for p,h in config['gpu_code'].items())
bill.update(peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0,load_s=t0-start)
with open('neural.json','x') as fp:json.dump(dict(config=sys.argv[1],bill=bill,files=ans),fp,sort_keys=True,allow_nan=False)
print(bill,'SEALED',sha('neural.json'))
