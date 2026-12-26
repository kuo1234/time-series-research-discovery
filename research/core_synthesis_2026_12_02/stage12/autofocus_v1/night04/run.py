import hashlib,os,sys,time,io,json,tarfile
from pathlib import Path as P
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NX_DEV='cuda',HF_HUB_OFFLINE='1')
def sha(p):
    with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def read(p,h):
    assert sha(p)==h;return json.loads(P(p).read_bytes())
assert __debug__
config=read('freeze.json',sys.argv[1]);assert all(sha(p)==h for p,h in config['code'].items())
tasks=read('gpu.json',config['gpu']);assert len(tasks)==52
sys.path.insert(0,str(P(__file__).resolve().parent));import memory
from method import midrank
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
@torch.inference_mode()
def propose(raw,normalized,t):
    z=raw if normalized else eng.own(raw);n=len(z);st=eng.starts_of(n,60,60,tail=True);dig=hashlib.sha256();cols={k:[] for k in ('L4','L8','L12')};dens=[]
    for j in range(0,len(st),64):
        q=st[j:j+64];im=eng.raster(torch.as_tensor(z[q[:,None]+np.arange(60)].astype('f'),device='cuda'));dig.update(im.cpu().numpy().tobytes())
        net.encode_image(im[:,None].expand(-1,3,-1,-1));dist=[]
        for layer in (4,8,12):
            h=hidden.pop(layer);h=h.transpose(0,1) if h.shape[0]==226 else h;assert h.shape==(len(q),226,896) and torch.isfinite(h).all()
            y=torch.nn.functional.normalize(h[:,1:],dim=-1).reshape(-1,15,15,896);cols['L'+str(layer)].append(y.mean(1).cpu().numpy())
            ref=torch.zeros_like(y);ref[:,:,2:]+=y[:,:,:-2];ref[:,:,:-2]+=y[:,:,2:];delta=1.-torch.nn.functional.cosine_similarity(y,ref,dim=-1);dist.append(delta.topk(3,dim=1).values.mean(1).cpu().numpy())
        dens.append(np.stack(dist))
    assert dig.hexdigest()==t['image'];column={k:np.concatenate(v) for k,v in cols.items()};d=np.concatenate(dens,axis=1);score=np.median([midrank(v.ravel()).reshape(-1,15) for v in d],axis=0)
    time_idx=np.arange(n);ok=(time_idx>=2)&(time_idx<n-2)&(time_idx%60>=2)&(time_idx%60<=57)
    for lo,hi in t['boxes']:ok[max(lo-2,0):hi+2]=False
    out=memory.propose(st,column,ok)
    for name,scores in [('DENSE',score),('SHIFT',np.roll(score,7,axis=1))]:
        loc=np.flatnonzero(ok);i=np.searchsorted(st+60,loc,side='right');off=loc-st[i];q=scores[i,off//4];rank=loc[np.lexsort((loc,abs(off%4-1.5),-q))];out[name]=rank[np.sort(np.unique(rank//60,return_index=True)[1])[:2]].tolist()
    for arm,pts in out.items():assert len(pts)==len({p//60 for p in pts})==min(2,len(np.unique(time_idx[ok]//60))) and all(ok[p] for p in pts)
    return out,len(st)
pins={'OLD':'1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9','OVER':'889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3','REST':'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d'}
pins['NORMAL4']='5187aa1cea8fd200814db3a96702c54fa9796e2966d53eea06791b3b105e4249'
ans={};total=0;t0=time.monotonic()
for stage,pin in pins.items():
    d=P('../vit_parallel4/data' if stage=='NORMAL4' else '../vit_parallel2/data')/stage;s=read(d/'seal.json',pin);keys=read(d/'input.json',s['input']);assert sha(d/'x.tar')==s['archive']
    with tarfile.open(d/'x.tar') as tf:
        for k,t in tasks.items():
            if t['stage']!=stage:continue
            raw=tf.extractfile(t['key']+'.npy').read();assert hashlib.sha256(raw).hexdigest()==t['hash']==keys[t['key']]
            ans[k],count=propose(np.load(io.BytesIO(raw),allow_pickle=False),s['normalized'],t);total+=count
    print('DONE',len(ans),total)
assert ans.keys()==tasks.keys() and all(sha(p)==h for p,h in config['code'].items())
bill=dict(views=total,peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0,load_s=t0-start)
with open('neural.json','x') as fp:json.dump(dict(config=sys.argv[1],bill=bill,files=ans),fp,sort_keys=True,allow_nan=False)
print(bill,'SEALED',sha('neural.json'))
