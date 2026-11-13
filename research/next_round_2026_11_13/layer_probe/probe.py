"""Frozen feature extraction engineering check; no labels or detector scores."""
import argparse,hashlib,json,os,pathlib,sys
os.environ.setdefault('HF_HUB_OFFLINE','1')
import numpy as np
import torch
import torch.nn.functional as F

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--upstream',type=pathlib.Path,required=True)
    ap.add_argument('--images',type=pathlib.Path,required=True)
    ap.add_argument('--out',type=pathlib.Path,required=True)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    src=args.upstream.resolve()/'src'; sys.path.insert(0,str(src))
    from models.clip_vision import CLIP_AD
    import open_clip
    model=CLIP_AD(device=torch.device('cuda')).eval().model
    v=model.visual
    assert v.transformer.batch_first and len(v.transformer.resblocks)==12
    assert v.attn_pool is None and not v.final_ln_after_pool
    imgs=np.load(args.images,mmap_mode='r')[:4].copy()
    assert imgs.shape==(4,3,240,240) and np.isfinite(imgs).all()
    assert imgs.min()>=0 and imgs.max()<=1
    x=torch.from_numpy(imgs).float().cuda(); captured={}; handles=[]
    for layer in (3,6,9,12):
        def hook(module,inputs,output,layer=layer):
            captured[layer]=output[:,1:,:].detach().clone()
        handles.append(v.transformer.resblocks[layer-1].register_forward_hook(hook))
    with torch.no_grad():
        _, final=model.encode_image(x)
        for h in handles: h.remove()
        _, repeated=model.encode_image(x)
        arrays={'final':final.cpu().numpy()}
        for layer,z in captured.items():
            arrays[f'B{layer}_raw']=z.cpu().numpy()
            arrays[f'B{layer}_shared_ln']=v.ln_post(z).cpu().numpy()
            arrays[f'B{layer}_unit_ln']=F.layer_norm(z,(z.shape[-1],),eps=v.ln_post.eps).cpu().numpy()
    errors=dict(final_repeat=float((final-repeated).abs().max()),
                final_ln=float(np.abs(arrays['B12_shared_ln']-arrays['final']).max()))
    shape_ok=all(a.shape==(4,225,896) and np.isfinite(a).all() for a in arrays.values())
    state_hash=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        state_hash.update(name.encode()); state_hash.update(str(tensor.dtype).encode())
        state_hash.update(str(tuple(tensor.shape)).encode())
        state_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    np.savez_compressed(args.out/'tokens.npz',**arrays)
    report=dict(pass_gate=shape_ok and max(errors.values())<=1e-6,errors=errors,
        checkpoint_tensor_sha256=state_hash.hexdigest(),input_sha256=digest(args.images),
        source_sha256=digest(src/'models/clip_vision.py'),code_sha256=digest(pathlib.Path(__file__)),
        torch=torch.__version__,open_clip=open_clip.__version__,epsilon=v.ln_post.eps,
        input_range=[float(imgs.min()),float(imgs.max())],
        norms={k:float(np.linalg.norm(a,axis=-1).mean()) for k,a in arrays.items()},
        evidence='ENGINEERING_PARITY_ONLY_NO_TSAD_RESULTS')
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in args.out.iterdir() if p.is_file()},indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if not report['pass_gate']: raise SystemExit(1)
if __name__=='__main__': main()
