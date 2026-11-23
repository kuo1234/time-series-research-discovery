"""Oracle paired response diagnosis, never deployable anomaly scoring."""
import argparse,csv,hashlib,json,os,pathlib,sys,time
os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import torch
import torch.nn.functional as F
from generator import pairs,WIDTHS

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def halfwidth(x):
    return int(np.count_nonzero(x>=.5*x.max())) if x.max()>1e-12 else 0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--upstream',type=pathlib.Path,required=True)
    ap.add_argument('--out',type=pathlib.Path,required=True)
    args=ap.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); src=args.upstream.resolve()/'src'; sys.path.insert(0,str(src))
    from preprocessing.draw_image import draw_image
    from models.clip_vision import CLIP_AD
    import open_clip,matplotlib
    seeds=list(range(3001,3021)); images=[]; waves=[]; index=[]
    for seed in seeds:
        base,variants=pairs(seed)
        for width,wave in [(0,base),*variants.items()]:
            img,_=draw_image(str(seed)+'_'+str(width),str(out/'render_tmp'),wave,np.arange(240),
                anomaly_intervals=None,save_image=False,image_size=(240,240),dpi=100,transform_type='line',plot_params=('-',1,'*',.1,'black',(-2,2)))
            images.append(img); waves.append(wave); index.append(dict(seed=seed,width=width))
    images=np.stack(images); waves=np.stack(waves)
    np.savez_compressed(out/'inputs.npz',images=images,waves=waves)
    save(out/'index.json',index)
    assert images.shape==(100,3,240,240) and images.min()>=0 and images.max()<=1
    model=CLIP_AD(device=torch.device('cuda')).eval().model; v=model.visual
    assert v.transformer.batch_first and v.attn_pool is None and not v.final_ln_after_pool
    captures={}; hooks=[]; tokens={}; parity=0.
    for layer in (3,6,9,12):
        def hook(m,i,o,layer=layer): captures[layer]=o[:,1:,:].detach().clone()
        hooks.append(v.transformer.resblocks[layer-1].register_forward_hook(hook))
    td=out/'tokens'; td.mkdir()
    with torch.no_grad():
        for offset in range(0,len(images),10):
            _,final=model.encode_image(torch.from_numpy(images[offset:offset+10]).float().cuda())
            batch={'final':final}
            for layer,z in captures.items():
                batch[f'B{layer}_raw']=z
                batch[f'B{layer}_shared_ln']=v.ln_post(z)
                batch[f'B{layer}_unit_ln']=F.layer_norm(z,(z.shape[-1],),eps=v.ln_post.eps)
            parity=max(parity,float((batch['B12_shared_ln']-final).abs().max()))
            for name,z in batch.items():
                if name not in tokens:
                    tokens[name]=np.lib.format.open_memmap(td/(name+'.npy'),mode='w+',dtype='float32',shape=(100,225,896))
                assert tuple(z.shape)==(10,225,896) and torch.isfinite(z).all()
                tokens[name][offset:offset+10]=z.cpu().numpy()
    for h in hooks:h.remove()
    for value in tokens.values():value.flush()
    assert parity<=1e-6
    rows=[]; response_maps={}
    for seed_index,seed in enumerate(seeds):
        clean=seed_index*5
        for j,width in enumerate(WIDTHS,1):
            perturbed=clean+j
            delta=images[perturbed]-images[clean]
            changed=np.any(delta!=0,axis=(0,1))
            support=changed.reshape(15,16).any(axis=1)
            pixel_column=np.sqrt((delta.astype('float64')**2).mean(axis=(0,1)))
            for name,z in tokens.items():
                a=z[clean].astype('float64'); b=z[perturbed].astype('float64')
                norm_product=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
                if not np.all(np.isfinite(norm_product) & (norm_product>0)):
                    raise ValueError(f'undefined token cosine: seed={seed}, width={width}, layer={name}')
                distance=np.maximum(0,1-(a*b).sum(-1)/norm_product)
                response_maps[f'{seed}_{width}_{name}']=distance.astype('float32')
                column=distance.reshape(15,15).sum(axis=0); mass=float(column.sum())
                fraction=float(column[support].sum()/mass) if mass>1e-12 else None
                upsample=F.interpolate(torch.tensor(column)[None,None,:],size=240,mode='linear',align_corners=False).numpy().ravel()
                rows.append(dict(seed=seed,width=width,layer=name,raw_rms=float(np.sqrt(np.mean((waves[perturbed]-waves[clean])**2))),
                    pixel_rms=float(np.sqrt(np.mean(delta.astype('float64')**2))),changed_pixel_fraction=float(np.mean(np.any(delta!=0,axis=0))),
                    support_columns=int(support.sum()),uniform_support=float(support.mean()),mean_response=float(distance.mean()),
                    support_fraction=fraction,excess_support=None if fraction is None else fraction-float(support.mean()),
                    zero_response=mass<=1e-12,pixel_halfmax_width=halfwidth(pixel_column),token_halfmax_width=halfwidth(upsample)))
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    np.savez_compressed(out/'response_maps.npz',**response_maps)
    state_hash=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        state_hash.update(name.encode());state_hash.update(str(t.dtype).encode());state_hash.update(str(tuple(t.shape)).encode())
        state_hash.update(t.detach().cpu().contiguous().numpy().tobytes())
    save(out/'config.json',dict(seeds=seeds,widths=WIDTHS,torch=torch.__version__,numpy=np.__version__,open_clip=open_clip.__version__,matplotlib=matplotlib.__version__,
        code_hashes={p.name:sha(p) for p in pathlib.Path(__file__).parent.glob('*.py')},
        upstream_hashes={str(p.relative_to(src)):sha(p) for p in [src/'models/clip_vision.py',src/'preprocessing/draw_image.py']},
        checkpoint_tensor_sha256=state_hash.hexdigest(),final_parity=parity,wall_seconds=time.monotonic()-start,
        evidence='ORACLE_PAIRED_INFORMATION_DIAGNOSIS_NOT_DETECTOR'))
    save(out/'manifest.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print('DONE',len(rows),'rows',round(time.monotonic()-start,2),'seconds',flush=True)
if __name__=='__main__':main()
