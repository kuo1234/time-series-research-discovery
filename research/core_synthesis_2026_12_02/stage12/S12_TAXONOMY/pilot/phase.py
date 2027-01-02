import csv, json, os, tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
import encode_s7_tokens as enc
import s4_vit4ts as s4
import s7_p1 as b0
from choose import DATA, STORE, key, load, np

ROOT=Path.cwd()
HARNESS=Path(s4.__file__).parent
ARMS=('B0','PHASE','RAND')


def masks(starts,refs,p,rng):
    legal=np.stack([b0.legal_reference_mask(starts,i,refs,240) for i in range(len(starts))])
    delta=np.abs(starts[:,None]-starts[refs])%p
    phase=legal & (10*np.minimum(delta,p-delta)<=p)
    random=np.zeros_like(legal)
    for i,k in enumerate(phase.sum(1)):
        random[i,rng.choice(np.flatnonzero(legal[i]),size=k,replace=False)]=True
    assert np.array_equal(random.sum(1),phase.sum(1))
    empty=~phase.any(1)
    random[empty]=phase[empty]=legal[empty]
    return (legal,phase,random),int(empty.sum())


@torch.no_grad()
def score(x,p,rng,encoder):
    model,preprocess,draw=encoder
    starts=np.arange(0,len(x)-239,60)
    refs=b0.reference_ids(len(starts))
    allowed,fallback=masks(starts,refs,p,rng)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        tmp=Path(td)
        _,views=s4.render_views(x,preprocess,draw,.1,tmp)
        tokens=np.empty((len(starts),225,896),np.float32)
        for i in range(0,len(starts),32):
            batch=torch.from_numpy(views[i:i+32]).cuda()
            patch=model.encode_image(batch,s4.PATCH,use_mask=False)[2]
            tokens[i:i+32]=patch.squeeze(2).float().cpu().numpy()
        del views
        feats=b0.fit_pcw_official(tokens,harness_dir=HARNESS,scratch_dir=tmp)
        del tokens
        bank=torch.as_tensor(feats[refs],device='cuda')
        bank=bank/bank.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        grids=np.empty((3,len(starts),225),np.float32)
        for i in range(0,len(starts),64):
            ids=np.arange(i,min(i+64,len(starts)))
            d=b0.patch_distance_matrix(feats,refs,query_ids=ids,query_batch=16,
                ref_batch=128,device='cuda',normalized_reference_bank=bank)
            for j,mask in enumerate(allowed):
                grids[j,ids]=b0.x30_patch_reduce_many(d,mask[ids],device='cuda')
        points={k:b0.patch_grids_to_official_points(g,starts,len(x),HARNESS,device='cuda')
                for k,g in zip(ARMS,grids)}
    return points,fallback


def main():
    enc.MEMORY_FRACTION=.25
    args=SimpleNamespace(harness_dir=HARNESS,expected_commit='0be0fc5',
        upstream_src=DATA/'S4_BENCH/code/upstream/src',
        weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
    encoder=enc.load_encoder(args)[3:6]
    os.chdir(ROOT)
    rng=np.random.default_rng(202712161700)
    for r in sorted(csv.DictReader(open('selected.csv')),key=lambda r:r['id']):
        sid=r['id']
        file=Path(key(sid)+'.npz')
        x,_=load(sid)
        p=int(r['P0'])
        if file.exists():
            starts=np.arange(0,len(x)-239,60)
            masks(starts,b0.reference_ids(len(starts)),p,rng)
            continue
        print('encoding',sid,flush=True)
        pts,fallback=score(x,p,rng,encoder)
        err=np.max(np.abs(pts['B0']-np.load(STORE/key(sid)/'B0.npy')))
        print('done',sid,err,fallback,flush=True)
        np.savez(file,**pts,fallback=fallback,err=err)
    # Swap two equal-length halves of one cycle of alternating motifs.
    t=np.arange(480)/480
    cycle=np.r_[np.sin(2*np.pi*t),np.sin(8*np.pi*t)]
    x=np.tile(cycle,16)
    a=8*len(cycle)
    x[a:a+960]=np.roll(cycle,480)
    pts,_=score(x,960,np.random.default_rng(202712161700),encoder)
    peaks={k:float(v[a:a+960].max()) for k,v in pts.items()}
    print(peaks,flush=True)
    Path('toy.json').write_text(json.dumps(peaks))
    assert peaks['PHASE']>max(peaks['B0'],peaks['RAND'])


if __name__=='__main__':
    main()
