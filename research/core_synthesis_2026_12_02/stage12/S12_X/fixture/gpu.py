"""kuo only. Save one token cache per distinct series and replay in blocks."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
import encode_s7_tokens as enc
import s7_p1 as b0
import s4_vit4ts as s4
from design import cases, key

ROOT = Path(__file__).resolve().parent
H = Path(s4.__file__).parent
CACHE = ROOT/"cache"


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def ordered(features, starts):
    # mean rows, then cosine. One reference explains all columns.
    z = torch.tensor(features,device="cuda").reshape(len(starts),15,15,-1).mean(1)
    z = torch.nn.functional.normalize(z,dim=-1)
    d = (1-torch.einsum("qid,rjd->qrij",z,z)).cpu().numpy()
    out = {k:[] for k in ("NN","fixed","roll","perm")}
    idx = np.arange(15)
    for j,s in enumerate(starts):
        a = d[j,np.abs(starts-s)>=240]
        shifts = np.stack([a[:,idx,(idx+h)%15] for h in idx],1)
        rows = dict(NN=a.min(2), fixed=shifts[:,0],
                    roll=shifts[np.arange(len(a)),shifts.mean(2).argmin(1)],
                    perm=np.stack([v[linear_sum_assignment(v)] for v in a]))
        for k,v in rows.items():
            keep = np.argsort(v.mean(1))[:int(np.ceil(.3*len(a)))]
            out[k].append(v[keep].mean(0))
    return {k:np.tile(v,(1,15)) for k,v in out.items()}


@torch.no_grad()
def main():
    enc.assert_kuo_host()
    enc.MEMORY_FRACTION = .15
    home = Path.home()
    args = SimpleNamespace(harness_dir=H, expected_commit="0be0fc5",
        upstream_src=home/"core2612/S4_BENCH/code/upstream/src",
        weights=home/".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt")
    _,_,_,model,pre,draw,commit,weights,_ = enc.load_encoder(args)
    os.chdir(ROOT)
    CACHE.mkdir(exist_ok=True)
    middle = []
    model.model.visual.transformer.resblocks[5].register_forward_hook(
        lambda m,inp,y: middle.append(y.detach()))
    manifest = {}
    for k,i,cfg,samples in cases():
        for c,a in enumerate(samples):
            name = key(k,i,c)
            if name in manifest:
                assert manifest[name]["x"]==digest(a.x)
                continue
            start = monotonic()
            starts = np.arange(0,len(a.x)-239,60)
            assert starts[-1]+240 == len(a.x)
            raw = CACHE/(name+".npy")
            meta = CACHE/(name+".json")
            scores = ROOT/(name+".npz")
            if meta.exists():
                row = json.loads(meta.read_text())
                assert row["x"]==digest(a.x) and row["weights"]==weights
            else:
                _,images = s4.render_views(a.x,pre,draw,.1,CACHE)
                tokens = np.empty((2,len(starts),225,896),np.float32)
                for j in range(0,len(starts),16):
                    batch = torch.tensor(images[j:j+16],device="cuda")
                    y = model.encode_image(batch,16,use_mask=False)[2].squeeze(2)
                    mid = middle.pop()
                    if mid.shape[0]==226:
                        mid = mid.transpose(0,1)
                    tokens[:,j:j+16] = torch.stack([mid[:,1:],y]).cpu().numpy()
                np.save(raw,tokens)
                row = dict(x=digest(a.x),images=digest(images),tokens=digest(tokens),
                    weights=weights,commit=commit,shape=list(tokens.shape),starts=starts.tolist(),
                    W=240,S=60,release=(starts+240).tolist(),coverage=[0,len(a.x)],
                    legal_refs=(np.abs(starts[:,None]-starts)>=240).sum(1).tolist(),
                    config=cfg,encode_render_s=monotonic()-start)
                meta.write_text(json.dumps(row))
            manifest[name] = row
            if scores.exists() and "score_s" in row:
                continue
            start = monotonic()
            tokens = np.load(raw,mmap_mode="r")
            assert digest(tokens)==row["tokens"]
            points = {}
            for layer,t in zip((6,12),tokens):
                if layer==6 and not name.startswith(("swap","normal")):
                    continue
                for white in (False,True):
                    f = b0.fit_pcw_official(t,harness_dir=H,scratch_dir=CACHE) if white else t
                    prefix = f"L{layer}{'p' if white else 'r'}_"
                    grids = ordered(f,starts)
                    grids["patch"] = b0.score_patch_grid_variants(f,starts,b0.reference_ids(len(f)),
                        schemes=["B0"],device="cuda",query_batch=8,ref_batch=64)["B0"]
                    for method,g in grids.items():
                        points[prefix+method] = b0.patch_grids_to_official_points(
                            g,starts,len(a.x),H,device="cuda")
                    del f
            np.savez_compressed(scores,**points)
            row.update(score_s=monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
            meta.write_text(json.dumps(row))
            print(name,row["score_s"],flush=True)
    Path("manifest.json").write_text(json.dumps(manifest,indent=1))


if __name__=="__main__":
    main()
