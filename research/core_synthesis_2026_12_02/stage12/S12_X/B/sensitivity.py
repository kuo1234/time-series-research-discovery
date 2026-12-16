"""Recompute only SOFT from cached tokens; retain original v2 outputs."""
import csv, json, tempfile, time
from pathlib import Path
import numpy as np
import torch
import b_run as B
import evalx as E
from b_run import L, b0

@torch.no_grad()
def soft(feats, starts, refs, W, p, scale):
    bank=L.bank_of(feats,refs)
    sr=torch.as_tensor(starts[refs],device='cuda')
    out={l:np.empty((len(starts),225),np.float32) for l in B.LAMBDAS if l}
    for i in range(0,len(starts),B.QB):
        ids=np.arange(i,min(i+B.QB,len(starts)))
        legal=np.abs(starts[ids,None]-starts[refs])>=W
        pen=B.dphase(torch.as_tensor(starts[ids],device='cuda'),sr,W,p)[:,None]/.5
        d={l:torch.empty((len(ids),225,len(refs)),device='cuda') for l in out}
        for a,b,sim in L.sim_blocks(feats,bank,ids):
            col=.5*(1-sim.view(len(ids),15,15,b-a,15,15).amax(4))
            for l in d:
                d[l][:,:,a:b]=(col+(l*scale)*pen[:,:,:,a:b]).amin(-1).reshape(len(ids),225,b-a)
        for l in d:
            out[l][ids]=b0.x30_patch_reduce_many(d[l].cpu().numpy(),legal,device='cuda')
    return out

def one(r,rep):
    sid=r['id']; key=L.key(sid); x,y=L.load(sid); cut=int(r['train_end'])
    with np.load(B.OUT/key/f'{rep}.npz') as f:
        starts,refs,st=f['starts'],f['refs'],json.loads(str(f['stats']))
        original=f['pts_B0']
    W=st['W']; path=Path(st['token_cache'])
    assert L.sha_file(path)==st['token_sha']
    cst=np.load(path.with_name(path.stem+'_starts.npy')); idx=np.searchsorted(cst,starts)
    assert np.array_equal(cst[idx],starts)
    raw=np.asarray(np.load(path,mmap_mode='r')[idx],dtype=np.float32)
    if rep.endswith('L12h'): raw=raw.astype(np.float16).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=L.X/'scratch') as td:
        feats=b0.fit_pcw_official(raw,harness_dir=B.HARNESS,scratch_dir=Path(td))
        base,_=L.knn_unrestricted(feats,starts,refs,W,b0)
        scale=float(np.median(base))
        grids={0.:base,**soft(feats,starts,refs,W,st['P0'],scale)}
    rows=[]
    for l,g in grids.items():
        s=B.points_of(rep,g,starts,len(y),W)
        if not l: assert np.array_equal(s,original,equal_nan=True), np.nanmax(abs(s-original))
        m=E.all_metrics(s.astype(float),y,x,cut,None,None)
        rows.append(dict(id=sid,rep=rep,arm=f'SOFT{l:g}',shared=st['m0'],own=scale,**{k:m[k] for k in ('AUC','VUS','hit','selected','t99_fp_points','t99_fp_per10k','false_alarms_in_budget')}))
    return rows

VERSION = 'soft-own-fp32-v2'


def cached(path, r, rep):
    sid = r['id']
    source = B.OUT/L.key(sid)/f'{rep}.npz'
    want = dict(version=VERSION, npz_sha256=L.sha_file(source), id=sid, rep=rep,
                lambdas=list(B.LAMBDAS), cut=int(r['train_end']), T=int(r['T']))
    arms = [f'SOFT{l:g}' for l in B.LAMBDAS]

    def complete(rows):
        return (isinstance(rows, list) and len(rows)==len(arms) and
                all(isinstance(row, dict) and (row.get('id'), row.get('rep'), row.get('arm')) ==
                    (sid, rep, arm) for row, arm in zip(rows, arms)))

    if path.exists():
        try:
            saved = json.loads(path.read_text())
        except json.JSONDecodeError:
            saved = None
        if isinstance(saved, dict) and saved.get('inputs') == want and complete(saved.get('rows')):
            return saved['rows']
    t = time.time()
    rows = one(r, rep)
    if not complete(rows) or L.sha_file(source) != want['npz_sha256']:
        raise ValueError(f'{source}: incomplete sensitivity or changed inputs')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(inputs=want, rows=rows)))
    tmp.replace(path)
    print(path, round(time.time()-t, 1))
    return rows


if __name__=='__main__':
    import encode_s7_tokens
    torch.cuda.set_per_process_memory_fraction(.25)
    folder=Path('own_scale');folder.mkdir(exist_ok=True); rows=[]
    for r in sorted(L.rows(),key=lambda r:int(r['T'])):
        for rep in ('W240-L6','C15-L6','W240-L12h'):
            path=folder/f"{L.key(r['id'])}_{rep}.json"
            rows.extend(cached(path,r,rep))
    with open('sensitivity.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('done',len(rows))
