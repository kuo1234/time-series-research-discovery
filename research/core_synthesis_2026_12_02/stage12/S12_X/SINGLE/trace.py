"""Run on lab; copy A/xlib.py and P0/ln_post/lnpost.py next to this script."""
import csv
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from lnpost import (HARNESS, L, ROOT, WEIGHTS, b0, enc, light_gate, load,
                    s4, sha, sha_file, to_bf)

H = Path(__file__).resolve().parent
OUT = H / 'traces'


def rgb(images):
    return np.rint(images.transpose(0, 2, 3, 1) * 255).astype('u1')


def encode(model, z, w, starts, tmp):
    layers = ['B0', 'L6', 'X12'] if w == 240 else ['G'+str(w)]
    arrays = {name: np.memmap(tmp / name, 'f4', 'w+', shape=(len(starts), 225, 896))
              for name in layers}
    hashes = []
    cap = {}
    hooks = [model.model.visual.transformer.resblocks[i].register_forward_hook(
        lambda m, x, y, k=k: cap.__setitem__(k, y))
        for i, k in zip([5, 11], layers[1:])]
    try:
        for j, images in L.render(z, w, starts):
            hashes.extend(sha(x.tobytes()) for x in rgb(images))
            n = len(images)
            native = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2]
            arrays[layers[0]][j:j+n] = native.squeeze(2).cpu().numpy()
            for name in layers[1:]:
                arrays[name][j:j+n] = to_bf(cap[name], n)[:, 1:].cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()
    return arrays, np.array(hashes, dtype='S64')


def sinkhorn_cost(D):
    # B/b_run.py, OM-PERM
    eps = .05 * D.flatten(-2).median(-1).values[..., None, None].clamp_min(1e-6)
    K = torch.exp(-(D-D.amin((-1, -2), keepdim=True))/eps)
    v = D.new_ones(D.shape[:-1])
    for _ in range(50):
        u = 1/(K@v[..., None])[..., 0].clamp_min(1e-30)
        v = 1/(K.transpose(-1, -2)@u[..., None])[..., 0].clamp_min(1e-30)
    P = u[..., None]*K*v[..., None, :]
    return (P*D).sum(-1)/P.sum(-1).clamp_min(1e-30)


def readout(f, starts, refs, w, T, perm):
    # LAYER/run_layers.py OM-PERM and A/xlib.py U, retaining closest legal support.
    n = len(starts)
    if perm:
        f = f.reshape(n, 15, 15, -1).mean(1)
    bank = L.bank_of(f, refs)
    grid, nearest, distance = [], [], []
    for i in range(0, n, L.QB):
        ids = np.arange(i, min(i+L.QB, n))
        mask = abs(starts[ids, None] - starts[refs]) >= w
        legal = torch.as_tensor(mask, device='cuda')
        if perm:
            q = L.bank_of(f, ids)
            D = (.5 * (1-torch.einsum('qjd,rkd->qrjk', q, bank))).contiguous()
            c = sinkhorn_cost(D.reshape(-1, 15, 15)).reshape(len(ids), len(refs), 15)
            d = torch.where(legal, c.mean(-1), torch.inf)
            k = torch.ceil(legal.sum(-1).float()*.30).long().clamp(min=1)
            order = d.argsort(-1)
            sel = (order.argsort(-1) < k[:, None]) & legal
            cols = torch.where(sel[..., None], c, 0).sum(1)/sel.sum(1).clamp(min=1)[:, None]
            grid.append(cols.repeat(1, 15).cpu().numpy())
        else:
            d = torch.empty((len(ids), 225, len(refs)), device='cuda')
            for lo, hi, sim in L.sim_blocks(f, bank, ids):
                d[:, :, lo:hi] = .5*(1-sim.amax(-1))
            grid.append(b0.x30_patch_reduce_many(d.cpu().numpy(), mask, device='cuda'))
            d.masked_fill_(~legal[:, None], torch.inf)
        val, idx = d.min(-1)
        distance.append(val.cpu().numpy())
        nearest.append(starts[refs[idx.cpu().numpy()]])
    g = np.concatenate(grid)
    p = (b0.patch_grids_to_official_points(g, starts, T, HARNESS, device='cuda')
         if w == 240 else L.stitch(g, starts, T, w, s4)[0])
    return dict(grid=g, col=L.columns(g, w, s4), points=p,
                nn=np.concatenate(nearest), dist=np.concatenate(distance))


def process(model, preprocess, row, w, fp):
    wave = row['input_sha256']
    path = OUT / f'{wave}-{w}.npz'
    meta = path.with_suffix('.json')
    x = load(row['id'])
    assert sha(x.tobytes()) == wave
    if meta.exists() and path.exists():
        old = json.loads(meta.read_text())
        if old['fp'] == fp and old['sha'] == sha_file(path):
            return
    on, extra = L.grid(len(x), w, w//4)
    starts = on if w == 240 else np.union1d(on, extra)
    refs = b0.reference_ids(len(on))
    legal = (abs(starts[:, None]-starts[refs]) >= w).sum(1)
    assert legal.min() >= 3
    t = time.monotonic()
    print('start', row['id'], w, len(starts))
    out = dict(starts=starts, refs=refs, legal=legal)
    with tempfile.TemporaryDirectory(dir=H) as td:
        z = np.asarray(preprocess(x), dtype=np.float64)
        tokens, out['rgb_sha'] = encode(model, z, w, starts, Path(td))
        enc_s = time.monotonic()-t
        for name, a in tokens.items():
            with tempfile.TemporaryDirectory(dir=td) as scratch:
                f = b0.fit_pcw_official(a, harness_dir=HARNESS, scratch_dir=Path(scratch))
                for arm in {'L6': ['L6', 'W6'], 'X12': ['W12']}.get(name, [name]):
                    data = readout(f, starts, refs, w, len(x), arm.startswith('W'))
                    out.update({arm+'_'+k: v for k, v in data.items()})
                del f
    np.savez(path, **out)
    seconds = time.monotonic()-t
    meta.write_text(json.dumps(dict(fp=fp, sha=sha_file(path), seconds=seconds,
                                    enc_s=enc_s, views=len(starts), id=row['id'])))
    print('done', row['id'], w, seconds)


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    args = SimpleNamespace(harness_dir=HARNESS, upstream_src=ROOT/'src',
                           expected_commit='0be0fc5', weights=ROOT/'model.pt')
    enc.assert_runtime_gate, enc.MIN_AVAILABLE_GIB = light_gate, 12
    _, _, _, model, preprocess, *_ = enc.load_encoder(args)
    assert s4.WEIGHTS_SHA256 == WEIGHTS == sha_file(args.weights)
    model.eval()
    fp = {Path(p).name: sha_file(p) for p in
          [__file__, H/'lnpost.py', L.__file__, s4.__file__, b0.__file__, enc.__file__, H/'sample.csv']}
    fp.update(weights=WEIGHTS, torch=torch.__version__, gpu=torch.cuda.get_device_name())
    rows = list(csv.DictReader((H/'sample.csv').open()))
    waves = {r['input_sha256']: r for r in rows}
    for w in [240, 120, 60]:
        for row in sorted(waves.values(), key=lambda r: int(r['K'])):
            process(model, preprocess, row, w, fp)
    print('DONE')


if __name__ == '__main__':
    main()
