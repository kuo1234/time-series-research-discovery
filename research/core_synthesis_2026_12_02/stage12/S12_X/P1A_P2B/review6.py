"""Lab2 paired rerun. Scoring sees only encoder outputs and window indices."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
from torch.nn.functional import normalize

import probe as p

OUT = Path('r6')
MODES = ('full', 'frozen', 'F1', 'prefix', 'wide', 'match', 'wide_match', 'gap')
MID = p.S // 60
SL = slice(p.S, p.S+p.W)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def fit_pcw(clean):
    # Same 8-view blocks, FP32 position subtraction and FP64 ZCA as S4.
    n, count, d = clean.shape
    ids = range(0, n, 8)
    pos = (sum(clean[i:i+8].sum(0, dtype=np.float64) for i in ids)/n).astype('f')
    z = torch.as_tensor(clean-pos, device='cuda', dtype=torch.float64)
    mean = sum(z[i:i+8].sum(0) for i in ids).sum(0)/(n*count)
    cov = torch.zeros((d, d), dtype=torch.float64, device='cuda')
    for i in ids:
        a = z[i:i+8].reshape(-1, d)-mean
        cov.addmm_(a.T, a)
    cov /= n*count
    shrunk = .9*cov
    shrunk.diagonal().add_(.1*cov.trace()/d)
    v, u = torch.linalg.eigh(shrunk)
    inv = (u*v.clamp_min(max(1e-12, float(v[-1])*1e-8)).rsqrt()) @ u.T

    def apply(tokens):
        x = torch.as_tensor(tokens-pos, device='cuda', dtype=torch.float64)
        return normalize(((x-mean).flatten(0, 1) @ inv).float().view_as(x), dim=-1)
    return apply


def features(unit):
    return {'patch': unit, 'col': normalize(unit.view(len(unit), 15, 15, -1).mean(1), dim=-1)}


def freeze(tokens):
    fits, banks = {}, {}
    for l, clean in zip(p.LAYERS, tokens):
        fits[l] = fit_pcw(clean)
        banks[l] = features(fits[l](clean))
    return fits, banks


def fixed_scores(tokens, frozen, data):
    fits, banks = frozen
    result = {}
    for l, x in zip(p.LAYERS, tokens):
        for key, q in features(fits[l](x)).items():
            arm = f'L{l}{key}'
            bank = banks[l][key][p.REF].flatten(0, 1)
            blocks = []
            for i in range(0, len(q), 4):
                block = q[i:i+4]
                sim = block.flatten(0, 1) @ bank.T
                d = .5*(1-sim.view(len(block), q.size(1), len(p.REF), -1).amax(-1))
                legal = abs(p.START[i:i+len(block), None]-p.START[p.REF]) >= p.W
                blocks.append(p.b0.x30_patch_reduce_many(d.cpu().numpy(), legal, device='cuda'))
            grid = data[arm] = np.concatenate(blocks)
            if key == 'col':
                grid = np.tile(grid, (1, 15))
            pts = p.b0.patch_grids_to_official_points(grid, p.START, p.T, p.HARNESS, device='cuda')
            data[arm+'_points'] = pts
            result[arm] = pts.astype(float)
    return result


def coordinate(x, base, cut):
    t = np.column_stack((np.arange(1, p.T+1)/cut, np.ones(p.T)))
    trend = t @ scipy.linalg.lstsq(t[:cut], base[:cut])[0]
    r = base[:cut]-trend[:cut]
    return (x-trend-r.min())/np.ptp(r)


def outside(z):
    return (z < 0) | (z > 1)


def images(mode, name, x, clean, pre):
    gap = np.zeros(p.T, bool)
    if mode == 'F1':
        z = np.stack([pre(x[s:s+p.W]) for s in p.START])
        rgb = p.draw(x, 'F1', name, pre)
    else:
        if mode == 'full':
            z = pre(x)
        elif mode == 'frozen':
            z = coordinate(x, clean, p.T)
            if name == 'clean':
                assert np.allclose(z, pre(clean), atol=1e-13, rtol=0)
        else:
            z = coordinate(x, clean, p.CUT)
            normal = coordinate(clean, clean, p.CUT)
            if mode in ('wide', 'wide_match'):
                z, normal = (z+1)/3, (normal+1)/3
            if mode in ('match', 'wide_match'):
                z = np.where(z < 0, -.1, np.where(z > 1, 1.1, normal.clip(0, 1)))
            if mode == 'gap':
                gap = outside(z)
                z = (normal+1)/3
                z[gap] = np.nan
        rgb = p.draw(z, 'full', name, lambda y: y)
        z = np.stack([z[s:s+p.W] for s in p.START])
    mask = outside(z)
    unique = np.zeros(p.T, bool)
    for s, m in zip(p.START, mask):
        unique[s:s+p.W] |= m
    return rgb, dict(center=int(mask[MID].sum()), total=int(mask.sum()), unique=int(unique.sum()),
                     mask=digest(mask), sign=digest((z > 1).astype('i1')-(z < 0).astype('i1')),
                     gaps=int(gap[SL].sum()), gaps_all=int(gap.sum()), coord=digest(z))


def group(seed, mode, model, pre):
    short = mode in ('full', 'frozen')
    controls = mode in ('match', 'wide_match', 'gap')
    rows = []
    for name, x, a, b, event in p.cases(seed, 'full' if short else 'prefix'):
        start = time.monotonic()
        if name == 'clean':
            clean = x
        rgb, clip = images(mode, name, x, clean, pre)
        tok = p.encode(model, rgb)
        if name == 'clean':
            base = rgb, tok
            if mode == 'frozen':
                frozen = freeze(tok)
        archive = {}
        pairs = p.compare(rgb, tok, base, archive)
        pts = fixed_scores(tok, frozen, archive) if mode == 'frozen' else p.scores(tok, short, archive)
        if name == 'clean':
            clean_grid = {k: archive[k] for k in pts}
        away = (p.START+p.W <= a) | (p.START >= b)
        changed = int(np.any(rgb[away] != base[0][away], axis=(1, 2, 3)).sum())
        delta = max(float(abs(archive[k][away]-clean_grid[k][away]).max()) for k in pts)
        if mode == 'frozen' and event:
            assert changed == delta == 0
        if short:
            pts['max'] = pts['L12patch']
        arms = {}
        for k, v in pts.items():
            m = p.evaluate(v, a, b, event and not controls, k == 'max')
            m['valid'] = np.isfinite(m['values']).tolist()
            assert all(m['valid'])
            arms[k] = m
        dest = OUT/f'{seed}_{mode}_{name}.npz'
        np.savez_compressed(dest, **archive)
        rows.append(dict(name=name, a=a, b=b, event=event and not controls, arms=arms,
                         input_sha=digest(clean if controls else x), source_sha=digest(x),
                         file=dest.name, bytes=dest.stat().st_size, sha=p.sha(dest),
                         rgb=digest(rgb), clip=clip, away_changed=changed, away_delta=delta,
                         pair=pairs[3], seconds=time.monotonic()-start,
                         peak=torch.cuda.max_memory_allocated()))
        print(seed, mode, name, rows[-1]['seconds'])
    return rows


@torch.no_grad()
def main():
    torch.manual_seed(20261217)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    model, pre = p.load()
    OUT.mkdir(exist_ok=True)
    prev = p.OUT/'manifest.json'
    old = json.loads(prev.read_text())
    assert all(p.sha(k) == v for k, v in old['files'].items())
    assert old['gpu'] == torch.cuda.get_device_name() and old['torch'] == torch.__version__
    sig = dict(previous=p.sha(prev), runner=p.sha(__file__), weights=p.SHA)
    for seed in range(6):
        for mode in MODES:
            path = OUT/f'{seed}_{mode}.json'
            if path.exists():
                d = json.loads(path.read_text())
                assert d['signature'] == sig and len(d['rows']) == (16 if mode in MODES[:2] else 5)
                assert all(p.sha(OUT/r['file']) == r['sha'] for r in d['rows'])
                continue
            rows = group(seed, mode, model, pre)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(signature=sig, rows=rows), allow_nan=False))
            tmp.replace(path)


if __name__ == '__main__':
    main()
