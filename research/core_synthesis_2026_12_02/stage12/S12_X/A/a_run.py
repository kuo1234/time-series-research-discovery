"""Workstream A on kuo GPU: encode each W family once (raw-token cache), then score every
(W, stride) arm with unrestricted B0-style x30 matching. Restartable; one GPU process.

usage: a_run.py [series-substring ...]
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import encode_s7_tokens as enc
import s4_vit4ts as s4
import s7_p1 as b0
import xlib as L

HARNESS = Path(s4.__file__).parent
OUT = L.X/'A/out'
KEEP = {'W240': 'float32', 'C15': 'float32', 'C5': 'float16', 'C3': 'float16'}  # others: deleted


def families(p):
    return {'W240': 240, 'C15': p, 'C7.5': 2*p, 'C5': 3*p, 'C3': 5*p, 'C60': max(8, round(p/4))}


def arms(T, p, t0):
    """name -> (family, W, S, offset, kind). Duplicated (S, offset) inside a family are aliased."""
    out, seen = {}, {}
    for fam, W in families(p).items():
        if W < 8 or W > T:
            continue
        cand = []
        if fam == 'W240':
            cand += [('A0', 60, 0, 'official'), ('W240_Srel', L.s_rel(p), 0, 'x'), ('W240_S240', 240, 0, 'x')]
        else:
            if W >= 60:
                cand.append((f'{fam}_S60', 60, 0, 'x'))
            cand.append((f'{fam}_Srel', L.s_rel(p), 0, 'x'))
            cand.append((f'{fam}_SW4', max(1, round(W/4)), 0, 'x'))
            if fam != 'C60':
                cand.append((f'{fam}_ALN', W, t0 % p, 'x'))   # period-aligned non-overlap
        if fam == 'C15':
            if W >= 60:
                cand.append(('C15_S60_PER1', 60, 0, 'per1'))
            cand.append(('C15_UNION', L.s_rel(p), t0 % p, 'union'))
        for name, S, off, kind in cand:
            k = (fam, S, off, kind if kind in ('official', 'per1', 'union') else 'x')
            if k in seen:
                out[seen[k]]['alias'].append(name)
                continue
            seen[k] = name
            out[name] = dict(fam=fam, W=W, S=S, offset=off, kind=kind, alias=[])
    return out


def arm_starts(a, T, p):
    W, S, off = a['W'], a['S'], a['offset']
    if a['kind'] in ('official', 'per1'):
        on = np.arange(0, T-W+1, S, dtype=np.int64)
        return on, np.zeros(len(on), bool)
    if a['kind'] == 'union':
        s1, e1 = L.grid(T, W, S, 0)
        s2, e2 = L.grid(T, W, W, off)
        on = np.union1d(s1, s2)
        extra = np.setdiff1d(np.union1d(e1, e2), on)
    else:
        on, extra = L.grid(T, W, S, off)
    starts = np.union1d(on, extra)
    return starts, np.isin(starts, extra)


ENCODER = 'ViT-B-16-plus-240 laion400m_e31 sha 8fb26589, upstream 0be0fc5, layer12 P, FP32, batch 32'
RENDER = 'Agg 240x240, upstream preprocess (whole-series detrend+minmax), lw1, marker * .1, x [s,s+W-1]'
WEIGHTS = '8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'


def verified(sid, fam, W, starts, z, dtype='float32', legacy=False):
    d = L.CACHE/L.key(sid)
    path = d/f'{fam}.npy'
    m = json.loads((d/f'{fam}.json').read_text())
    st = np.load(d/f'{fam}_starts.npy')
    tok = np.load(path, mmap_mode='r')
    expected = dict(id=sid, key=L.key(sid), family=fam, W=W, dtype=dtype,
                    n=len(st), shape=[len(st),225,896], encoder=ENCODER, render=RENDER,
                    z_sha=L.hashlib.sha256(z.tobytes()).hexdigest(),
                    starts_sha=L.hashlib.sha256(st.tobytes()).hexdigest())
    if not legacy or 'weights' in m:
        expected['weights'] = WEIGHTS
    for k,v in expected.items():
        if m.get(k) != v:
            raise ValueError(f'{sid}/{fam}: stale {k}')
    if (s4.WEIGHTS_SHA256 != WEIGHTS or list(tok.shape) != m['shape'] or tok.dtype != dtype
            or not np.array_equal(st, starts) or L.sha_file(path) != m.get('sha256')):
        raise ValueError(f'{sid}/{fam}: invalid token fingerprint')
    return tok, st, m


def cached_tokens(sid, fam, W, starts, z, model):
    d = L.CACHE/L.key(sid)
    d.mkdir(parents=True, exist_ok=True)
    path, spath, meta = d/f'{fam}.npy', d/f'{fam}_starts.npy', d/f'{fam}.json'
    if meta.exists():
        try:
            return verified(sid, fam, W, starts, z)
        except (ValueError, OSError, EOFError) as error:
            print('reject cache; rebuilding', error)
            meta.unlink()
    t = time.monotonic()
    tok = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(starts), 225, 896))
    if fam == 'W240':
        # Preserve the original batch membership, including the final partial batch.
        base = np.arange(0, len(z)-239, 60)
        for group in (base, np.setdiff1d(starts, base)):
            for j, images in L.render(z, W, group):
                ids = np.searchsorted(starts, group[j:j+len(images)])
                tok[ids] = model.encode_image(torch.from_numpy(images).cuda(),16,use_mask=False)[2].squeeze(2).float().cpu().numpy()
    else:
        L.encode(model, z, W, starts, tok)
    tok.flush()
    np.save(spath, starts)
    m = dict(id=sid, key=L.key(sid), family=fam, W=int(W), n=int(len(starts)), dtype='float32',
             shape=[int(len(starts)), 225, 896], encode_seconds=time.monotonic()-t,
             render='Agg 240x240, upstream preprocess (whole-series detrend+minmax), lw1, marker * .1, x [s,s+W-1]',
             encoder='ViT-B-16-plus-240 laion400m_e31 sha 8fb26589, upstream 0be0fc5, layer12 P, FP32, batch 32',
             z_sha=L.hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest(),
             starts_sha=L.hashlib.sha256(starts.tobytes()).hexdigest())
    m.update(weights=WEIGHTS, sha256=L.sha_file(path), bytes=path.stat().st_size)
    meta.write_text(json.dumps(m, indent=1))
    return np.load(path, mmap_mode='r'), starts, m


def finalize_cache(sid, fam):
    d = L.CACHE/L.key(sid)
    path, meta = d/f'{fam}.npy', d/f'{fam}.json'
    if not meta.exists():
        return
    m = json.loads(meta.read_text())
    keep = KEEP.get(fam)
    if keep is None:
        path.unlink(missing_ok=True)
        m.update(dtype='deleted', sha256=None)
    elif keep == 'float16' and m['dtype'] == 'float32':
        src = np.load(path, mmap_mode='r')
        tmp = d/f'{fam}.f16.npy'
        dst = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=src.shape)
        for i in range(0, len(src), 256):
            dst[i:i+256] = src[i:i+256].astype(np.float16)
        dst.flush()
        del src, dst
        tmp.replace(path)
        m.update(dtype='float16')
        m.pop('sha256', None)
    if m['dtype'] != 'deleted' and 'sha256' not in m:
        m['sha256'] = L.sha_file(path)
        m['bytes'] = path.stat().st_size
    meta.write_text(json.dumps(m, indent=1))
    with open(L.CACHE/'manifest.jsonl', 'a') as f:
        f.write(json.dumps(m)+'\n')


@torch.no_grad()
def run_series(r, model, preprocess):
    sid, T, cut, p = r['id'], int(r['T']), int(r['train_end']), int(r['P0'])
    x, _ = L.load(sid)
    assert len(x) == T
    t0 = L.anchor(x, cut, p)
    z = np.asarray(preprocess(x), dtype=np.float64)
    od = OUT/L.key(sid)
    od.mkdir(parents=True, exist_ok=True)
    plan = arms(T, p, t0)
    (od/'plan.json').write_text(json.dumps(dict(id=sid, T=T, cut=cut, P0=p, t0=t0, arms=plan), indent=1))
    for fam in dict.fromkeys(a['fam'] for a in plan.values()):
        todo = {n: a for n, a in plan.items() if a['fam'] == fam and not (od/f'{n}.npz').exists()}
        if not todo:
            continue
        W = families(p)[fam]
        allst = np.unique(np.concatenate([arm_starts(a, T, p)[0] for a in plan.values() if a['fam'] == fam]))
        tok, st, meta = cached_tokens(sid, fam, W, allst, z, model)
        for name, a in todo.items():
            t = time.monotonic()
            starts, extra = arm_starts(a, T, p)
            idx = np.searchsorted(st, starts)
            assert np.array_equal(st[idx], starts)
            on = np.flatnonzero(~extra)
            refs = on[b0.reference_ids(len(on))]
            with tempfile.TemporaryDirectory(dir=L.X/'scratch') as td:
                feats = b0.fit_pcw_official(np.asarray(tok[idx], dtype=np.float32), harness_dir=HARNESS,
                                            scratch_dir=Path(td))
                t_pcw = time.monotonic()-t
                grids, nlegal = L.knn_unrestricted(feats, starts, refs, a['W'], b0)
                del feats
            t_knn = time.monotonic()-t-t_pcw
            extra_out = {}
            if a['kind'] == 'official':
                b0.W = 240
                pts = b0.patch_grids_to_official_points(grids, starts, T, HARNESS, device='cuda')
                cov = np.zeros(T, bool)
                cov[:starts[-1]+240] = True
                store = np.load(L.STORE/L.key(sid)/'B0.npy')
                err = float(np.max(np.abs(pts-store)))
                assert err == 0, err
                extra_out['b0_store_err'] = err
                px, _ = L.stitch(grids, starts, T, 240, s4)
                extra_out['explicit_vs_official_covered_maxdiff'] = float(np.nanmax(np.abs(px[cov]-pts[cov])))
            elif a['kind'] == 'per1':
                first = int(np.searchsorted(starts+a['W'], cut, side='right'))
                pts_t, off = L.stitch_per1(grids[first:], starts[first:], T, a['W'], s4)
                pts = np.full(T, np.nan, np.float32)
                pts[off:] = pts_t
                cov = np.zeros(T, bool)
                cov[:starts[-1]+a['W']] = True
            else:
                pts, cov = L.stitch(grids, starts, T, a['W'], s4)
            qtest = starts+a['W'] > cut
            stats = dict(a, id=sid, n_views=int(len(starts)), n_on=int(len(on)), n_refs=int(len(refs)),
                         n_extra=int(extra.sum()), t0=t0, pcw_seconds=t_pcw, knn_seconds=t_knn,
                         seconds=time.monotonic()-t, coverage_test=float(cov[cut:].mean()),
                         legal_all=L.legal_hist(nlegal, len(refs)),
                         legal_test=L.legal_hist(nlegal[qtest], len(refs)),
                         cache_dtype_final=KEEP.get(fam, 'deleted'), **extra_out)
            L.save_npz(od/f'{name}.npz', points=pts, cov=cov, starts=starts, extra=extra, refs=refs,
                       grids=grids, nlegal=nlegal, stats=stats)
            print(time.strftime('%T'), sid[:40], name, a['W'], a['S'], len(starts),
                  f"pcw {t_pcw:.1f}s knn {t_knn:.1f}s", extra_out, flush=True)
        del tok
        finalize_cache(sid, fam)


def main():
    enc.MEMORY_FRACTION = .25
    args = SimpleNamespace(harness_dir=HARNESS, expected_commit='0be0fc5',
                           upstream_src=L.DATA/'S4_BENCH/code/upstream/src',
                           weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
    _, _, _, model, preprocess, *_ = enc.load_encoder(args)
    os.chdir(L.X/'A')
    (L.X/'scratch').mkdir(exist_ok=True)
    L.CACHE.mkdir(exist_ok=True)
    rs = sorted(L.rows(), key=lambda r: int(r['T']))
    if sys.argv[1:]:
        rs = [r for r in rs if any(a in r['id'] for a in sys.argv[1:])]
    for r in rs:
        free = shutil.disk_usage(L.X).free/2**30
        assert free > 30, f'disk free {free:.0f} GiB'
        run_series(r, model, preprocess)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
