"""Workstream B on kuo GPU: phase readouts, RAND-MATCHED, phase shuffle and ordered matching on
the W240 (=A0) and C15 (=A C15_Srel) token caches produced by workstream A. No encoding.

usage: b_run.py [series-substring ...]
"""
import json
import math
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'A'))
import s4_vit4ts as s4          # noqa: E402
import s7_p1 as b0             # noqa: E402
import xlib as L               # noqa: E402
from a_eval import resolve     # noqa: E402

HARNESS = Path(s4.__file__).parent
OUT = L.X/'B/out_v2'
VERSION = 'B-v2-20261216'  # after LUNA_CODE 1 + CODEX 7: pair-local Sinkhorn, matched SHUF, UNM, L12h
QB = 16  # same query chunk as A (cuBLAS shapes identical -> bitwise B0 parity)
DELTAS = (.05, .10, .20, .30)
LAMBDAS = (0., .25, .5, 1., 2., 4.)
RANDM_SEEDS = (0, 1, 2)
SHUF_SEEDS = (0, 1)   # matched: per-reference-window permutation of PH10 column labels
UNM_SEEDS = (0,)      # unmatched negative control: random phase offset per reference window
SEED = 202712162000
ORDERED = tuple(f'{p}{m}' for p in ('ORD-', 'OM-') for m in ('IND', 'FIX', 'SHIFT', 'DTW', 'PERM'))
COLX = ('ORD-COLX30', 'OM-COLX30')


def arm_names():
    return (['B0', 'SAMEPOS', 'SAMECOL'] + [f'PH{int(d*100):02d}' for d in DELTAS] + ['OVL']
            + [f'SOFT{l:g}' for l in LAMBDAS] + [f'RANDM{s}' for s in RANDM_SEEDS] + ['RANDO']
            + [f'SHUF{s}' for s in SHUF_SEEDS] + [f'UNM{s}' for s in UNM_SEEDS])


def reduce(d, valid):
    """T-A1 x30 with per-(query, patch, reference) validity. d, valid: [Q,P,R]."""
    d = torch.where(valid, d, torch.inf)
    n = valid.sum(-1)
    k = torch.ceil(n.float()*0.30).long().clamp(min=1)
    s = torch.sort(d, dim=-1).values
    s = torch.where(torch.isfinite(s), s, torch.zeros_like(s)).cumsum(-1)
    out = s.gather(-1, (k-1).clamp(max=d.shape[-1]-1)[..., None])[..., 0]/k
    return out, n


def dphase(sq, sr, W, p):
    """[Q,15,R,15] circular column-centre phase distance in cycles (anchor cancels)."""
    j = torch.arange(15, device='cuda', dtype=torch.float64)
    d = (sq.double()[:, None, None, None]-sr.double()[None, None, :, None]
         + (j[:, None]-j[None, :])[None, :, None, :]*W/15)
    d = torch.remainder(d, p)
    return (torch.minimum(d, p-d)/p).float()


def dtw_band(D, band=2):
    """D [B,15,15] (diagonal = start correspondence). Returns per-query-column cost [B,15], warp [B]."""
    B, n = D.shape[0], 15
    inf = torch.tensor(float('inf'), device=D.device)
    acc = torch.full((B, n+1, n+1), float('inf'), device=D.device)
    acc[:, 0, 0] = 0
    ptr = torch.zeros((B, n, n), dtype=torch.long, device=D.device)
    for j in range(1, n+1):
        for k in range(max(1, j-band), min(n, j+band)+1):
            c = torch.stack([acc[:, j-1, k-1], acc[:, j-1, k], acc[:, j, k-1]], 0)
            m, a = c.min(0)
            acc[:, j, k] = D[:, j-1, k-1]+m
            ptr[:, j-1, k-1] = a
    cost = torch.full((B, n), float('inf'), device=D.device)
    j = torch.full((B,), n-1, dtype=torch.long, device=D.device)
    k = j.clone()
    steps = torch.zeros(B, dtype=torch.long, device=D.device)
    ar = torch.arange(B, device=D.device)
    alive = torch.ones(B, dtype=torch.bool, device=D.device)
    for _ in range(2*n):
        v = D[ar, j, k]
        cost[ar, j] = torch.where(alive, torch.minimum(cost[ar, j], v), cost[ar, j])
        steps += alive.long()
        a = ptr[ar, j, k]
        done = (j == 0) & (k == 0)
        alive = alive & ~done
        nj = torch.where(alive & (a != 2), j-1, j)
        nk = torch.where(alive & (a != 1), k-1, k)
        j, k = nj.clamp(min=0), nk.clamp(min=0)
    _ = inf
    return cost, (steps-n).float()


def sinkhorn_cost(D, iters=50):
    eps = 0.05*D.flatten(-2).median(-1).values[..., None, None].clamp_min(1e-6)
    K = torch.exp(-(D-D.amin((-1, -2), keepdim=True))/eps)
    u = D.new_ones(D.shape[:-1])
    v = D.new_ones(D.shape[:-1])
    for _ in range(iters):
        u = 1/(K@v[..., None])[..., 0].clamp_min(1e-30)
        v = 1/(K.transpose(-1, -2)@u[..., None])[..., 0].clamp_min(1e-30)
    P = u[..., None]*K*v[..., None, :]
    return (P*D).sum(-1)/P.sum(-1).clamp_min(1e-30)


def ordered(D, sq, sr, W, p, rep, legal, prefix='ORD-'):
    """D [Q,R,15,15]. Returns {arm: (col_scores [Q,15], best_C [Q], warp_of_best [Q])}."""
    Q, R = D.shape[:2]
    jj = torch.arange(15, device='cuda')
    cyc = rep.startswith('C15')
    if cyc:
        shift = torch.round(15*torch.remainder((sq[:, None]-sr[None, :]).double(), p)/p).long() % 15   # [Q,R]
    else:
        shift = torch.zeros((Q, R), dtype=torch.long, device='cuda')
    kfix = (jj[None, None, :]+shift[..., None]) % 15                                                   # [Q,R,15]
    out = {}
    c_ind = D.amin(-1)
    c_fix = D.gather(-1, kfix[..., None])[..., 0]
    if cyc:
        shifts = [(jj+s) % 15 for s in range(15)]
    else:
        shifts = [(jj+s).clamp(0, 14) for s in range(-4, 5)]
    cs = torch.stack([D[..., jj, sh] for sh in shifts], 0)          # [nS,Q,R,15]
    tot = cs.mean(-1)
    best = tot.argmin(0)
    c_shift = cs.gather(0, best[None, ..., None].expand(1, Q, R, 15))[0]
    w_shift = (best if cyc else best-4).float().abs()
    if cyc:
        w_shift = torch.minimum(w_shift, 15-w_shift)
    Droll = D.gather(-1, ((jj[None, None, None, :]+shift[..., None, None]) % 15).expand(Q, R, 15, 15)) \
        if cyc else D
    c_dtw, w_dtw = dtw_band(Droll.reshape(-1, 15, 15))
    c_dtw, w_dtw = c_dtw.reshape(Q, R, 15), w_dtw.reshape(Q, R)
    c_perm = sinkhorn_cost(D.reshape(-1, 15, 15)).reshape(Q, R, 15)
    zeros = torch.zeros((Q, R), device='cuda')
    for name, c, w in ((prefix+'IND', c_ind, zeros), (prefix+'FIX', c_fix, zeros), (prefix+'SHIFT', c_shift, w_shift),
                       (prefix+'DTW', c_dtw, w_dtw), (prefix+'PERM', c_perm, zeros)):
        C = torch.where(legal, c.mean(-1), torch.inf)               # whole-window residual
        n = legal.sum(-1)
        k = torch.ceil(n.float()*0.30).long().clamp(min=1)
        order = C.argsort(-1)
        rank = order.argsort(-1)
        sel = (rank < k[:, None]) & legal
        col = torch.where(sel[..., None], c, 0.).sum(1)/sel.sum(1).clamp(min=1)[:, None]
        bi = order[:, 0]
        out[name] = (col, C.gather(1, bi[:, None])[:, 0], w.gather(1, bi[:, None])[:, 0],
                     (w*sel).sum(1)/sel.sum(1).clamp(min=1))
    # column-level B0: every column picks its own references
    cx, _ = reduce(c_ind.permute(0, 2, 1), legal[:, None, :].expand(-1, 15, -1))
    out[prefix+'COLX30'] = (cx, torch.zeros(Q, device='cuda'), torch.zeros(Q, device='cuda'), torch.zeros(Q, device='cuda'))
    return out


@torch.no_grad()
def score_rep(sid, rep, feats, starts, refs, W, p, m0, extra):
    torch.backends.cuda.matmul.allow_tf32 = False
    n, R = len(starts), len(refs)
    bank = L.bank_of(feats, refs)
    sr = torch.as_tensor(starts[refs], device='cuda')
    names = arm_names()
    grids = {a: np.empty((n, 225), np.float32) for a in names}
    for a in ORDERED+COLX:
        grids[a] = np.empty((n, 225), np.float32)
    ordinfo = {a: np.empty((n, 3), np.float32) for a in ORDERED}
    st = dict(fallback={}, empty_patch={}, valid_frac={}, hist_ph10=np.zeros(16, np.int64),
              hist_ph10_test=np.zeros(16, np.int64))
    hist = {a: np.zeros(16, np.int64) for a in names if a not in ('B0', 'SAMEPOS', 'SAMECOL') and not a.startswith('SOFT')}
    vf = {a: [] for a in names}
    seed = SEED+zlib.crc32((sid+rep).encode())
    rng = np.random.default_rng(seed)
    perm = {s: torch.as_tensor(rng.permuted(np.tile(np.arange(15), (R, 1)), axis=1), device='cuda')
            for s in SHUF_SEEDS}
    unm = {s: torch.as_tensor(rng.uniform(0, p, R), device='cuda') for s in UNM_SEEDS}
    qtest = starts+W > extra['cut']
    cols = torch.arange(225, device='cuda') % 15
    # fixture 'fixed column': cosine between row-mean column features (PCW tokens)
    colf = np.empty((n, 15, feats.shape[-1]), np.float32)
    for i in range(0, n, 256):
        colf[i:i+256] = np.asarray(feats[i:i+256], dtype=np.float32).reshape(-1, 15, 15, feats.shape[-1]).mean(1)
    cbank = L.normalize(torch.as_tensor(colf[refs], device='cuda'))
    for q0 in range(0, n, QB):
        ids = np.arange(q0, min(q0+QB, n))
        Q = len(ids)
        sq = torch.as_tensor(starts[ids], device='cuda')
        legal = torch.as_tensor(np.abs(starts[refs][None, :]-starts[ids][:, None]) >= W, device='cuda')   # [Q,R]
        dph = dphase(sq, sr, W, p)                                                                       # [Q,15,R,15]
        lg = legal[:, None, :, None]
        masks = {f'PH{int(d*100):02d}': (dph <= d+1e-9) & lg for d in DELTAS}
        masks['OVL'] = (dph < W/(15*p)-1e-9) & lg if W/(15*p) < .5 else lg.expand_as(dph)
        cnt = masks['PH10'].sum(-1)                                                                      # [Q,15,R]
        for s in SHUF_SEEDS:   # same per-(query column, reference window) count as PH10, wrong columns
            masks[f'SHUF{s}'] = masks['PH10'].gather(-1, perm[s][None, None].expand(Q, 15, R, 15))
        for s in UNM_SEEDS:
            masks[f'UNM{s}'] = (dphase(sq, sr+unm[s], W, p) <= .10+1e-9) & lg
        g = torch.Generator(device='cuda').manual_seed(seed+q0)
        for s in RANDM_SEEDS:
            keys = torch.rand(dph.shape, generator=g, device='cuda')
            rank = keys.argsort(-1).argsort(-1)
            masks[f'RANDM{s}'] = (rank < cnt[..., None]) & lg
        h = torch.bincount(torch.where(legal[:, None, :].expand_as(cnt), cnt, 16).reshape(-1), minlength=17)[:16]
        st['hist_ph10'] += h.cpu().numpy()
        tq = torch.as_tensor(qtest[ids], device='cuda')[:, None, None]
        ht = torch.bincount(torch.where(legal[:, None, :].expand_as(cnt) & tq, cnt, 16).reshape(-1), minlength=17)[:16]
        st['hist_ph10_test'] += ht.cpu().numpy()
        # Histogram over test query columns x legal reference windows, not raw bank size.
        denom = int(ht.sum())
        for a,histogram in hist.items():
            if a in masks:
                count = masks[a].sum(-1)
                if a.startswith(('RANDM', 'SHUF')):
                    assert torch.equal(count, cnt)
                histogram += torch.bincount(count[(legal[:,None,:]&tq).expand_as(count)],minlength=16).cpu().numpy()
        # RANDO: patch-level Bernoulli with expected count = PH10 allowed (window, patch) pairs
        nleg = legal.sum(-1).clamp(min=1).float()                                                       # [Q]
        prob = (15*cnt.sum(-1).float()/(nleg[:, None]*225)).clamp(max=1)                                 # [Q,15]
        prob = prob[:, cols]                                                                             # [Q,225]
        out = {a: torch.empty((Q, 225, R), device='cuda') for a in names}
        valid = {a: torch.empty((Q, 225, R), dtype=torch.bool, device='cuda') for a in names}
        D = torch.empty((Q, R, 15, 15), device='cuda')
        for r0, r1, sim in L.sim_blocks(feats, bank, ids):
            Rb = r1-r0
            six = sim.view(Q, 15, 15, Rb, 15, 15)
            colmax = six.amax(4)                                    # [Q,qr,qc,Rb,rc]
            dcol = 0.5*(1-colmax)
            out['B0'][:, :, r0:r1] = dcol.amin(-1).reshape(Q, 225, Rb)
            out['SAMEPOS'][:, :, r0:r1] = 0.5*(1-torch.diagonal(sim, dim1=1, dim2=3).transpose(1, 2))
            out['SAMECOL'][:, :, r0:r1] = torch.diagonal(dcol, dim1=2, dim2=4).permute(0, 1, 3, 2).reshape(Q, 225, Rb)
            for a in ('B0', 'SAMEPOS', 'SAMECOL'):
                valid[a][:, :, r0:r1] = legal[:, None, r0:r1]
            for a, m in masks.items():
                mm = m[:, None, :, r0:r1]                              # [Q,1,qc,Rb,rc]
                out[a][:, :, r0:r1] = torch.where(mm, dcol, torch.inf).amin(-1).reshape(Q, 225, Rb)
                valid[a][:, :, r0:r1] = mm.any(-1).expand(Q, 15, 15, Rb).reshape(Q, 225, Rb)
            pen = dph[:, None, :, r0:r1]/0.5
            for lam in LAMBDAS:
                a = f'SOFT{lam:g}'
                out[a][:, :, r0:r1] = (dcol+(lam*m0)*pen).amin(-1).reshape(Q, 225, Rb) if lam else \
                    out['B0'][:, :, r0:r1]
                valid[a][:, :, r0:r1] = legal[:, None, r0:r1]
            rm = torch.rand(sim.shape, generator=g, device='cuda') < prob[:, :, None, None]
            rm &= legal[:, None, r0:r1, None]
            out['RANDO'][:, :, r0:r1] = 0.5*(1-torch.where(rm, sim, -torch.inf).amax(-1))
            valid['RANDO'][:, :, r0:r1] = rm.any(-1)
            touched = rm.reshape(Q,225,Rb,15,15).any(-2).sum(-1)
            hist['RANDO'] += torch.bincount(touched[(legal[:,None,r0:r1]&tq).expand_as(touched)],minlength=16).cpu().numpy()
            D[:, r0:r1] = dcol.mean(1).permute(0, 2, 1, 3)           # [Q,Rb,qc,rc]
            del sim, six, colmax, dcol, rm
        base = b0.x30_patch_reduce_many(out['B0'].cpu().numpy(), legal.cpu().numpy(), device='cuda')
        grids['B0'][ids] = base
        for a in names[1:]:
            if a.startswith('SOFT') or a in ('SAMEPOS', 'SAMECOL'):
                gg = b0.x30_patch_reduce_many(out[a].cpu().numpy(), legal.cpu().numpy(), device='cuda')
                nn = legal.sum(-1)[:, None].expand(Q, 225).cpu().numpy()
            else:
                gg, nn = reduce(out[a], valid[a])
                gg, nn = gg.cpu().numpy(), nn.cpu().numpy()
            fb = nn == 0
            gg[fb] = base[fb]
            st['fallback'][a] = st['fallback'].get(a, 0)+int(fb.sum())
            grids[a][ids] = gg
            fr = (nn/np.maximum(legal.sum(-1).cpu().numpy()[:, None], 1))[qtest[ids]]
            vf[a].append(fr.reshape(-1))
        assert np.array_equal(grids['SOFT0'][ids], base)
        qc = L.normalize(torch.as_tensor(colf[ids], device='cuda'))
        Dcm = (0.5*(1-torch.einsum('qjd,rkd->qrjk', qc, cbank))).contiguous()
        res = ordered(D, sq, sr, W, p, rep, legal)
        res.update(ordered(Dcm, sq, sr, W, p, rep, legal, prefix='OM-'))
        for a, (col, bestC, bestw, selw) in res.items():
            grids[a][ids] = col.cpu().numpy()[:, np.arange(225) % 15]
            if a in ordinfo:
                ordinfo[a][ids] = torch.stack([bestC, bestw, selw], 1).cpu().numpy()
        del out, valid, D, Dcm, masks
    for a in names[1:]:
        v = np.concatenate(vf[a]) if vf[a] else np.zeros(0)
        st['valid_frac'][a] = L.quantiles(v)
        st['empty_patch'][a] = float((v == 0).mean()) if len(v) else None
    st['hist'] = {k:v.tolist() for k,v in hist.items()}
    st['hist_ph10'] = st['hist_ph10'].tolist()
    st['hist_ph10_test'] = st['hist_ph10_test'].tolist()
    return grids, ordinfo, st


def config():
    return dict(DELTAS=DELTAS, LAMBDAS=LAMBDAS, RANDM_SEEDS=RANDM_SEEDS, SHUF_SEEDS=SHUF_SEEDS, UNM_SEEDS=UNM_SEEDS,
                SEED=SEED, QB=QB, RB=L.RB, sinkhorn='eps=0.05*median per 15x15 matrix, 50 iters',
                shuf='per-reference-window permutation of PH10 column labels',
                unm='random phase offset U[0,P0) per reference window (count not matched)')


def points_of(rep, grids, starts, T, W):
    if rep.startswith('W240'):
        b0.W = 240
        return b0.patch_grids_to_official_points(grids, starts, T, HARNESS, device='cuda')
    return L.stitch(grids, starts, T, W, s4)[0]


def fingerprint(starts, refs, arm, m0):
    return dict(starts_sha=L.hashlib.sha256(starts.tobytes()).hexdigest(),
                refs_sha=L.hashlib.sha256(refs.tobytes()).hexdigest(),
                m0_source='A L12 grid median', a_arm=arm, m0=m0)


def verify(f, want, path):
    old = json.loads(str(f['stats']))
    # v2 stored the arrays themselves. Check them too, even for newly hashed files.
    actual = fingerprint(f['starts'], f['refs'], old['a_arm'], old['m0'])
    for key in ('starts_sha', 'refs_sha'):
        old.setdefault(key, actual[key])
    bad = [k for k, v in want.items() if old.get(k) != v or actual.get(k, v) != v]
    if bad:
        raise ValueError(f'{path}: stale output ({bad}); refuse to mix versions')


REPS = ('W240', 'C15', 'W240-L6', 'C15-L6', 'W240-L12h')


def verified_inputs(r):
    verified = {}
    if not run(r, verified=verified) or set(verified) != set(REPS):
        raise ValueError(f"incomplete v2: {r['id']}; missing {sorted(set(REPS)-set(verified))}")
    return verified


def run(r, *, verified=None):
    """With a fresh verified dict, only validate existing outputs; never compute."""
    sid, T, cut, p = r['id'], int(r['T']), int(r['train_end']), int(r['P0'])
    od = OUT/L.key(sid)
    od.mkdir(parents=True, exist_ok=True)
    pp = L.X/'A/out'/L.key(sid)/'plan.json'
    if not pp.exists():
        return False
    aplan = json.loads(pp.read_text())
    done = True
    for rep, aname, layer in (('W240', 'A0', 'L12'), ('C15', 'C15_Srel', 'L12'),
                              ('W240-L6', 'A0', 'L6'), ('C15-L6', 'C15_Srel', 'L6'), ('W240-L12h', 'A0', 'L12h')):
        path = od/f'{rep}.npz'
        real = resolve(aplan, aname)
        if real is None:
            done = False
            print('incomplete: missing required arm', sid, rep, aname, flush=True)
            continue
        fam = ('L6_' if layer == 'L6' else '')+('W240' if rep.startswith('W240') else 'C15')
        mp = L.CACHE/L.key(sid)/f'{fam}.json'
        if not (L.X/'A/out'/L.key(sid)/f'{real}.npz').exists() or not mp.exists() or \
                'sha256' not in json.loads(mp.read_text()):
            done = False
            continue
        t = time.monotonic()
        with np.load(L.X/'A/out'/L.key(sid)/f'{real}.npz') as f:
            starts, refs, agrid, apts = f['starts'], f['refs'], f['grids'], f['points']
            ast = json.loads(str(f['stats']))
        W = ast['W']
        meta = json.loads(mp.read_text())
        tsha = L.sha_file(mp.with_suffix('.npy'))
        cst = np.load(mp.with_name(f'{fam}_starts.npy'))
        if tsha != meta['sha256'] or L.hashlib.sha256(cst.tobytes()).hexdigest() != meta['starts_sha']:
            raise ValueError(f'{mp}: invalid cache')
        m0 = float(np.median(agrid))
        want = dict(version=VERSION, config=json.loads(json.dumps(config())), token_sha=tsha,
                    id=sid, rep=rep, layer=layer, P0=p, W=W, S=ast['S'], **fingerprint(starts, refs, real, m0))
        if path.exists():
            with np.load(path) as f:
                verify(f, want, path)
            if verified is not None:
                verified[rep] = want
            continue
        if verified is not None:
            done = False
            continue
        tok = np.load(mp.with_suffix('.npy'), mmap_mode='r')
        assert tok.dtype == (np.float16 if layer == 'L6' else np.float32)
        idx = np.searchsorted(cst, starts)
        assert np.array_equal(cst[idx], starts)
        with tempfile.TemporaryDirectory(dir=L.X/'scratch') as td:
            raw = np.asarray(tok[idx], dtype=np.float32)
            if layer == 'L12h':     # same-precision control for the FP16 L6 cache
                raw = raw.astype(np.float16).astype(np.float32)
            feats = b0.fit_pcw_official(raw, harness_dir=HARNESS,
                                        scratch_dir=Path(td))
            grids, ordinfo, st = score_rep(sid, rep, feats, starts, refs, W, p, m0, dict(cut=cut))
            del feats
        pts = {a: points_of(rep, g, starts, T, W) for a, g in grids.items()}
        if layer == 'L12':
            assert np.array_equal(grids['B0'], agrid), 'B0 grid differs from workstream A'
            assert np.array_equal(np.nan_to_num(pts['B0'], nan=-9), np.nan_to_num(apts, nan=-9))
        st.update(**want, n_views=int(len(starts)),
                  n_refs=int(len(refs)), seconds=time.monotonic()-t,
                  token_cache=str(L.CACHE/L.key(sid)/f'{fam}.npy'))
        L.save_npz(path, **{'pts_'+a: v for a, v in pts.items()}, **{'grid_'+a: g.astype(np.float16) for a, g in grids.items()},
                   refs=refs, release=starts+W, coverage=np.arange(T)<starts[-1]+W,
                   **{'ord_'+a: v for a, v in ordinfo.items()}, starts=starts, stats=st)
        print(time.strftime('%T'), sid[:40], rep, W, len(starts), f'{time.monotonic()-t:.0f}s',
              {k: v for k, v in st['fallback'].items() if v}, flush=True)
    return done


def main():
    import encode_s7_tokens as enc
    torch.cuda.set_per_process_memory_fraction(.25)
    _ = enc
    (L.X/'scratch').mkdir(exist_ok=True)
    rs = sorted(L.rows(), key=lambda r: int(r['T']))
    if sys.argv[1:]:
        rs = [r for r in rs if any(a in r['id'] for a in sys.argv[1:])]
    pending = list(rs)
    while pending:     # follow workstream A series by series (A finalizes the cache sha last)
        pending = [r for r in pending if not run(r)]
        if pending:
            if not _a_running():
                pending = [r for r in pending if not run(r)]
                break
            time.sleep(60)
    assert not pending, pending
    print('DONE', 'unfinished:', [r['id'] for r in pending], flush=True)


def _a_running():
    import subprocess
    return subprocess.run(['pgrep', '-f', 'venv_a0/bin/python (a_run|l6_encode)'], capture_output=True).returncode == 0


if __name__ == '__main__':
    main()
_ = math
