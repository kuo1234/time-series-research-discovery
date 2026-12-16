"""T-A1 patch-level arms on kuo GPU: B0, SAMEPOS, PHASE, RAND.

One encode per series. Distances mirror s7_p1.patch_distance_matrix (16 queries,
128-reference chunks, TF32 off); B0 itself goes through b0.x30_patch_reduce_many.
"""
import csv, json, os, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import encode_s7_tokens as enc
import s4_vit4ts as s4
import s7_p1 as b0
from choose import DATA, STORE, key, load

ROOT = Path.cwd()
OUT = ROOT/'ta1'
HARNESS = Path(s4.__file__).parent
ARMS = ('B0', 'SAMEPOS', 'PHASE', 'RAND')
SEED = 202712161900
QB, RB = 16, 128
COL = torch.arange(225) % 15  # ViT tokens are row-major; column = time


def reduce(d, valid):
    """x30 with per-(query, patch) valid sets; d [Q,P,R], valid [Q,P,R]."""
    d = torch.where(valid, d, torch.inf)
    n = valid.sum(-1)
    k = torch.ceil(n.float()*0.30).long().clamp(min=1)
    s = torch.sort(d, dim=-1).values
    s = torch.where(torch.isfinite(s), s, torch.zeros_like(s)).cumsum(-1)
    out = s.gather(-1, (k-1).clamp(max=d.shape[-1]-1)[..., None])[..., 0]/k
    return out, n


def phase_ok(sq, sr, p):
    """[Q,R,15,15]: column phase circular distance <= 0.1 cycle, in half points."""
    j = torch.arange(15, device='cuda')
    d = (2*(sq[:, None, None, None]-sr[None, :, None, None])
         + 32*(j[:, None]-j[None, :])).remainder(2*p)
    return 5*torch.minimum(d, 2*p-d) <= p


def features(x, encoder, tmp):
    model, preprocess, draw = encoder
    _, views = s4.render_views(x, preprocess, draw, .1, tmp)
    tokens = np.lib.format.open_memmap(tmp/'tokens.npy', mode='w+', dtype=np.float32,
                                       shape=(len(views), 225, 896))
    for i in range(0, len(views), 32):
        patch = model.encode_image(torch.from_numpy(views[i:i+32]).cuda(), s4.PATCH,
                                   use_mask=False)[2]
        tokens[i:i+32] = patch.squeeze(2).float().cpu().numpy()
    del views
    return b0.fit_pcw_official(tokens, harness_dir=HARNESS, scratch_dir=tmp)


@torch.no_grad()
def score(x, p, rng, encoder):
    starts = np.arange(0, len(x)-239, 60)
    refs = b0.reference_ids(len(starts))
    R = len(refs)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        feats = features(x, encoder, Path(td))
        bank = torch.as_tensor(np.ascontiguousarray(feats[refs]), device='cuda')
        bank = bank/bank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sr = torch.as_tensor(starts[refs], device='cuda')
        grids = {a: np.empty((len(starts), 225), np.float32) for a in ARMS}
        stats = dict(phase_fallback=0, rand_fallback=0, phase_pairs=0, b0_pairs=0)
        torch.backends.cuda.matmul.allow_tf32 = False
        for q0 in range(0, len(starts), QB):
            ids = np.arange(q0, min(q0+QB, len(starts)))
            Q = len(ids)
            q = torch.as_tensor(np.ascontiguousarray(feats[ids]), device='cuda')
            q = q/q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            legal_np = np.stack([b0.legal_reference_mask(starts, i, refs, 240) for i in ids])
            legal = torch.as_tensor(legal_np, device='cuda')
            ok = phase_ok(torch.as_tensor(starts[ids], device='cuda'), sr, p) & legal[:, :, None, None]
            # Per query patch: allowed (window, patch) pairs; RAND draws the same count.
            # 15 reference patches (rows) per allowed (window, column).
            count = 15*ok.sum((1, 3))[:, COL.cuda()].cpu().numpy()       # [Q,225]
            rand = torch.zeros((Q, 225, R, 225), dtype=torch.bool, device='cuda')
            for a, i in enumerate(ids):
                pos = np.flatnonzero(legal_np[a])
                flat = []
                for patch in range(225):
                    k = int(count[a, patch])
                    if k:
                        draw = rng.choice(len(pos)*225, k, replace=False, shuffle=False)
                        flat.append((patch*R+pos[draw//225])*225+draw % 225)
                if flat:
                    rand[a].view(-1)[torch.as_tensor(np.concatenate(flat), device='cuda')] = True
            out = {a: torch.empty((Q, 225, R), device='cuda') for a in ARMS}
            for r0 in range(0, R, RB):
                r1 = min(R, r0+RB)
                sim = (q.reshape(-1, 896) @ bank[r0:r1].reshape(-1, 896).T).reshape(Q, 225, r1-r0, 225)
                out['B0'][:, :, r0:r1] = 0.5*(1-sim.amax(-1))
                out['SAMEPOS'][:, :, r0:r1] = 0.5*(1-torch.diagonal(sim, dim1=1, dim2=3).transpose(1, 2))
                six = sim.view(Q, 15, 15, r1-r0, 15, 15)
                m = ok[:, r0:r1].permute(0, 2, 1, 3)[:, None, :, :, None, :]
                out['PHASE'][:, :, r0:r1] = 0.5*(1-torch.where(m, six, -torch.inf).amax((4, 5)).reshape(Q, 225, r1-r0))
                out['RAND'][:, :, r0:r1] = 0.5*(1-torch.where(rand[:, :, r0:r1], sim, -torch.inf).amax(-1))
                del sim, six
            base = b0.x30_patch_reduce_many(out['B0'].cpu().numpy(), legal_np, device='cuda')
            mine, _ = reduce(out['B0'], legal[:, None, :].expand(-1, 225, -1))
            assert np.allclose(mine.cpu().numpy(), base, atol=1e-6)
            grids['B0'][ids] = base
            grids['SAMEPOS'][ids] = reduce(out['SAMEPOS'], legal[:, None, :].expand(-1, 225, -1))[0].cpu().numpy()
            for arm, valid in [('PHASE', ok.any(3)[:, :, COL.cuda()].permute(0, 2, 1)),
                               ('RAND', rand.any(-1))]:
                g, n = reduce(out[arm], valid)
                g, n = g.cpu().numpy(), n.cpu().numpy()
                g[n == 0] = base[n == 0]
                stats[arm.lower()+'_fallback'] += int((n == 0).sum())
                grids[arm][ids] = g
            stats['phase_pairs'] += int(count.sum())
            stats['b0_pairs'] += int(legal_np.sum())*225*225
            del rand, out
        points = {a: b0.patch_grids_to_official_points(grids[a], starts, len(x), HARNESS, device='cuda')
                  for a in ARMS}
    return points, grids, stats


def save(path, points, grids, stats, **extra):
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **points, **{'grid_'+a: g for a, g in grids.items()},
             stats=json.dumps({**stats, **extra}))
    tmp.replace(path)


def toy():
    t = np.arange(480)/480
    cycle = np.r_[np.sin(2*np.pi*t), np.sin(8*np.pi*t)]
    x = np.tile(cycle, 16)
    a = 8*len(cycle)
    x[a:a+960] = np.roll(cycle, 480)
    return x, a


def main():
    enc.MEMORY_FRACTION = .25
    args = SimpleNamespace(harness_dir=HARNESS, expected_commit='0be0fc5',
        upstream_src=DATA/'S4_BENCH/code/upstream/src',
        weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
    encoder = enc.load_encoder(args)[3:6]
    os.chdir(ROOT)  # load_encoder changes directory
    for d in ('pilot', 'shape'):
        (OUT/d).mkdir(parents=True, exist_ok=True)
    # Separate default_rng(SEED) streams per cohort, each in ID / start / patch order.
    rng = np.random.default_rng(SEED)
    for r in sorted(csv.DictReader(open('selected.csv')), key=lambda r: r['id']):
        t = time.monotonic()
        x, _ = load(r['id'])
        points, grids, stats = score(x, int(r['P0']), rng, encoder)
        err = float(np.max(np.abs(points['B0']-np.load(STORE/key(r['id'])/'B0.npy'))))
        save(OUT/'pilot'/(key(r['id'])+'.npz'), points, grids, stats, b0_store_err=err,
             seconds=time.monotonic()-t)
        print('pilot', r['id'], err, stats, time.monotonic()-t, flush=True)
    x, a = toy()
    points, grids, stats = score(x, 960, np.random.default_rng(SEED), encoder)
    save(OUT/'toy.npz', points, grids, stats, a=a)
    print('toy', {k: float(v[a:a+960].max()) for k, v in points.items()}, stats, flush=True)
    rng = np.random.default_rng(SEED)
    with np.load(OUT/'shape/injected.npz') as f:
        design = json.loads(str(f['design']))
        names = [n for n in f.files if n != 'design']
        series = {n: f[n] for n in names}
    order = sorted(zip(names, design), key=lambda t: t[1]['id'])
    for name, d in order:
        t = time.monotonic()
        points, grids, stats = score(series[name].astype(float), d['p'], rng, encoder)
        save(OUT/'shape'/(name+'.npz'), points, grids, stats, design=d, seconds=time.monotonic()-t)
        print('shape', name, d['id'], stats, time.monotonic()-t, flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
