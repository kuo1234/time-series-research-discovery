"""Paired offline diagnostic; no benchmark loader."""
import hashlib
import json
import os
import resource
import socket
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import open_clip
import scipy.linalg
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score
import s4_vit4ts as s4
import s7_p1 as b0

T, CUT, S, W = 8580, 2400, 5400, 240
START = np.arange(0, T-W+1, 60)
TEST = START[START >= CUT]
REF = b0.reference_ids(len(START))
LAYERS = (3, 6, 9, 12)
ROOT = Path.cwd()
PER = ROOT/'S12_PERIOD'
WEIGHT = PER/'model.pt'
HARNESS = Path(s4.__file__).parent
SHA = '8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'
OUT = ROOT/'out'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load():
    assert sha(WEIGHT) == SHA == s4.WEIGHTS_SHA256
    _, clip, preprocess, _, _ = s4.load_source(PER/'src', '0be0fc5')
    os.chdir(ROOT)
    create = open_clip.create_model_and_transforms

    def local(name, **kw):
        assert kw['pretrained'] == 'laion400m_e31'
        kw['pretrained'] = str(WEIGHT)
        return create(name, **kw)

    with patch.object(open_clip, 'create_model_and_transforms', local):
        model = clip(device=torch.device('cuda')).eval()
    assert sha(WEIGHT) == SHA
    return model, preprocess


def cases(seed, mode):
    rng = np.random.default_rng(seed)
    u = np.arange(T)*2*np.pi/(37, 83, 151)[seed//2] + rng.uniform(0, 2*np.pi)
    x = np.sin(u) + .22*np.cos(3*u) + rng.normal(0, .055, T)
    yield 'clean', x, S, S+W, False
    if mode == 'full':
        for w in (1, 4, 16, 64):
            for pos, c in [('center', 120), ('border', 112), ('edge', w//2)]:
                a = S+c-w//2
                y = x.copy()
                y[a:a+w] += .65*(-1)**seed
                yield f'{pos}{w}', y, a, a+w, True
        yield 'roll', np.roll(x, 1), S, S+W, False
        yield 'thick', x, S, S+W, False
        yield 'noaa', x, S, S+W, False
    else:
        for name in ('shift', 'double', 'jump', 'drift'):
            y = x.copy()
            a, b = (S+112, S+128) if name == 'jump' else (S, S+W)
            if name == 'double':
                y[a:b] *= 2
            else:
                y[a:b] += np.linspace(0, .4, W) if name == 'drift' else 1
            yield name, y, a, b, name != 'drift'


def draw(x, mode, name, preprocess):
    if mode == 'prefix':
        t = np.column_stack((np.arange(1, T+1)/CUT, np.ones(T)))
        z = x-t@scipy.linalg.lstsq(t[:CUT], x[:CUT])[0]
        z = (z-z[:CUT].min())/np.ptp(z[:CUT])
    elif mode == 'full':
        z = preprocess(x)
    fig = Figure(figsize=(2.4, 2.4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    line, = ax.plot([], [], linewidth=1, marker='*', markersize=.1, color='black')
    ax.set(ylim=(0, 1), xticks=[], yticks=[])
    rgb = np.empty((len(START), W, W, 3), np.uint8)
    for i, s in enumerate(START):
        line.set_linewidth(1.2 if s == S and name == 'thick' else 1)
        line.set_antialiased(not (s == S and name == 'noaa'))
        line.set_data(np.arange(s, s+W, dtype=float),
                      preprocess(x[s:s+W]) if mode == 'F1' else z[s:s+W])
        ax.set_xlim(s, s+W-1)
        canvas.draw()
        rgb[i] = np.asarray(canvas.buffer_rgba())[:, :, :3]
    return rgb


def encode(model, rgb):
    v = model.model.visual
    blocks = []
    handles = [v.transformer.resblocks[l-1].register_forward_hook(
        lambda m, i, o: blocks.append(o)) for l in LAYERS]
    out = np.empty((4, len(rgb), 225, 896), np.float32)
    try:
        for i in range(0, len(rgb), 8):
            blocks.clear()
            im = rgb[i:i+8].transpose(0, 3, 1, 2).astype(np.float32)/255
            native = model.encode_image(torch.from_numpy(im.copy()).cuda(), 16,
                                        use_mask=False)[2].squeeze(2)
            assert len(blocks) == 4
            for j, h in enumerate(blocks):
                if h.shape[0] == 226:
                    h = h.transpose(0, 1)
                tok = v.ln_post(h[:, 1:])
                if j == 3:
                    assert torch.equal(tok, native)
                out[j, i:i+len(im)] = tok.cpu().numpy()
    finally:
        for h in handles:
            h.remove()
    return out


def nn(unit):
    bank = unit[REF].flatten(0, 1)
    grids = []
    for i in range(0, len(unit), 4):
        q = unit[i:i+4]
        sim = q.flatten(0, 1) @ bank.T
        d = .5*(1-sim.reshape(len(q), q.size(1), len(REF), -1).amax(-1))
        legal = abs(START[i:i+len(q), None]-START[REF]) >= W
        grids.append(b0.x30_patch_reduce_many(d.cpu().numpy(), legal, device='cuda'))
    return np.concatenate(grids)


def scores(tokens, full, archive):
    result = {}
    for l, x in zip(LAYERS, tokens):
        if not full and l != 12:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            f = b0.fit_pcw_official(x, harness_dir=HARNESS, scratch_dir=tmp)
            unit = torch.nn.functional.normalize(torch.as_tensor(f, device='cuda'), dim=-1)
        for read in ('patch', 'col') if full else ('patch',):
            arm = f'L{l}{read}'
            if read == 'col':
                unit = torch.nn.functional.normalize(unit.view(len(unit), 15, 15, -1).mean(1), dim=-1)
            grid = nn(unit)
            archive[arm] = grid
            if read == 'col':
                grid = np.tile(grid, (1, 15))
            pts = b0.patch_grids_to_official_points(grid, START, T, HARNESS, device='cuda')
            archive[arm+'_points'] = pts
            result[arm] = pts.astype(float)
    return result


def evaluate(pts, a, b, event, maximum):
    mat = np.stack([pts[s:s+W] for s in TEST])
    val = mat.max(1) if maximum else mat.mean(1)
    order = np.argsort(-val, kind='stable')
    keep = []
    for i in order:
        if all(abs(TEST[i]-TEST[j]) >= 120 for j in keep):
            keep.append(int(i))
    overlap = (TEST < b) & (TEST+W > a)
    k = (len(TEST)+99)//100
    assert k == 1 and len(TEST) == 100
    y = (np.arange(CUT, T) >= a) & (np.arange(CUT, T) < b) & event
    p = pts[CUT:]
    q = np.quantile(pts[:CUT], .99)
    fp = (p > q) & ~y
    center = int(np.flatnonzero(TEST == S)[0])
    return dict(values=val.tolist(), nms=keep, top=int(TEST[keep[0]]),
                target=int(overlap[keep[0]]), rank=1+int(np.flatnonzero(overlap[keep])[0]),
                center_raw=1+int(np.flatnonzero(order == center)[0]),
                center_nms=1+keep.index(center) if center in keep else None,
                p99=q, tail=np.quantile(p[~y], .99), fp=int(fp.sum()), normal=int(sum(~y)),
                runs=int(np.diff(np.r_[False, fp].astype(int)).clip(0).sum()),
                ap=float(average_precision_score(y, p)) if event else None)


def compare(rgb, tok, base, archive):
    rows = []
    for i in np.flatnonzero(abs(START-S) < W):
        d = abs(rgb[i].astype(int)-base[0][i])
        row = dict(start=int(START[i]), sha=hashlib.sha256(rgb[i]).hexdigest(),
                   changed=int(d.max(-1).astype(bool).sum()), mae=float(d.mean()), layers={})
        for l, x, y in zip(LAYERS, tok[:, i], base[1][:, i]):
            def unit(z):
                return z/np.linalg.norm(z, axis=1, keepdims=True)
            g = np.linalg.norm(unit(x)-unit(y), axis=1).reshape(15, 15)
            archive[f'r{i}_{l}'] = g
            col = g.mean(0)
            peak = int(col.argmax())
            lo = hi = peak
            while lo and col[lo-1] >= col[peak]/2:
                lo -= 1
            while hi < 14 and col[hi+1] >= col[peak]/2:
                hi += 1
            if not row['changed']:
                assert not g.any()
            row['layers'][l] = dict(col=col.tolist(), peak=peak if g.any() else None,
                                   width=hi-lo+1 if g.any() else 0)
        rows.append(row)
    return rows


@torch.no_grad()
def main():
    torch.manual_seed(20261217)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    model, preprocess = load()
    OUT.mkdir(exist_ok=True)
    meta = dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(), weights=SHA,
                torch=torch.__version__, numpy=np.__version__, mpl=matplotlib.__version__,
                scipy=scipy.__version__, refs=REF.tolist(), starts=START.tolist(),
                files={str(p): sha(p) for p in [Path(__file__), Path('run.sh'), Path(b0.__file__),
                       Path(s4.__file__), *sorted((PER/'src').rglob('*.py'))]})
    manifest = OUT/'manifest.json'
    text = json.dumps(meta, sort_keys=True, indent=2)
    if manifest.exists():
        assert manifest.read_text() == text
    manifest.write_text(text)
    for seed in range(6):
        for mode in ('full', 'F1', 'prefix'):
            path = OUT/f'{seed}_{mode}.json'
            if path.exists():
                old = json.loads(path.read_text())
                assert old['manifest'] == sha(manifest)
                assert all(sha(OUT/r['file']) == r['sha'] for r in old['rows'])
                continue
            rows = []
            for name, x, a, b, event in cases(seed, mode):
                t = time.monotonic()
                rgb = draw(x, mode, name, preprocess)
                tokens = encode(model, rgb)
                if name == 'clean':
                    base = rgb, tokens
                data = {}
                pairs = compare(rgb, tokens, base, data)
                points = scores(tokens, mode == 'full', data)
                arms = {k: evaluate(p, a, b, event, False) for k, p in points.items()}
                if mode == 'full':
                    arms['max'] = evaluate(points['L12patch'], a, b, event, True)
                dest = OUT/f'{path.stem}_{name}.npz'
                np.savez_compressed(dest, **data)
                rows.append(dict(name=name, a=a, b=b, event=event, pairs=pairs, arms=arms,
                                 file=dest.name, sha=sha(dest), bytes=dest.stat().st_size,
                                 seconds=time.monotonic()-t, peak=torch.cuda.max_memory_allocated(),
                                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                print(seed, mode, name, rows[-1]['seconds'])
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(manifest=sha(manifest), rows=rows), allow_nan=False))
            tmp.replace(path)


if __name__ == '__main__':
    main()
