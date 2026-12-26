"""INK01: label-free renderer. Never opens a label, event or prediction."""
from pathlib import Path as P
import hashlib, os, sys, io, json, tarfile, time
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NX_DEV='cuda')
import numpy as np, torch
sha = lambda p: hashlib.sha256(P(p).read_bytes()).hexdigest()
code = P('../vec870/code')
assert sha(code / 'eng.py') == 'e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee' and sha(code / 'frame.npy') == '276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
sys.path.append(str(code.resolve()))
import eng
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(0.12)
torch.backends.cuda.matmul.allow_tf32 = False
pins = {'OLD': '1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9', 'OVER': '889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3', 'REST': 'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d', 'CHECK2': 'ed0152519f9006a70270226c97784e3355d8bf4d05b3667787195d5be65ce305', 'SHIFT2': '37470d6a9b361f9053e564cd4fe431ffc4634b6adc2120495c2258c0e07cf978'}
seed = 4218402
weights = (np.random.default_rng(seed).normal(size=(896, 3, 16, 16)) / np.sqrt(768)).astype('f')
G = weights.astype(float).sum(1).reshape(896, 256)
H = np.tile(np.eye(16), (16, 1))
D, _, rank, _ = np.linalg.lstsq(G.T, H, rcond=1e-09)
res = abs(G.T @ D - H).max()
assert rank == 256 and res < 1e-10
W = torch.tensor(weights, device='cuda').half()
blank = torch.tensor(15 * G.sum(1), device='cuda')
D = torch.tensor(D, device='cuda')
pitch = 240 / 59
centers = np.arange(60) * pitch
box = np.maximum(0, np.minimum(np.arange(240) + 1, centers[:, None] + pitch) - np.maximum(np.arange(240), centers[:, None] - pitch))
box /= box.sum(1, keepdims=True)

@torch.inference_mode()
def go(x, real):
    z = x if real else eng.own(x)
    st = eng.starts_of(len(z), 60, 60, tail=True)
    rh = hashlib.sha256()
    rows = []
    for j in range(0, len(st), 64):
        t = st[j:j + 64]
        im = eng.raster(torch.as_tensor(z[t[:, None] + np.arange(60)].astype('f'), device='cuda'))
        a = im.cpu().numpy()
        rh.update(a.tobytes())
        ink = 240 - a.sum(1, dtype=np.float64)
        conv = torch.nn.functional.conv2d(im[:, None].expand(-1, 3, -1, -1).half(), W, stride=16)
        u = conv.permute(0, 2, 3, 1).double().sum(1)
        ctrl = ((blank - u) @ D).cpu().numpy().reshape(-1, 240)
        rows.append(np.stack([ink @ box.T, ctrl @ box.T], axis=1))
    out = np.concatenate(rows)
    assert np.isfinite(out).all()
    return (out, rh.hexdigest())
print('READY', rank, res, sha(__file__))
for name, pin in pins.items():
    src = P('../vit_parallel2/data') / name
    assert sha(src / 'seal.json') == pin
    seal = json.loads((src / 'seal.json').read_bytes())
    assert sha(src / 'input.json') == seal['input'] and sha(src / 'x.tar') == seal['archive']
    jobs = json.loads((src / 'input.json').read_bytes())
    out = {}
    recs = {}
    start = time.monotonic()
    with tarfile.open(src / 'x.tar') as tar:
        for k, h in sorted(jobs.items()):
            b = tar.extractfile(k + '.npy').read()
            assert hashlib.sha256(b).hexdigest() == h
            out[k], digest = go(np.load(io.BytesIO(b), allow_pickle=False), seal['normalized'])
            recs[k] = dict(image=digest, views=len(out[k]), input=h)
            if len(out) % 50 == 0:
                print(name, len(out), time.monotonic() - start)
    p = P(name + '.npz')
    q = p.with_suffix('.json')
    assert not p.exists() and (not q.exists())
    np.savez(p, **out)
    q.write_text(json.dumps(dict(sha=sha(p), seed=seed, residual=res, code=sha(__file__), records=recs, seconds=time.monotonic() - start, peak=torch.cuda.max_memory_allocated()), sort_keys=True))
    print('SAVED', name, len(out), time.monotonic() - start)
print('END')
