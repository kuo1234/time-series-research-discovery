"""Private cache worker. Invoke via launch.sh with the original CPU budget.

plan REQUEST_SHA DATA_ROOT ENGINE_DIR WEIGHTS   -> prints PLAN_SHA
smoke PLAN_SHA   # fixed subset of missing files, reused by run
run PLAN_SHA     # same command on restart
verify PLAN_SHA [SEAL_SHA]
"""
import hashlib
import io
import json
import os
from pathlib import Path as P
import re
import sys
import tarfile
import time

if __name__ == '__main__':
    if not __debug__ or any(os.getenv(k) != '1' for k in
                            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')):
        raise RuntimeError('check execution budget')
    os.environ.update(NX_DEV='cuda', HF_HUB_OFFLINE='1', CUDA_CACHE_DISABLE='1',
                      TEMP=os.getcwd(), TMP=os.getcwd(), TORCH_HOME=os.getcwd(),
                      HF_HOME=os.getcwd(), MPLCONFIGDIR=os.getcwd())
import numpy as np

PINS = {
    'OLD': '1862b510b9689e32551ecf0d6dc9ac4638c1310aa8e5be6f61affb742473e8a9',
    'OVER': '889d1bfca2e4a82c1f4742dffeb701a13226c7dd46a664b91c563c66ab8ef3e3',
    'REST': 'ee9f853fe7e779a4fd39bbb69621daf9dce1c87c83e90e4a6148947afe1e1a5d',
}
TOTAL = {'w240': 284723, 'w480': 141461}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with P(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path, pin):
    data = P(path).read_bytes()
    require(digest(data) == pin, 'input digest')
    return json.loads(data)


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seal(path, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    if not path.exists():
        atomic(path, data)
    require(sha(path) == digest(data), 'conflicting seal')
    return digest(data)


def counts(n):
    return {'w' + str(w): 1 + (n - w + w // 4 - 1) // (w // 4)
            for w in (240, 480) if w == 240 or n >= 2640}


def totals(jobs):
    return {w: sum(counts(t['n']).get(w, 0) for t in jobs.values()) for w in TOTAL}


def verify_sources(cfg):
    code = P(cfg['engine'])
    require(sha(code / 'eng.py') == 'e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee'
            and sha(code / 'frame.npy') == '276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
            and sha(cfg['weights']) == 'f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840',
            'model or renderer digest')
    tasks = read('request.json', cfg['request'])
    require(len(tasks) == len(set(tasks.values())) == 320 and
            all(re.fullmatch('[0-9a-f]{32}', k) and v.isalnum() for k, v in tasks.items()),
            'request mismatch')
    lookup = {v: k for k, v in tasks.items()}
    jobs, seen = {}, set()
    for stage, pin in PINS.items():
        d = P(cfg['root']) / stage
        s = read(d / 'seal.json', pin)
        members = read(d / 'input.json', s['input'])
        require(s['normalized'] is True and sha(d / 'x.tar') == s['archive']
                and not seen.intersection(members), 'input archive')
        seen.update(members)
        with tarfile.open(d / 'x.tar') as tf:
            for key in lookup.keys() & members.keys():
                with tf.extractfile(key + '.npy') as f:
                    fmt = np.lib.format
                    require(fmt.read_magic(f) == (1, 0), 'npy version')
                    shape, _, dtype = fmt.read_array_header_1_0(f)
                    require(len(shape) == 1 and 1000 <= shape[0] <= 900000
                            and dtype == np.dtype('<f8'), 'npy header')
                jobs[lookup[key]] = dict(stage=stage, n=shape[0], hash=members[key])
    require(len(seen) == 350 and jobs.keys() == tasks.keys() and totals(jobs) == TOTAL,
            'coverage or window totals')
    return jobs, tasks


def plan(request, root, engine, weights):
    cfg = dict(request=request, root=root, engine=engine, weights=weights,
               code=sha(__file__), launcher=sha('launch.sh'))
    jobs, _ = verify_sources(cfg)
    # Exercise the short-only case, the threshold and several full batches.
    smoke = [min(jobs, key=lambda k: (abs(jobs[k]['n'] - n), k)) for n in (1000, 3000, 40000)]
    require(len(set(smoke)) == 3 and jobs[smoke[0]]['n'] < 2640 <= jobs[smoke[1]]['n'],
            'smoke selection')
    print('PLAN', seal(P('plan.json'), dict(cfg, jobs=jobs, smoke=smoke)), len(jobs),
          TOTAL, 'max', max(t['n'] for t in jobs.values()), 'smoke', [jobs[k]['n'] for k in smoke])


def setup(cfg):
    global torch, F, eng, net, hidden
    import torch
    import open_clip
    sys.path.append(str(P(cfg['engine']).resolve()))
    import eng
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.60)
    require(torch.cuda.mem_get_info()[0] > 5 * 1024**3, 'insufficient free VRAM')
    net = open_clip.create_model('ViT-B-16-plus-240', pretrained=cfg['weights'],
                                 device='cuda', precision='fp32').eval()
    net.visual.output_tokens = True
    blocks = net.visual.transformer.resblocks
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(len(blocks) == 12 and all(p.dtype == torch.float32 for p in net.parameters())
            and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
            'model precision')
    hidden = {}
    for layer in (4, 8, 12):
        blocks[layer-1].register_forward_hook(lambda m, x, y, i=layer: hidden.__setitem__(i, y.detach()))
    F = torch.nn.functional
    print('READY', os.getpid(), torch.cuda.get_device_name(), torch.__version__, 'FP32 TF32=off')


def encode(images):
    assert images.ndim == 3 and images.shape[1:] == (240, 240) and torch.isfinite(images).all()
    net.encode_image(images[:, None].expand(-1, 3, -1, -1))
    result = []
    for layer in (4, 8, 12):
        h = hidden.pop(layer)
        h = h.transpose(0, 1) if h.shape[0] == 226 else h
        assert h.shape == (len(images), 226, 896) and torch.isfinite(h).all()
        result.append(F.normalize(h[:, 1:], dim=-1).reshape(-1, 15, 15, 896))
    return result


def validate_block(raw, key, size):
    data = raw[:-32]
    require(len(data) == size * 15 * 1792 * 4 and
            hashlib.sha256(key + data).digest() == raw[-32:], 'checkpoint integrity')
    return np.frombuffer(data, dtype='f').reshape(size, 15, 1792)


def long_map(z, w, code, pin, bill):
    st = eng.starts_of(len(z), w, w // 4, tail=True)
    n = len(st)
    # Same contiguous layout as cat(parts), without the second full allocation.
    v = torch.empty((n, 15, 1792), dtype=torch.float32, device='cuda')
    kind = 'w' + str(w)
    for j in range(0, n, 48):
        q = st[j:j+48]
        path = P('parts') / f'{code}.{w}.{j}.bin'
        key = (pin + path.name).encode()
        if path.exists():
            block = validate_block(path.read_bytes(), key, len(q))
            v[j:j+48].copy_(torch.as_tensor(block.copy(), device='cuda'))
            bill['restored'] += len(q)
            continue
        im = eng.raster(torch.as_tensor(z[q[:, None] + np.arange(w)].astype('f'), device='cuda'))
        h = encode(im)
        bill[kind] += len(q)
        v[j:j+48] = torch.cat([F.normalize(t.mean(1), dim=-1) for t in h[1:]], -1)
        data = v[j:j+48].cpu().numpy().tobytes()
        atomic(path, data + hashlib.sha256(key + data).digest())
        del h, im
    ix = np.linspace(0, n-1, min(48, n), dtype=int)
    bank = v[ix].permute(1, 2, 0)
    res = []
    for j in range(0, n, 128):
        q = st[j:j+128]
        valid = abs(q[:, None] - st[ix][None, :]) >= w
        assert valid.sum(1).min() >= 3
        sim = (v[j:j+128].transpose(0, 1) @ bank).transpose(0, 1) * .5
        near = sim.masked_fill(~torch.as_tensor(valid, device='cuda')[:, None], -torch.inf).topk(3, dim=2).values
        res.append((1 - near.mean(2)).clamp(0, 2).cpu().numpy())
    return np.concatenate(res)


def check_npz(raw, pin, n):
    require(digest(raw) == pin, 'output digest')
    expected = counts(n)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        require(sorted(data.files) == sorted(expected), 'map fields')
        for field, size in expected.items():
            a = data[field]
            require(a.dtype == np.float32 and a.shape == (size, 15)
                    and np.all((a >= 0) & (a <= 2)), 'map values')


def completed(code, n, pin, arrays=None):
    path = P('maps') / (code + '.npz')
    staged = path.with_suffix('.pending')
    receipt = P('receipts') / (code + '.json')
    if arrays is not None:
        require(not receipt.exists() and not path.exists(), 'already sealed')
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        raw = buf.getvalue()
        check_npz(raw, digest(raw), n)
        atomic(staged, raw)
        seal(receipt, dict(plan=pin, code=code, sha256=digest(raw)))
    if not receipt.exists():
        require(not path.exists(), 'unsealed output')
        return None
    r = json.loads(receipt.read_bytes())
    require(r['plan'] == pin and r['code'] == code, 'wrong receipt')
    if not path.exists():
        check_npz(staged.read_bytes(), r['sha256'], n)
        os.link(staged, path)
    check_npz(path.read_bytes(), r['sha256'], n)
    staged.unlink(missing_ok=True)
    for part in P('parts').glob(code + '.*'):
        part.unlink()
    return r['sha256']


def work(mode, pin, expected=None):
    cfg = read('plan.json', pin)
    require(sha(__file__) == cfg['code'] and sha('launch.sh') == cfg['launcher'], 'worker digest')
    jobs = cfg['jobs']
    for name in ('maps', 'receipts', 'parts'):
        P(name).mkdir(exist_ok=True)
    done = {}
    for k, t in jobs.items():
        h = completed(k, t['n'], pin)
        if h:
            done[k] = h
    require({p.stem for p in P('maps').glob('*.npz')} == done.keys(), 'extra output')
    pending = (cfg['smoke'] if mode == 'smoke' else jobs)
    todo = sorted((k for k in pending if k not in done), key=lambda k: jobs[k]['n'])
    print('CHECKED', len(done), 'pending', len(todo))
    if mode == 'verify':
        require(not todo and P('seal.json').exists(), 'incomplete')
    if todo:
        current, tasks = verify_sources(cfg)
        require(current == jobs and not P('seal.json').exists(), 'plan mismatch')
        setup(cfg)
        bill = dict(w240=0, w480=0, restored=0)
        start = time.monotonic()
        with torch.inference_mode():
            for k in todo:
                t = jobs[k]
                with tarfile.open(P(cfg['root']) / t['stage'] / 'x.tar') as tf:
                    raw = tf.extractfile(tasks[k] + '.npy').read()
                require(digest(raw) == t['hash'], 'member digest')
                z = np.load(io.BytesIO(raw), allow_pickle=False)
                require(z.shape == (t['n'],), 'input shape')
                arrays = {w: long_map(z, int(w[1:]), k, pin, bill) for w in counts(len(z))}
                done[k] = completed(k, len(z), pin, arrays)
                print('DONE', len(done), bill, 'seconds', round(time.monotonic() - start, 2),
                      'peak', torch.cuda.max_memory_allocated())
    if mode == 'smoke':
        print('SMOKE OK', len(cfg['smoke']))
        return
    require(len(done) == 320 and totals(jobs) == TOTAL and not any(P('parts').iterdir()),
            'incomplete cache')
    require(sha(__file__) == cfg['code'] and sha('launch.sh') == cfg['launcher'], 'worker changed')
    manifest = dict(plan=pin, files=done, counts=TOTAL)
    result = seal(P('seal.json'), manifest)
    require(expected is None or result == expected, 'seal digest')
    print('SEALED', result, len(done), TOTAL)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'plan':
        plan(*sys.argv[2:])
    else:
        require(mode in ('smoke', 'run', 'verify'), 'mode')
        work(*sys.argv[1:])
