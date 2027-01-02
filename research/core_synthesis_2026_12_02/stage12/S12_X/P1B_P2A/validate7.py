"""Synthetic-only validation. The scorer sees columns and starts, no truth."""
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

import encode as e
from score import peak, unit, write

SEEDS = (70131, 70247, 70369)
PERIODS = (16, 55, 83, 97, 130, 191, 253, 317, 401, 480)


def cases():
    t = np.arange(4800)
    i = 0
    for kind, periods in [('stable', PERIODS), ('speed', (97, 191))]:
        for p in periods:
            cycles = t/p if kind == 'stable' else (
                np.minimum(t, 2400)/p + np.maximum(t-2400, 0)/(1.3*p))
            for phase in (.13, .61):
                u = 2*np.pi*(cycles+phase)
                for a in (.25, 2.):
                    noise = np.random.default_rng(71000+i).standard_normal(len(t))
                    yield i, kind, p, phase, a, np.sin(u)+a*np.sin(2*u+.4)+.03*noise
                    i += 1
    for kind in ('white', 'walk'):
        for _ in range(20):
            noise = np.random.default_rng(71000+i).standard_normal(len(t))
            yield i, kind, '', '', '', noise if kind == 'white' else noise.cumsum()
            i += 1


def starts(seed):
    s = np.arange(77)*60
    s[1:-1] += 4*np.random.default_rng(seed).integers(-6, 7, size=75)
    assert s[0] == 0 and s[-1] == 4560 and np.all(np.diff(s)>0)
    return s


@torch.no_grad()
def columns(model, z, s):
    blocks = []
    for _, images in e.v.render(z, 240, s):
        patch = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2]
        assert patch.dtype == torch.float32
        blocks.append(patch.reshape(len(images), 15, 15, 896).mean(1).cpu().numpy())
    return np.concatenate(blocks)


def measure(c, s):
    assert c.shape == (77, 15, 896) and np.isfinite(c).all()
    z = np.zeros((1200, 896), np.float32)
    count = np.zeros(len(z), int)
    for start, block in zip(s//4, c-c.mean(0)):
        z[start:start+60] += block.repeat(4, axis=0)
        count[start:start+60] += 1
    assert count.min()>0
    z = unit(z/count[:, None].astype('f'))
    assert np.all(np.linalg.norm(z, axis=1)>.5)
    results = {}
    for label, block in [('full', z), ('left', z[:600]), ('right', z[600:])]:
        lag, value = peak(block)
        # Record exact ties separately from the frozen .05 near-maximum rule.
        g = block@block.T
        curve = np.array([g.diagonal(h).mean() for h in range(8, 151)])
        assert float(curve[lag//4-8]) == value
        maxima = 32+4*np.flatnonzero(curve==curve.max())
        results.update({label:int(lag), label+'_sim':value,
                        label+'_maxima':' '.join(map(str, maxima))})
    h = results['full']
    results['active'] = int(all(results[k+'_sim']>=.25 and
        abs(results[k]-h)<=max(8, .1*h) for k in ('full', 'left', 'right')))
    return results, count


def main():
    model = e.load()
    files = [__file__, 'run.sh', 'encode.py', 'score.py', e.v.__file__, e.v.s4.__file__]
    code = {Path(f).name:e.sha(f) for f in files}
    schedules = {seed:starts(seed) for seed in SEEDS}
    rows = []
    for i, kind, p, phase, a, x in cases():
        sha = hashlib.sha256(x.tobytes()).hexdigest()
        z = e.v.prefix_normalize(x, len(x))
        for seed, s in schedules.items():
            key = f'v7_{i:02}_{seed}'
            path, meta = Path(key+'.npz'), Path(key+'.json')
            fingerprint = hashlib.sha256(json.dumps(code, sort_keys=True).encode()+
                z.tobytes()+s.tobytes()).hexdigest()
            if meta.exists():
                record = json.loads(meta.read_text())
                assert record['fingerprint']==fingerprint and record['sha']==e.sha(path)
                with np.load(path) as f:
                    result, count = measure(f['col'], s)
                    assert np.array_equal(f['count'], count) and np.array_equal(f['start'], s)
            else:
                begin = time.monotonic()
                c = columns(model, z, s)
                result, count = measure(c, s)
                np.savez(path, col=c, start=s, ready=s+239, count=count)
                record = dict(fingerprint=fingerprint, sha=e.sha(path), bytes=path.stat().st_size,
                              seconds=time.monotonic()-begin)
                tmp = meta.with_suffix('.tmp')
                tmp.write_text(json.dumps(record))
                tmp.replace(meta)
            rows.append(dict(i=i, kind=kind, p=p, phase=phase, harmonic=a, seed=seed,
                             input_sha=sha, key=key, **result, **record))
        print(i, kind)
    assert len(rows)==264
    write('validation7.csv', rows)
    Path('index7.json').write_text(json.dumps(dict(code=code, torch=torch.__version__,
        starts={k:s.tolist() for k,s in schedules.items()}, gpu=torch.cuda.max_memory_allocated(),
        rss=resource.getrusage(0).ru_maxrss, device=torch.cuda.get_device_name(),
        csv=e.sha('validation7.csv')), indent=1))


if __name__ == '__main__':
    main()
