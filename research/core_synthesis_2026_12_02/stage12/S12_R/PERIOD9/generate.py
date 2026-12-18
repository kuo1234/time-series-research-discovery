"""lab only. No reader imports this module."""
import csv
import hashlib
import hmac
import itertools
import json
import os
from pathlib import Path

import numpy as np
import run8
from run8 import old, e


def signals():
    t = np.arange(4800)
    r = t / 4799
    periods = (33.5, 36, 38.75, 42, 45.5, 47, 63.25, 92, 147.5, 214, 289.75, 362, 429.5, 514, 578.25)
    for ps, waves in [(periods, ('base', 'saw', 'pulse', 'weak', 'low')),
                      ((38.75, 147.5, 362), ('step', 'gradual', 'multi'))]:
        for p, wave, phase, sigma in itertools.product(ps, waves, (.07, .56), (.06, .24)):
            q = t / p + phase
            if wave == 'step':
                q = np.minimum(t, 2400)/p + np.maximum(t-2400, 0)/(1.3*p) + phase
            if wave == 'gradual':
                q = t*(1-.15*r)/p + phase
            u = 2*np.pi*q
            x = np.sin(u) + .35*np.sin(2*u+.7)
            if wave == 'saw':
                x = 2*(q % 1)-1
            elif wave == 'pulse':
                x = 2*(q % 1 < .15)-1
            elif wave == 'weak':
                x = .15*np.sin(u)+np.sin(2*u+.7)
            elif wave == 'low':
                x = .08*np.sin(u)+r*r
            elif wave == 'multi':
                x = np.sin(u)+np.sin(2*np.pi*t/(np.sqrt(2)*p)+.31)
            yield wave, p, phase, sigma, x
    for wave in ('walk', 'AR0.5', 'AR0.9', 'AR0.99', 'slow', 'drift', 'pink', 'white'):
        for _ in range(64):
            yield wave, '', '', '', None


def cases():
    r = np.arange(4800)/4799
    secret = Path('private/key').read_bytes()
    for i, (wave, p, phase, sigma, x) in enumerate(signals()):
        noise = np.random.default_rng(9513000+i).standard_normal(4800)
        if p:
            x = x + sigma*noise
        elif wave == 'walk':
            x = noise.cumsum()
        elif wave.startswith('AR') or wave == 'drift':
            rho = .8 if wave == 'drift' else float(wave[2:])
            x = noise
            scale = np.sqrt(1-rho*rho)
            for j in range(1, len(x)):
                x[j] = rho*x[j-1] + scale*x[j]
            if wave == 'drift':
                x += 3*r
        elif wave == 'slow':
            x = r*r + .02*noise
        elif wave == 'pink':
            f = np.fft.rfft(noise)
            f[0] = 0
            f[1:] /= np.sqrt(np.arange(1, len(f)))
            x = np.fft.irfft(f)
        else:
            assert wave == 'white'
            x = noise
        key = hmac.digest(secret, str(i).encode(), 'sha256').hex()
        yield dict(key=key, i=i, wave=wave, p=p, phase=phase, sigma=sigma,
                   input_sha=hashlib.sha256(x.tobytes()).hexdigest()), x


def write(name, rows):
    with open(name, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    files = [__file__, run8.__file__, 'run.sh', 'score.py', old.__file__, e.__file__,
             e.v.__file__, e.v.s4.__file__]
    code = {Path(f).name: e.sha(f) for f in files}
    s = old.starts(942017)
    rank = int(os.environ['RANK'])
    model = e.load() if rank >= 0 else None
    rows, truth = [], []
    for row, x in cases():
        if rank >= 0 and row['i'] % 5 != rank:
            continue
        key = row['key']
        path = Path('private', key+'.json')
        fp = hashlib.sha256(json.dumps(code, sort_keys=True).encode()+x.tobytes()+s.tobytes()).hexdigest()
        if not path.exists():
            assert model is not None
            c = old.columns(model, e.v.prefix_normalize(x, len(x)), s)
            data = run8.curves(c, s)
            del data['original']
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(fp=fp, curves=data)))
            tmp.replace(path)
        record = json.loads(path.read_text())
        assert fp == record['fp']
        rows.append(dict(key=key, lag=' '.join(map(str, range(28, 601, 4))), **record['curves']))
        truth.append(row)
        print(len(rows))
    if rank < 0:
        assert len(rows) == len({r['input_sha'] for r in truth}) == 848
        write('private/truth.csv', truth)
        write('curves.csv', sorted(rows, key=lambda r: r['key']))
        Path('starts.json').write_text(json.dumps(s.tolist())+'\n')
        hashes = {p: e.sha(p) for p in ['private/truth.csv', 'starts.json', 'curves.csv']}
        Path('index.json').write_text(json.dumps(dict(code=code, hashes=hashes,
            numpy=np.__version__, torch=run8.torch.__version__,
            device=run8.torch.cuda.get_device_name()), indent=2)+'\n')


if __name__ == '__main__':
    main()
