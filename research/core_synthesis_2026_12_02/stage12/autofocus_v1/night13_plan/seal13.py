"""Seal predictions only, from NIGHT11/manifest.json and blind/*.npz."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import time
import numpy as np
from scipy.special import ndtri
from rank13 import bi, runs
from branches13 import INPUTS, predict

PIN = '7c6400768f33ebe15a8c9c1abfb0ecdea1315bd2f0607657f55749bf98003ef5'
HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f'digest mismatch {path.name}')
    return path


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False, separators=(',',':'))
    path.chmod(0o400)
    return sha(path)


def code():
    return {p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')}


def load(path, digest):
    with np.load(check(path,digest),allow_pickle=False) as z:
        if set(z.files) != INPUTS:
            raise ValueError('unexpected blind cache schema')
        x = {k:z[k] for k in sorted(INPUTS)}
    for v in x.values():
        v.setflags(write=False)
    d = bi(x['d'], max(1,len(x['d'])//100))
    if not np.array_equal(x['boxes'],runs(d > d.mean()+ndtri(.9)*d.std())):
        raise ValueError('M2 boxes differ')
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--smoke',action='store_true')
    a = ap.parse_args()
    if not __debug__:
        raise ValueError('run without -O')
    m = json.loads(check(a.cache/'manifest.json',PIN).read_bytes())['files']
    if len(m)!=396 or not all(re.fullmatch('[a-f0-9]{32}',k) for k in m):
        raise ValueError('expected 396 opaque keys')
    order = sorted(m)[:4 if a.smoke else None]
    a.dest.mkdir(mode=0o700,parents=True)
    pred = a.dest/'pred'
    pred.mkdir()
    cfg = code()
    freeze = write(a.dest/'freeze.json', dict(code=cfg, manifest=PIN,
                   smoke=a.smoke, count=len(order), at=time.time()))
    print('FREEZE',freeze,flush=True)
    files = {}
    for replay in (False,True):
        for i,k in enumerate(reversed(order) if replay else order,1):
            path = pred/f'{k}.npz'
            x = load(a.cache/'blind'/path.name,m[k])
            out, meta = predict(x)
            if not replay:
                with path.open('xb') as f:
                    np.savez(f,**out)
                path.chmod(0o400)
                files[k] = dict(sha=sha(path), meta=meta)
            else:
                with np.load(check(path,files[k]['sha']),allow_pickle=False) as z:
                    if set(z.files)!=set(out) or files[k]['meta']!=meta:
                        raise ValueError('replay decision changed')
                    for arm,v in out.items():
                        old = z[arm]
                        if old.dtype!=v.dtype or old.shape!=v.shape or old.tobytes()!=v.tobytes():
                            raise ValueError('replay bytes changed')
            if i%25==0:
                print('REPLAY' if replay else 'PRED',i,flush=True)
    if cfg!=code():
        raise ValueError('code drift')
    check(a.dest/'freeze.json',freeze)
    pred.chmod(0o500)
    print('SMOKE' if a.smoke else 'SEALED',write(a.dest/'sealed.json',
          dict(freeze=freeze, files=files, replay=len(order), at=time.time())))


if __name__ == '__main__':
    main()
