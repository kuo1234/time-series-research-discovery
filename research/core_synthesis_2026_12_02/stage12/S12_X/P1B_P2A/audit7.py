"""Check the schedule and readout contracts; optionally replay all lab caches."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from review6 import probe
from validate7 import SEEDS, e, measure, starts


def check():
    old = starts(61217)
    c = np.random.default_rng(47).normal(size=(77,15,896)).astype('f')
    for seed in SEEDS:
        s = starts(seed)
        assert not np.array_equal(old,s)
        result,count = measure(c,s)
        assert count.sum()==77*60 and count.min()>=1
        lag,active,_,_ = probe(c,s,True)
        assert (lag,active)==(result['full'],result['active'])
    print('schedule, coverage and previous readout: PASS')


def replay():
    meta = json.loads(Path('index7.json').read_text())
    assert e.sha('validation7.csv')==meta['csv']
    for f in ('validate7.py','encode.py','run.sh','score.py'):
        assert e.sha(f)==meta['code'][f]
    with open('validation7.csv') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==264
    for r in rows:
        path = Path(r['key']+'.npz')
        assert e.sha(path)==r['sha'] and path.stat().st_size==int(r['bytes'])
        seed = int(r['seed'])
        s = starts(seed)
        assert s.tolist()==meta['starts'][str(seed)]
        with np.load(path) as f:
            assert np.array_equal(f['start'],s) and np.array_equal(f['ready'],s+239)
            result,count = measure(f['col'],s)
            assert np.array_equal(f['count'],count)
        assert all(r[key]==str(value) for key,value in result.items())
    print('cache, release times, counts and replay: PASS')


if __name__=='__main__':
    check()
    if '--quick' not in sys.argv:
        replay()
