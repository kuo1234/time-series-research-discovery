"""Run inside the lab2 environment after review6.py."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from review6 import OUT, MODES, SL, digest, p


def audit():
    n = 0
    max_diff = 0
    for seed in range(6):
        for mode in MODES:
            path = OUT/f'{seed}_{mode}.json'
            obj = json.loads(path.read_text())
            assert obj['signature']['runner'] == p.sha(Path('review6.py'))
            for row in obj['rows']:
                f = OUT/row['file']
                assert p.sha(f) == row['sha'] and f.stat().st_size == row['bytes']
                y = np.zeros(p.T, bool)
                if row['event']:
                    y[row['a']:row['b']] = True
                with np.load(f) as archive:
                    for k, z in row['arms'].items():
                        arm = 'L12patch' if k == 'max' else k
                        pts = archive[arm+'_points'].astype(np.float64)
                        vals = np.array([(max if k == 'max' else np.mean)(pts[s:s+p.W])
                                         for s in p.TEST])
                        assert np.array_equal(vals, z['values']) and np.array_equal(np.isfinite(vals), z['valid'])
                        q = np.percentile(pts[:p.CUT], 99)
                        mask = (pts > q) & ~y
                        mask[:p.CUT] = False
                        assert mask.sum() == z['fp'] and (mask & ~np.roll(mask, 1)).sum() == z['runs']
                        if y.any():
                            assert average_precision_score(y[p.CUT:], pts[p.CUT:]) == z['ap']
                    for l, z in row['pair']['layers'].items():
                        g = archive[f'r{p.S//60}_{l}']
                        assert np.array_equal(g.mean(0), z['col'])
                    if mode == 'frozen' and row['name'] == 'clean':
                        with np.load(OUT/f'{seed}_full_clean.npz') as original:
                            for key in archive.files:
                                max_diff = max(max_diff, float(abs(archive[key]-original[key]).max()))
                n += 1
    print('archives', n, 'clean fixed vs full max_diff', max_diff)
    assert n == 372 and max_diff < 1e-6


if __name__ == '__main__':
    audit()
