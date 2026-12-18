"""Read only anonymous curves and published code. Zero denotes abstention."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
REVIEW = ROOT.parents[1] / 'reviews/review9'
SHA = 'fc286e32ee60a7b81d5bf88f7ee8037e3a3fc6cf7215f7edda1e0feab414d178'
assert hashlib.sha256((REVIEW/'harmonic.py').read_bytes()).hexdigest() == SHA
sys.path.insert(0, str(REVIEW))
import harmonic


def peak(c, first):
    if first and min(c[1:]) >= 0:
        return 0
    cutoff = .25 if first else max(c[1:])-.05
    for j in range(1, len(c)):
        if c[j] >= cutoff and c[j] >= c[j-1] and (j == len(c)-1 or c[j] >= c[j+1]):
            return 28+4*j if c[j] >= .25 else 0
    return 0


def control(x, first):
    p, l, r = (peak(c, first) for c in x)
    return p if p and l and r and max(abs(p-l), abs(p-r)) <= max(8, .1*p) else 0


def predict():
    raw = gzip.decompress((ROOT/'curves.csv.gz').read_bytes())
    index = json.loads((ROOT/'index.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == index['hashes']['curves.csv']
    reader = csv.DictReader(io.StringIO(raw.decode()))
    assert reader.fieldnames == ['key', 'lag', 'full', 'left', 'right']
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['key', 'harmonic', 'first.dip', 'left28'])
    keys = []
    for row in reader:
        assert row['lag'] == ' '.join(map(str, range(28, 601, 4)))
        x = np.array([list(map(float, row[k].split())) for k in ('full', 'left', 'right')])
        assert x.shape == (3, 144) and np.isfinite(x).all()
        keys.append(row['key'])
        writer.writerow([row['key'], harmonic.estimate(x) or 0, control(x, True), control(x, False)])
    assert keys == sorted(set(keys)) and len(keys) == 848
    return out.getvalue().encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    check = parser.parse_args().check
    result = predict()
    target = ROOT/'predictions.csv'
    if check:
        assert target.read_bytes() == result
    else:
        with target.open('xb') as f:
            f.write(result)
    print(hashlib.sha256(result).hexdigest(), target.name)
