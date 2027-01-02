"""Assemble an immutable Owner v2 directory on lab, after tables.py --check."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


out = Path('owner_v2')
out.mkdir(exist_ok=False)
(out/'e1').mkdir()
(out/'code').mkdir()
for f in ['index.csv', 'series.csv', 'l2.csv', 'arms.csv', 'folds.csv', 'tables.md', 'parity.csv']:
    shutil.copyfile(f, out/f)
for f in ['score.py', 'base.py', 'parity.py', 'repair.py', 'repair.sh', 'job.sh',
          'allocate.py', 'tables.py', 'pack.py', 'PLAN.md', 'REPLAY.md']:
    shutil.copyfile(f, out/'code'/f)
shutil.copytree('src', out/'code/src')
shutil.copyfile('pool.csv', out/'code/pool.csv')
items = list(csv.DictReader(open('index.csv')))
assert len(items) == 559
for a in items:
    assert digest(Path(a['path'])) == a['windows_sha']
    if a['E'] == '0':
        continue
    path = Path(a['point_dir'])/Path(a['path']).name
    meta = path.with_suffix('.json')
    m = json.loads(meta.read_text())
    assert m['id'] == a['id'] and m['x_sha256'] == a['input_sha']
    assert m['scores_npz_sha256'] == a['point_sha'] == digest(path)
    with np.load(path) as data:
        assert set(data.files) == {'id','L12_B0','L6_B0','L12_OM-PERM','L6_OM-PERM'}
        assert str(data['id'].item()) == a['id']
        for arm in set(data.files)-{'id'}:
            x = data[arm]
            assert x.dtype == '<f4' and x.shape == (int(a['T']),)
            assert hashlib.sha256(x.tobytes()).hexdigest() == m['score_sha256'][arm]
    for f in [path, meta]:
        shutil.copyfile(f, out/'e1'/f.name)
assert len(list((out/'e1').glob('*.npz'))) == 109
files = sorted(p for p in out.rglob('*') if p.is_file())
manifest = out/'SHA256SUMS'
manifest.write_text(''.join(f'{digest(p)}  {p.relative_to(out)}\n' for p in files))
print(len(files)+1, sum(p.stat().st_size for p in files+[manifest]), digest(manifest))
