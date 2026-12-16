"""CPU replay of S12-FUSE L. See REPORT.md for inputs."""
import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT.parent/'stage4/harness'))
import s4_metrics

# Review script reads its stage directory at import time.
argv = sys.argv
sys.argv = ['', str(ROOT)]
review = runpy.run_path(str(ROOT/'reviews/pr123_rereview.py'))
sys.argv = argv
select, overlap, bs = (review[k] for k in ('select', 'overlap', 'bs'))
series = review['series']
pilot = review['pilot'].query("num != '134'")
excluded = set(pilot.group)
assert len(pilot) == 11 and len(excluded) == 9
alerts = {sid: (ev, al['mean']) for sid, ev, al in map(
    json.loads, (ROOT/'S12_X/pooling/alerts.jsonl').read_text().splitlines())}
keys = {hashlib.sha256(s.encode()).hexdigest()[:24]: s for s in series.index}
assert len(keys) == len(alerts) == 559
B, P = 'FIX240', 'FIX240-PREF'
pairs = [('PER1', B), ('PERk', B), ('PERk-PREF', P)]


def load(path):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == (
            '497a577105b91cb3eaceb43eba05e2f354629e118b930553fac8cdb07af7cca8')
    scores = {sid: {} for sid in series.index}
    with subprocess.Popen(['zstd', '-dc', str(path)], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode='r|') as tf:
            for item in tf:
                name = Path(item.name)
                if name.suffix != '.npy':
                    continue
                sid, arm = keys[name.parent.name], name.stem
                a = np.load(io.BytesIO(tf.extractfile(item).read()), allow_pickle=False).astype(float)
                r = series.loc[sid]
                if arm == B:
                    a = a[r.train_end:]
                assert len(a) == (0 if r[arm+'_status'] == 'insufficient' else r.test_points)
                scores[sid][arm] = a
        proc.stdout.read()
    assert proc.returncode == 0 and sum(map(len, scores.values())) == 2322
    return scores


def verify(scores):
    """Reproduce the full-T review before switching to the preregistered end."""
    expected = [(-.745, -4.684, 3.490, 108, 102, 3013),
                (.036, -2.045, 2.278, 78, 75, 3834),
                (.439, -.424, 1.270, 44, 36, 3782)]
    for (arm, base), target in zip(pairs, expected):
        groups = {}
        gain = loss = k = 0
        for sid, signals in scores.items():
            ev, old = alerts[sid]
            if arm == 'PER1':
                assert select(signals[B], 240) == old
            if not ev or not all(len(signals.get(a, [])) for a in (arm, base)):
                continue
            picks = [select(signals[a], 240) for a in (arm, base)]
            k += len(picks[0])
            a, b = [overlap(p, 240, ev).any(axis=0) for p in picks]
            groups.setdefault(series.at[sid, 'group_id'], []).append(a.mean()-b.mean())
            gain += int((a & ~b).sum())
            loss += int((b & ~a).sum())
        vals = bs(np.array([np.mean(groups[g]) for g in sorted(groups)]))
        print(arm, vals*100, gain, loss, k, flush=True)
        assert (*np.round(vals*100, 3), gain, loss, k) == target


def robust(x):
    x = np.where(np.isfinite(x), x, np.nan)
    q1, med, q3 = np.nanpercentile(x, [25, 50, 75])
    assert q3 > q1
    return (x-med)/(q3-q1)


def official(job):
    sid, raw, signals = job
    r = series.loc[sid]
    with np.load(raw) as z:
        assert str(z['id'].item()) == sid
        x, y = [z[k].reshape(-1)[r.train_end:] for k in ('x', 'label')]
    assert s4_metrics.events_from_label(y) == list(map(tuple, alerts[sid][0]))
    row = SimpleNamespace(id=sid, dataset=sid.split('::')[0], family=r.stratum, train_end=0)
    metrics = {}
    for m in s4_metrics.evaluate_one(row, y, x, signals):
        if m['scope'] == 'whole_series' and m['metric'] in ('AUC-PR', 'VUS-PR'):
            assert np.isfinite(m['value']), (sid, m)
            metrics.setdefault(m['method'], {})[m['metric']] = m['value']
    return sid, metrics


def evaluate(sid, signals):
    r = series.loc[sid]
    ev = alerts[sid][0]
    normal = np.ones(r.test_points, bool)
    for a, b in ev:
        normal[a:b] = False
    stop = r.test_points - r['T'] % 60
    z = {a: robust(x) for a, x in signals.items() if len(x)}
    assert np.isfinite(z[B]).all()
    rows, jobs = [], {}

    def record(name, x, cost, source=None):
        starts = select(x[:stop], 240)
        m = overlap(starts, 240, ev)
        fp = normal & (x > np.quantile(x, .99))
        row = dict(id=sid, group=r.group_id, E=int(r.group_id in excluded), system=name,
                   T=int(r['T']), normal=int(normal.sum()), k=len(starts), enc=cost,
                   false_windows=int((~m.any(axis=1)).sum()), fp=int(fp.sum()),
                   runs=int(fp[0])+int((fp[1:] & ~fp[:-1]).sum()),
                   hits=''.join(map(str, m.any(axis=0).astype(int))), source=source or name)
        if ev:
            if source:
                for metric in ('AUC-PR', 'VUS-PR'):
                    row[metric] = r[source+'_'+metric]
            else:
                jobs[name] = x
        rows.append(row)
        return m.any(axis=0)

    def views(w):
        return (int(r['T'])-int(w))//60+1

    for base in (B, P):
        record(base, z.get(base, z[B]), views(240), base if base in z else B)
    for arm, base in pairs:
        x = z.get(base, z[B])
        enabled = arm in z and base in z
        other = z[arm] if enabled else x
        if enabled:
            other = np.where(np.isfinite(other), other, x)
        secondary = overlap(select(other[:stop], 240), 240, ev).any(axis=0)
        cost = views(240) + (views(r[arm.split('-')[0]]) if enabled else 0)
        for mode, fused in [('mean', (x+other)/2), ('max', np.maximum(x, other))]:
            source = next((a for a in (base, B, arm)
                           if a in z and np.array_equal(fused, z[a])), None)
            record(arm+'/'+mode, fused, cost, source)
            rows[-1].update(second=''.join(map(str, secondary.astype(int))),
                            missing='absent' if arm not in signals else 'empty' if arm not in z
                            else 'base_empty' if base not in z else 'ok')
    return rows, jobs


def save(rows):
    with (OUT/'series.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    ci = {}
    for scope in ('main', 'all'):
        for arm, base in pairs:
            for mode in ('mean', 'max'):
                name = arm+'/'+mode
                ref = {r['id']: r['hits'] for r in rows if r['system'] == base}
                groups = {}
                for r in rows:
                    if r['system'] != name or not r['hits'] or (scope == 'main' and r['E']):
                        continue
                    d = (r['hits'].count('1')-ref[r['id']].count('1'))/len(r['hits'])
                    groups.setdefault(r['group'], []).append(d)
                ci[scope+'/'+name] = bs(np.array([np.mean(groups[g]) for g in sorted(groups)])).tolist()
    (OUT/'bootstrap.json').write_text(json.dumps(ci, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    scores = load(args.archive)
    verify(scores)
    rows, jobs = [], []
    for key, sid in keys.items():
        results, signals = evaluate(sid, scores.pop(sid))
        rows.extend(results)
        if signals:
            jobs.append((sid, args.raw/(key+'.npz'), signals))
    jobs.sort(key=lambda j: series.at[j[0], 'test_points'], reverse=True)
    print('Official metrics:', len(jobs), sum(len(j[2]) for j in jobs), flush=True)
    with mp.Pool(args.workers) as pool:
        metrics = dict(pool.imap_unordered(official, jobs))
    for row in rows:
        if row['hits'] and 'AUC-PR' not in row:
            row.update(metrics[row['id']][row['system']])
    save(rows)
