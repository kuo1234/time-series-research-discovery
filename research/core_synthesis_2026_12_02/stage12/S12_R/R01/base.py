"""Lab CPU replay. Run after score.py, or concurrently as its sidecars appear."""
import csv
import json
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import s4_metrics as official
import run_part_v as r
import eval_part_v as v

ROOT = Path.home()/'explore_2612'
OUT = Path('work')


def read(file):
    with open(file, newline='') as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with open(file, 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def index(file):
    return {a['id']: a for a in read(file)}


def xkey(sid):
    return v.digest(sid.encode())[:24]


def load(sid, e):
    path = Path('e1' if e else 'scores')/(xkey(sid)+'.npz')
    repair = Path('repair')/path.name
    if e and repair.with_suffix('.json').exists():
        path = repair
    meta = json.loads(path.with_suffix('.json').read_text())
    raw = ROOT/'S7_SRC_RERUN/core/S4_BENCH/data/series'/path.name
    with np.load(raw) as f:
        assert str(f['id'].item()) == sid
        x = f['x'].ravel().astype(float)
        y = f['label'].ravel()
    sha = v.digest(x.tobytes())
    assert sha == meta['x_sha256'] and np.isin(y, [0, 1]).all()
    assert r.sha256(path) == meta['scores_npz_sha256']
    return x, y, sha, meta, r.load_score_file(path, sid)


def signals(scores, cut):
    z, _ = v.systems(scores, cut)
    for name, arm in [('L6B0', 'L6_B0'), ('L12OM', 'L12_OM-PERM')]:
        a = r.robust_prefix(scores[arm], cut)
        z[name] = scores[arm] if a is None else a
    return z


def one(sid):
    a = cohort[sid]
    e, T, c = map(int, (a['E'], a['T'], a['train_end']))
    g = a['group']
    info = metadata[sid]
    assert (g, T, c) == (info['group_id'], int(info['T']), int(info['train_end']))
    x, y, sha, meta, scores = load(sid, e)
    assert len(x) == len(y) == T == meta['T'] and c == meta['train_end']
    y = y[c:].astype(np.uint8)
    events = official.events_from_label(y)
    grid = v.grid(T, c)
    state = dict(id=sid, group=g, T=T, train_end=c, stratum=info['stratum'])
    if e:
        assert sha == aliases[sid]['input_sha256']
        assert meta['timing']['l12_b0_max_abs_diff_vs_s7'] == 0
        driver = 'repair.py' if Path('repair', xkey(sid)+'.json').exists() else 'score.py'
        assert meta['run_identity']['driver'] == r.sha256(driver)
        if driver == 'repair.py':
            prior = ROOT/'S12_P0/in/layer_cache'/(xkey(sid)+'.npz')
            assert r.sha256(prior) == aliases[sid]['score_cache_sha256']
            with np.load(prior) as old:
                for k, arm in [('B0','L12_B0'), ('W6','L6_OM-PERM'), ('L6','L6_B0')]:
                    assert np.array_equal(old[k], scores[arm])
    else:
        assert meta['scores_npz_sha256'] == costs[sid]['npz_sha256']
    fp = [r.sha256(p) for p in (__file__, r.__file__, v.__file__, official.__file__)]
    stamp = v.digest(json.dumps([state, fp, meta['scores_npz_sha256'], sha,
                                 v.digest(y.tobytes())], sort_keys=True).encode())
    cache = OUT/(xkey(sid)+'.json')
    path = cache.with_suffix('.npz')
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['stamp'] == stamp and saved['entry']['windows_sha'] == r.sha256(path):
            return saved
    data = dict(starts=grid, events=np.asarray(events, dtype=int).reshape(-1, 2)+c)
    diffs = []
    for name, z in signals(scores, c).items():
        mode = 'max' if name == 'B0_max' else 'mean'
        windows = np.lib.stride_tricks.sliding_window_view(z, 240)[grid]
        bad = ~np.isfinite(windows).all(axis=1)
        vals = windows.max(axis=1) if mode == 'max' else windows.mean(axis=1, dtype=np.float64)
        vals[bad] = np.nan
        data[name], data[name+'_bad'] = vals, bad
        if name not in v.SYSTEMS:
            continue
        sel, invalid = v.select(z, grid, mode)
        assert len(sel) == (len(grid)+99)//100 and invalid == bad.sum()
        hits = int(r.window_event_hits(sel, c, events).sum())
        if e and name in ('B0', 'W6', 'B0_max'):
            old = p0[sid, name.replace('_', '')]
            prior = list(map(int, old['selected'].split()))
            assert (sel, hits, len(sel)) == (prior, int(old['hits']), int(old['K'])), (
                sid, name, sel, prior, hits, old['hits'])
        if not e:
            old = part[sid, name]
            assert (sel, hits, len(events), len(grid), g) == (
                json.loads(old['starts']), int(old['event_hits']), int(old['events']),
                int(old['candidates']), old['group']), (sid, name)
        if name in ('B0', 'B0_max') and events:
            old = pooling[sid]
            other = (int(old['budget']), int(old[mode+'_hits']))
            if (len(sel), hits) != other:
                rel = np.arange(c, T-239, 60)
                prev, _ = v.select(z, rel, mode)
                assert len(rel) == len(grid)+1 and other == (
                    len(prev), int(r.window_event_hits(prev, c, events).sum())), (sid, name, other)
                diffs.append(dict(id=sid, E=e, system=name, omitted=int(rel[-1]),
                                  old_K=other[0], K=len(sel), old_hits=other[1], hits=hits))
    rows = v.evaluate(state, scores, x[c:], y, official)[0] if e else [
        part[sid, name] for name in v.SYSTEMS]
    for row in rows:
        assert not row['official_error'] and (not events or all(
            not row[m+'_reason'] for m in v.METRICS)), row
    np.savez_compressed(path, **data)
    entry = dict(**state, E=e, input_sha=sha, point_sha=meta['scores_npz_sha256'],
                 point_dir=('repair' if driver == 'repair.py' else 'e1') if e else 'scores',
                 path=str(path), windows_sha=r.sha256(path), candidates=len(grid))
    result = dict(entry=entry, rows=rows, diffs=diffs, stamp=stamp)
    r.atomic_json(cache, result)
    return result


if __name__ == '__main__':
    e0 = index('src/evaluation_metadata.csv')
    cohort = index('src/cohort.csv') | {s: dict(a, E='0', group=a['group_id']) for s, a in e0.items()}
    metadata = e0 | index('pool.csv')
    aliases = index('src/pr123_review6_aliases.csv')
    costs = index('src/cost.csv')
    pooling = index('src/pooling.csv')
    p0 = {(a['id'], a['system']): a for a in read('src/arms.csv')}
    part = {(a['id'], a['system']): a for a in read('src/series.csv')}
    assert set(cohort) == set(metadata) == set(costs) | set(aliases)
    assert len(cohort) == 559 and len(part) == 3150
    pending = set(cohort)
    done = {}
    with Pool(6) as pool:
        while pending:
            available = [s for s in pending if s in costs or Path('e1', xkey(s)+'.json').exists()]
            if not available:
                assert not Path('score.status').exists(), 'scoring ended with missing IDs'
                time.sleep(10)
                continue
            for item in pool.imap_unordered(one, sorted(available)):
                sid = item['entry']['id']
                done[sid] = item
                pending.remove(sid)
                print(len(done), sid)
    out = [done[s] for s in sorted(done)]
    write('series.csv', [a for i in out for a in i['rows']])
    write('l2.csv', [a for i in out for a in i['diffs']])
    write('index.csv', [i['entry'] for i in out])
