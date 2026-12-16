"""S12-TAXONOMY full run, step 1: classify every test-segment event of the 559 series.

Reads only raw values, labels, train_end and P0 (periods.csv). No B0 input.
Writes classes.csv (+ classes.sha256) and, separately, mp_detector.csv
(m = long level matrix profile used as a detector, PREREG §5).
Run on kuo in the staging directory: source env.sh; python3 taxonomy_full.py
"""
import csv, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.signal import welch
from profile_cpu import cohort, events, load, measure, windows
from freeze import LEVELS, classify, digest, write

WORKERS = 10


def stratum(sid, n_events):
    if sid.startswith('UCR2021::'):
        return 'UCR'
    return 'TSB-SINGLE' if n_events == 1 else 'TSB-MULTI'


def period_check(x, cut, p0, reliable):
    """PREREG §2: Welch on the train prefix (pilot SELECTION.md settings)."""
    f, p = welch(x[:cut], nperseg=min(4096, cut), detrend='linear')
    if not p[1:].max():
        return float('nan'), 'no_power'
    pw = 1 / f[1 + np.argmax(p[1:])]
    if not reliable:
        return pw, 'unreliable'
    ratio = pw / p0
    if abs(p0 - pw) / p0 <= .1:
        return pw, 'consistent'
    if abs(ratio - 2) <= .2 or abs(ratio - .5) <= .05:
        return pw, 'harmonic'
    return pw, 'inconsistent'


def run(task):
    sid, cut, k, m = task
    x, y = load(sid)
    t = time.monotonic()
    ev = events(y, cut)
    out = measure(x, y, m, ev, cut, k == 'long')
    sec = time.monotonic() - t
    print(f'{sid} {k} m={m} T={len(x)} {sec:.1f}s', file=sys.stderr, flush=True)
    return task, out, sec


if __name__ == '__main__':
    rows = cohort()  # sorted by length, longest first
    tasks = [(r['id'], int(r['train_end']), k, m)
             for r in rows for k, m in zip(LEVELS, windows(r))]
    t0 = time.monotonic()
    with Pool(WORKERS) as pool:
        res = {task[:3]: (out, sec) for task, out, sec in pool.imap_unordered(run, tasks, chunksize=1)}
    print(f'all joins {time.monotonic()-t0:.0f}s', file=sys.stderr)
    table, mp = [], []
    for r in sorted(rows, key=lambda r: r['id']):
        sid, cut = r['id'], int(r['train_end'])
        x, y = load(sid)
        ev = events(y, cut)
        assert len(ev) >= 1
        pw, status = period_check(x, cut, int(r['P0']), int(r['reliable']))
        for e, (a, b) in enumerate(ev):
            row = dict(id=sid, group_id=r['group_id'], family=r['family'],
                       stratum=stratum(sid, len(ev)), T=len(x), train_end=cut,
                       P0=r['P0'], reliable=r['reliable'], PW=pw, period=status,
                       n_events=len(ev), event=e, start=int(a), end=int(b))
            for k, m in zip(LEVELS, windows(r)):
                out, sec = res[(sid, cut, k)]
                row[k + '_m'] = m
                row[k + '_n'] = out.get('n', 0)
                row[k + '_seconds'] = sec
                for v in ('z_max', 'z', 'raw_max', 'raw'):
                    row[k + '_' + v] = out[v][e] if v in out else float('nan')
            # A missing level (series shorter than m, or no normal reference) counts as not novel.
            row['missing_levels'] = ';'.join(k for k in LEVELS if math.isnan(row[k + '_z']))
            row['class'] = classify({k: (0 if isinstance(v, float) and math.isnan(v) else v)
                                     for k, v in row.items()})
            table.append(row)
            out, sec = res[(sid, cut, 'long')]
            mp.append(dict(id=sid, event=e, long_m=windows(r)[2],
                           mp_hit='' if 'mp_hit' not in out or out['mp_hit'][e] is None
                           else out['mp_hit'][e]))
    write('classes.csv', table)
    Path('classes.sha256').write_text(digest('classes.csv') + '  classes.csv\n')
    write('mp_detector.csv', mp)
    print('events', len(table), 'sha', digest('classes.csv'), file=sys.stderr)
