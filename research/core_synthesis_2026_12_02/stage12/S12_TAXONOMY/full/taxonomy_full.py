"""S12-TAXONOMY full run, step 1: classify every test-segment event of the 559 series.

Reads only raw values, labels, train_end, P0/reliable (periods.csv) and preflight.csv.
No B0 input. Writes classes.csv (+ classes.sha256) and, separately, mp_detector.csv
(long-level matrix profile used as a detector, PREREG §5).

Rules added after the first full attempt crashed (review of PR #123, §5):
- series with no test-segment event are skipped and counted (preflight.csv);
- empty P0 (all reliable=0) uses the no-reliable-period scales 60/240/720 (profile_cpu.windows);
- a level that cannot be computed (series shorter than m, no normal reference, non-finite
  event peak) is recorded as unknown (empty cell) -- never as "not novel";
- sensitivity: pseudo-event percentile. For each event the query block has K windows
  (all windows overlapping the event). The event's block maximum is compared with the block
  maxima of every run of K consecutive normal windows (same length, same candidate count)
  instead of with single normal windows.
Run on kuo in the staging directory: source env.sh; python3 taxonomy_full.py
"""
import csv, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.signal import welch
from profile_cpu import cohort, events, hits, load, profiles, windows
from freeze import LEVELS, digest, write

WORKERS = 10
CLASSES = ('SHORT', 'CYCLE', 'LONG', 'AMP', 'NONE')


def classify(r, t=99, suffix=''):
    """Sequential rule of PREREG §4; None (unknown) blocks any decision that needs it."""
    for k in LEVELS:
        v = r[k + '_z' + suffix]
        if v is None:
            return 'UNKNOWN'
        if v >= t:
            return k.upper()
    raw = [r[k + '_raw' + suffix] for k in LEVELS]
    if any(v is not None and v >= t for v in raw):
        return 'AMP'
    return 'UNKNOWN' if None in raw else 'NONE'


def sliding_max(w, K):
    """max(w[s:s+K]) for every s (van Herk / Gil-Werman, O(n))."""
    n = len(w)
    a = np.r_[w, np.full((-n) % K, -np.inf)].reshape(-1, K)
    pre = np.maximum.accumulate(a, 1).ravel()
    suf = np.maximum.accumulate(a[:, ::-1], 1)[:, ::-1].ravel()
    s = np.arange(n - K + 1)
    return np.maximum(suf[s], pre[s + K - 1])


def pseudo_maxima(v, valid, K, cache):
    if K not in cache:
        if K > len(v):
            cache[K] = np.empty(0)
        else:
            c = np.r_[0, np.cumsum(valid)]
            ok = (c[K:] - c[:-K]) == K
            cache[K] = np.sort(sliding_max(np.where(valid, v, -np.inf), K)[ok])
    return cache[K]


def measure_level(x, y, m, ev, cut, detector):
    """Per event: z/raw peak, percentile vs normal windows, pseudo-event percentile."""
    out = [dict() for _ in ev]
    reason = ''
    if len(x) < m:
        return out, None, 'series_shorter_than_m'
    q, z, d, mp = profiles(x, y, m, detector)
    for name, v in (('z', z), ('raw', d)):
        valid = ~q & np.isfinite(v)
        ref = np.sort(v[valid])
        cache = {}
        for e, (a, b) in enumerate(ev):
            block = v[max(0, a - m + 1):b]
            peak = np.max(block) if len(block) else np.nan
            o = out[e]
            o[name + '_max'] = peak
            if not len(ref) or not np.isfinite(peak):
                reason = reason or ('no_normal_reference' if not len(ref) else 'nonfinite_peak')
                continue
            o[name] = 100 * ref.searchsorted(peak, side='left') / len(ref)
            pm = pseudo_maxima(v, valid, len(block), cache)
            o[name + '_pseudo_n'] = len(pm)
            if len(pm):
                o[name + '_pseudo'] = 100 * pm.searchsorted(peak, side='left') / len(pm)
            o['n'] = len(ref)
            o['K'] = len(block)
    mp_hit = None
    if detector:
        start = m // 2
        scores = np.pad(mp, (start, m - 1 - start), mode='edge')
        mp_hit = hits(scores, y, cut, ev)
    return out, mp_hit, reason


def period_check(x, cut, p0, reliable):
    """PREREG §2: Welch on the train prefix (pilot SELECTION.md settings)."""
    f, p = welch(x[:cut], nperseg=min(4096, cut), detrend='linear')
    pw = 1 / f[1 + np.argmax(p[1:])] if p[1:].max() else float('nan')
    if not reliable:
        return pw, 'unreliable'
    if not p[1:].max():
        return pw, 'no_power'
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
    out, mp_hit, reason = measure_level(x, y, m, ev, cut, k == 'long')
    sec = time.monotonic() - t
    print(f'{sid} {k} m={m} T={len(x)} {sec:.1f}s', file=sys.stderr, flush=True)
    return task, out, mp_hit, reason, sec


def cell(o, key):
    v = o.get(key)
    return None if v is None else float(v)


if __name__ == '__main__':
    pre = {r['id']: r for r in csv.DictReader(open('preflight.csv'))}
    rows = [r for r in cohort() if int(pre[r['id']]['n_events']) > 0]  # longest first
    skipped = [sid for sid, r in pre.items() if int(r['n_events']) == 0]
    print('skipped (no test event):', skipped, file=sys.stderr, flush=True)
    tasks = [(r['id'], int(r['train_end']), k, m)
             for r in rows for k, m in zip(LEVELS, windows(r))]
    t0 = time.monotonic()
    res = {}
    with Pool(WORKERS) as pool:
        for task, out, mp_hit, reason, sec in pool.imap_unordered(run, tasks, chunksize=1):
            res[task[:3]] = (out, mp_hit, reason, sec)
    print(f'all joins {time.monotonic()-t0:.0f}s', file=sys.stderr, flush=True)
    table, mp = [], []
    for r in sorted(rows, key=lambda r: r['id']):
        sid, cut = r['id'], int(r['train_end'])
        p = pre[sid]
        x, y = load(sid)
        ev = events(y, cut)
        assert len(ev) == int(p['n_events'])
        rel = int(r['reliable'])
        pw, status = period_check(x, cut, int(r['P0']) if rel else None, rel)
        for e, (a, b) in enumerate(ev):
            row = dict(id=sid, group_id=r['group_id'], family=r['family'], source=p['source'],
                       stratum=p['stratum'], T=len(x), train_end=cut, P0=r['P0'], reliable=rel,
                       PW=pw, period=status, n_events=len(ev), event=e, start=int(a), end=int(b))
            reasons = []
            for k, m in zip(LEVELS, windows(r)):
                out, mp_hit, reason, sec = res[(sid, cut, k)]
                o = out[e] if out else {}
                row[k + '_m'] = m
                row[k + '_n'] = o.get('n', 0)
                row[k + '_K'] = o.get('K', '')
                row[k + '_seconds'] = sec
                for v in ('z_max', 'z', 'raw_max', 'raw', 'z_pseudo', 'raw_pseudo'):
                    row[k + '_' + v] = cell(o, v)
                row[k + '_pseudo_n'] = o.get('z_pseudo_n', '')
                if row[k + '_z'] is None or row[k + '_raw'] is None:
                    reasons.append(f'{k}:{reason or "unknown"}')
            row['unknown_levels'] = ';'.join(reasons)
            row['class'] = classify(row)
            row['class_pseudo'] = classify(row, 99, '_pseudo')
            table.append({k: ('' if v is None else v) for k, v in row.items()})
            _, mp_hit, _, _ = res[(sid, cut, 'long')]
            mp.append(dict(id=sid, event=e, long_m=windows(r)[2],
                           mp_hit='' if mp_hit is None or mp_hit[e] is None else mp_hit[e]))
    write('classes.csv', table)
    Path('classes.sha256').write_text(digest('classes.csv') + '  classes.csv\n')
    write('mp_detector.csv', mp)
    print('events', len(table), 'skipped series', len(skipped), 'sha', digest('classes.csv'),
          file=sys.stderr, flush=True)
