"""S12-TAXONOMY full run, step 2 (only after classes.csv is written and its SHA recorded).

Adds, per event: B0 1% hit (S7 store, 240/60, NMS 120), the percentile of the event-region
B0 peak among all test-segment B0 point scores, the long-level MP detector hit, and the
52-event flag. Cross-checks per-series B0 recall against S12-PERIOD FIX240.json and records
the S12-PERIOD series.csv stratum next to the label-based one.
"""
import csv, json
from pathlib import Path
import numpy as np
from profile_cpu import DATA, events, hits, key, load
from freeze import digest, write

STORE = DATA / 'S7/out/S7_A3_G1_PILOT025_20261210/scores'

if __name__ == '__main__':
    sha = Path('classes.sha256').read_text().split()[0]
    assert digest('classes.csv') == sha, 'classes.csv changed after freezing'
    rows = list(csv.DictReader(open('classes.csv')))
    mp = {(r['id'], r['event']): r for r in csv.DictReader(open('mp_detector.csv'))}
    fix = json.load(open('FIX240.json'))
    strata = {r['id']: r['stratum'] for r in csv.DictReader(open('series.csv'))}
    miss52 = set(open('miss52.txt').read().split())
    assert miss52 <= {r['id'] for r in rows} and len(miss52) == 52
    cache, checked = {}, 0
    for r in rows:
        sid = r['id']
        if sid not in cache:
            x, y = load(sid)
            cut = int(r['train_end'])
            ev = events(y, cut)
            s = np.load(STORE / key(sid) / 'B0.npy').astype(float)
            assert len(s) == len(x)
            h = hits(s, y, cut, ev)
            if fix[sid]['status'] == 'ok':
                assert None not in h and np.isclose(np.mean(h), fix[sid]['recall']), sid
                checked += 1
            test = s[cut:]
            pct = [float(100 * np.mean(test < s[a:b].max())) for a, b in ev]
            cache[sid] = (ev, h, pct)
        ev, h, pct = cache[sid]
        e = int(r['event'])
        assert (int(r['start']), int(r['end'])) == tuple(ev[e])
        r['series_csv_stratum'] = strata[sid]
        r['B0_hit'] = '' if h[e] is None else h[e]
        r['B0_pct'] = pct[e]
        r['mp_hit'] = mp[(sid, r['event'])]['mp_hit']
        r['miss52'] = int(sid in miss52)
    write('events.csv', rows)
    print('events', len(rows), 'series checked vs FIX240', checked, 'classes.csv sha', sha)
