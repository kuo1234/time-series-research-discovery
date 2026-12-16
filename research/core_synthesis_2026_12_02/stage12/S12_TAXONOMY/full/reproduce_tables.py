"""Rebuild every S12-TAXONOMY full-run table from the committed per-event file.

    python3 reproduce_tables.py            # print markdown tables, write results.json
    python3 reproduce_tables.py --check    # recompute and compare with results.json

Reads only `events.csv` (one row per test-segment event). Standard library + numpy.
Group-equal share = mean over groups of (events of the class / events in the column) within
the group, over groups with at least one event in the column. Group bootstrap: 10,000
resamples of groups with replacement, `numpy.random.default_rng(202712161600)` restarted
for every scope, percentile 95% interval.
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ('SHORT', 'CYCLE', 'LONG', 'AMP', 'NONE')
LEVELS = ('short', 'cycle', 'long')
SEED, B = 202712161600, 10_000


def classify(r, t):
    for k in LEVELS:
        if r[k + '_z'] >= t:
            return k.upper()
    return 'AMP' if any(r[k + '_raw'] >= t for k in LEVELS) else 'NONE'


def load():
    rows = list(csv.DictReader(open(HERE / 'events.csv')))
    for r in rows:
        for k in LEVELS:
            for v in ('z', 'raw'):
                s = r[k + '_' + v]
                r[k + '_' + v] = 0.0 if s in ('', 'nan') else float(s)  # missing level = not novel
        r['B0_hit'] = None if r['B0_hit'] == '' else int(r['B0_hit'])
        r['mp_hit'] = None if r['mp_hit'] == '' else int(r['mp_hit'])
        assert classify(r, 99) == r['class'], r['id']
    return rows


def weights(groups):
    """Resample multiplicities, shape (B, G)."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(groups), size=(B, len(groups)))
    w = np.zeros((B, len(groups)))
    for g in range(len(groups)):
        w[:, g] = (idx == g).sum(1)
    return w


def ge(num, den, w):
    """Group-equal ratio, point estimate and bootstrap CI."""
    valid = den > 0
    ratio = np.where(valid, num / np.where(valid, den, 1), 0.)
    point = float(ratio[valid].mean()) if valid.any() else None
    if point is None:
        return dict(ge=None, lo=None, hi=None)
    vw = w @ valid
    boot = (w @ ratio)[vw > 0] / vw[vw > 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(ge=point, lo=float(lo), hi=float(hi))


def scope_table(rows, cls):
    """Five classes x B0 miss/hit, counts, column shares, group-equal shares with CI."""
    rows = [r for r in rows if r['B0_hit'] is not None]
    groups = sorted({r['group_id'] for r in rows})
    gi = {g: i for i, g in enumerate(groups)}
    w = weights(groups)
    G = len(groups)

    def tally(pred):
        v = np.zeros(G)
        for r in rows:
            if pred(r):
                v[gi[r['group_id']]] += 1
        return v

    out = dict(events=len(rows), groups=G, cells={})
    for col, h in (('miss', 0), ('hit', 1)):
        den = tally(lambda r: r['B0_hit'] == h)
        n = int(den.sum())
        out[col] = n
        for c in CLASSES + ('LONG+CYCLE',):
            members = ('LONG', 'CYCLE') if c == 'LONG+CYCLE' else (c,)
            num = tally(lambda r: r['B0_hit'] == h and cls(r) in members)
            out['cells'][f'{col}:{c}'] = dict(n=int(num.sum()), share=num.sum() / n if n else None,
                                              **ge(num, den, w))
    for c in CLASSES:
        den = tally(lambda r: cls(r) == c)
        num = tally(lambda r: cls(r) == c and r['B0_hit'] == 0)
        n = int(den.sum())
        out['cells'][f'missrate:{c}'] = dict(n=n, misses=int(num.sum()),
                                             share=num.sum() / n if n else None, **ge(num, den, w))
    return out


def mp_table(rows, cls):
    out = {}
    for name, pred in (('LONG', lambda r: cls(r) == 'LONG'),
                       ('LONG_B0miss', lambda r: cls(r) == 'LONG' and r['B0_hit'] == 0),
                       ('ALL', lambda r: True),
                       ('B0miss', lambda r: r['B0_hit'] == 0)):
        sel = [r for r in rows if pred(r) and r['mp_hit'] is not None and r['B0_hit'] is not None]
        out[name] = dict(n=len(sel), hits=sum(r['mp_hit'] for r in sel),
                         rate=sum(r['mp_hit'] for r in sel) / len(sel) if sel else None)
    for c in CLASSES:
        sel = [r for r in rows if cls(r) == c and r['mp_hit'] is not None and r['B0_hit'] is not None]
        out['class:' + c] = dict(n=len(sel), hits=sum(r['mp_hit'] for r in sel),
                                 B0_hits=sum(r['B0_hit'] for r in sel))
    return out


def verdict(lc_share, mp_long):
    if lc_share is None:
        return None
    if lc_share >= .40 and mp_long is not None and mp_long < .70:
        return 'GAP'  # time structure is one of the main gaps
    if lc_share < .20:
        return 'NOT_MAIN'
    return 'MIDDLE'


def compute():
    rows = load()
    single = [r for r in rows if r['stratum'] in ('UCR', 'TSB-SINGLE')]
    multi = [r for r in rows if r['stratum'] == 'TSB-MULTI']
    base = lambda r: r['class']
    res = dict(n_events=len(rows), n_series=len({r['id'] for r in rows}),
               n_single=len(single), n_multi_events=len(multi),
               n_multi_series=len({r['id'] for r in multi}),
               B0_na=[r['id'] for r in rows if r['B0_hit'] is None],
               mp_na=[r['id'] for r in rows if r['mp_hit'] is None],
               missing_levels=sorted({r['id'] for r in rows if r['missing_levels']}))
    scopes = {'SINGLE': single,
              'UCR': [r for r in single if r['stratum'] == 'UCR'],
              'TSB-SINGLE': [r for r in single if r['stratum'] == 'TSB-SINGLE'],
              'MISS52': [r for r in single if r['miss52'] == '1'],
              'TSB-MULTI(desc)': multi}
    res['main'] = {k: scope_table(v, base) for k, v in scopes.items()}
    res['mp'] = {k: mp_table(v, base) for k, v in scopes.items()}
    res['sensitivity'] = {}
    for t in (95, 99.9):
        f = lambda r, t=t: classify(r, t)
        res['sensitivity'][f'threshold_{t}'] = {k: scope_table(scopes[k], f) for k in ('SINGLE', 'UCR', 'TSB-SINGLE', 'MISS52')}
        res['sensitivity'][f'threshold_{t}_mp'] = mp_table(single, f)
    cons = [r for r in single if r['period'] == 'consistent']
    res['sensitivity']['consistent_period'] = {'SINGLE': scope_table(cons, base),
                                               'UCR': scope_table([r for r in cons if r['stratum'] == 'UCR'], base),
                                               'TSB-SINGLE': scope_table([r for r in cons if r['stratum'] == 'TSB-SINGLE'], base)}
    res['sensitivity']['consistent_period_mp'] = mp_table(cons, base)
    res['period_status'] = {s: len({r['id'] for r in single if r['period'] == s})
                            for s in sorted({r['period'] for r in single})}
    # §6 decision on the main single-event analysis, event-count share (primary) and group-equal share.
    m = res['main']['SINGLE']['cells']['miss:LONG+CYCLE']
    mp_long = res['mp']['SINGLE']['LONG']['rate']
    res['decision'] = dict(lc_share=m['share'], lc_ge=m['ge'], lc_lo=m['lo'], lc_hi=m['hi'],
                           mp_long=mp_long, verdict_count=verdict(m['share'], mp_long),
                           verdict_ge=verdict(m['ge'], mp_long))
    res['decision_sensitivity'] = {}
    for name, tab, mpt in [('threshold_95', res['sensitivity']['threshold_95']['SINGLE'], res['sensitivity']['threshold_95_mp']),
                           ('threshold_99.9', res['sensitivity']['threshold_99.9']['SINGLE'], res['sensitivity']['threshold_99.9_mp']),
                           ('consistent_period', res['sensitivity']['consistent_period']['SINGLE'], res['sensitivity']['consistent_period_mp'])]:
        c = tab['cells']['miss:LONG+CYCLE']
        res['decision_sensitivity'][name] = dict(lc_share=c['share'], lc_ge=c['ge'], mp_long=mpt['LONG']['rate'],
                                                 verdict=verdict(c['share'], mpt['LONG']['rate']))
    return res


def pct(v):
    return '—' if v is None else f'{100*v:.1f}%'


def markdown(res):
    lines = []
    for name, t in res['main'].items():
        lines.append(f"\n### {name}（{t['events']} 件、{t['groups']} 組；B0 漏 {t['miss']}、中 {t['hit']}）\n")
        lines.append('| 類別 | 漏：件數 | 漏：比例 | 漏：組等權 [95% CI] | 中：件數 | 中：比例 | 中：組等權 [95% CI] | 類內漏報率 | 類內漏報率（組等權） |')
        lines.append('|---|---:|---:|---|---:|---:|---|---:|---|')
        for c in CLASSES + ('LONG+CYCLE',):
            mi, hi = t['cells'][f'miss:{c}'], t['cells'][f'hit:{c}']
            mr = t['cells'].get(f'missrate:{c}')
            rate = '' if mr is None else f"{mr['misses']}/{mr['n']} = {pct(mr['share'])}"
            rge = '' if mr is None else f"{pct(mr['ge'])} [{pct(mr['lo'])}, {pct(mr['hi'])}]"
            lines.append(f"| {c} | {mi['n']} | {pct(mi['share'])} | {pct(mi['ge'])} [{pct(mi['lo'])}, {pct(mi['hi'])}] | "
                         f"{hi['n']} | {pct(hi['share'])} | {pct(hi['ge'])} [{pct(hi['lo'])}, {pct(hi['hi'])}] | {rate} | {rge} |")
    lines.append('\n### m = 長尺度 MP 偵測器（1% 候選政策）\n')
    lines.append('| 範圍 | LONG 命中 | LONG 且 B0 漏 | 全部事件 | B0 漏的事件 |')
    lines.append('|---|---|---|---|---|')
    for name, t in res['mp'].items():
        f = lambda d: f"{d['hits']}/{d['n']} = {pct(d['rate'])}"
        lines.append(f"| {name} | {f(t['LONG'])} | {f(t['LONG_B0miss'])} | {f(t['ALL'])} | {f(t['B0miss'])} |")
    lines.append('\n### 敏感度（單事件 UCR＋TSB-SINGLE；B0 漏掉的事件中的類別件數）\n')
    lines.append('| 設定 | 漏報數 | SHORT | CYCLE | LONG | AMP | NONE | LONG+CYCLE | 組等權 LONG+CYCLE | MP 在 LONG 的命中 | §6 判讀 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|')
    rowsets = [('門檻 99（主）', res['main']['SINGLE'], res['mp']['SINGLE'], res['decision']['verdict_count']),
               ('門檻 95', res['sensitivity']['threshold_95']['SINGLE'], res['sensitivity']['threshold_95_mp'],
                res['decision_sensitivity']['threshold_95']['verdict']),
               ('門檻 99.9', res['sensitivity']['threshold_99.9']['SINGLE'], res['sensitivity']['threshold_99.9_mp'],
                res['decision_sensitivity']['threshold_99.9']['verdict']),
               ('只用週期估計一致', res['sensitivity']['consistent_period']['SINGLE'], res['sensitivity']['consistent_period_mp'],
                res['decision_sensitivity']['consistent_period']['verdict'])]
    for name, t, mpt, v in rowsets:
        c = t['cells']
        lc = c['miss:LONG+CYCLE']
        lines.append(f"| {name} | {t['miss']} | " + ' | '.join(str(c[f'miss:{k}']['n']) for k in CLASSES) +
                     f" | {lc['n']} ({pct(lc['share'])}) | {pct(lc['ge'])} [{pct(lc['lo'])}, {pct(lc['hi'])}] | "
                     f"{mpt['LONG']['hits']}/{mpt['LONG']['n']} = {pct(mpt['LONG']['rate'])} | {v} |")
    return '\n'.join(lines)


def same(a, b, path='$'):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{path}[{i}]')
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None and math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (path, a, b)
    else:
        assert a == b, (path, a, b)


if __name__ == '__main__':
    res = json.loads(json.dumps(compute()))
    if '--check' in sys.argv:
        same(res, json.load(open(HERE / 'results.json')))
        print('OK: results.json reproduced')
    else:
        (HERE / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n')
        print(markdown(res))
