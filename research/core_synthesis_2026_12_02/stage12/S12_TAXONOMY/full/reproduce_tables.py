"""Rebuild every S12-TAXONOMY full-run table from the committed per-event file.

    python3 reproduce_tables.py            # print markdown tables, write results.json
    python3 reproduce_tables.py --check    # recompute and compare with results.json

Reads only `events.csv` (one row per test-segment event). Standard library + numpy; runs in seconds.
- Strata come from the labels (preflight): UCR / TSB-SINGLE = exactly one test event; MULTI = 2+.
- An empty novelty cell is `unknown`. Main tables exclude events whose class is UNKNOWN and
  events without a B0 decision; sensitivities include UNKNOWN as "not novel" or as "novel".
- Group-equal share = mean over groups of (events of the class / events in the column) within
  the group, over groups with at least one event in the column. Group bootstrap: 10,000
  resamples of the scope's groups with replacement, `numpy.random.default_rng(202712161600)`
  restarted for every table, percentile 95% interval.
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ('SHORT', 'CYCLE', 'LONG', 'AMP', 'NONE')
LEVELS = ('short', 'cycle', 'long')
SEED, B = 202712161600, 10_000


def classify(r, t=99, suffix='', unknown=None):
    """PREREG §4 sequential rule; unknown=None keeps unknown cells as UNKNOWN,
    otherwise they are replaced by that percentile (0 = not novel, 100 = novel)."""
    def val(k):
        v = r[k + suffix]
        return unknown if v is None else v
    for k in LEVELS:
        v = val(k + '_z')
        if v is None:
            return 'UNKNOWN'
        if v >= t:
            return k.upper()
    raw = [val(k + '_raw') for k in LEVELS]
    if any(v is not None and v >= t for v in raw):
        return 'AMP'
    return 'UNKNOWN' if None in raw else 'NONE'


def load():
    rows = list(csv.DictReader(open(HERE / 'events.csv')))
    for r in rows:
        for k in LEVELS:
            for v in ('z', 'raw', 'z_pseudo', 'raw_pseudo'):
                s = r[k + '_' + v]
                r[k + '_' + v] = None if s == '' else float(s)
        for k in ('B0_hit', 'mp_hit'):
            r[k] = None if r[k] == '' else int(r[k])
        assert classify(r) == r['class'] and classify(r, suffix='_pseudo') == r['class_pseudo'], r['id']
    return rows


def weights(groups):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(groups), size=(B, len(groups)))
    w = np.zeros((B, len(groups)))
    for g in range(len(groups)):
        w[:, g] = (idx == g).sum(1)
    return w


def ge(num, den, w):
    valid = den > 0
    if not valid.any():
        return dict(ge=None, lo=None, hi=None)
    ratio = np.where(valid, num / np.where(valid, den, 1), 0.)
    vw = w @ valid
    boot = (w @ ratio)[vw > 0] / vw[vw > 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(ge=float(ratio[valid].mean()), lo=float(lo), hi=float(hi))


def scope_table(rows, cls):
    """Five classes x B0 miss/hit: counts, column shares, group-equal shares with CI."""
    all_rows = rows
    rows = [r for r in rows if r['B0_hit'] is not None and cls(r) != 'UNKNOWN']
    out = dict(events=len(rows), excluded_unknown=sum(cls(r) == 'UNKNOWN' for r in all_rows),
               excluded_b0_na=sum(r['B0_hit'] is None for r in all_rows), cells={})
    groups = sorted({r['group_id'] for r in rows})
    out['groups'] = len(groups)
    if not groups:
        return out
    gi = {g: i for i, g in enumerate(groups)}
    w = weights(groups)

    def tally(pred):
        v = np.zeros(len(groups))
        for r in rows:
            if pred(r):
                v[gi[r['group_id']]] += 1
        return v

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


def rate(sel, key):
    sel = [r for r in sel if r[key] is not None]
    return dict(n=len(sel), hits=sum(r[key] for r in sel),
                rate=sum(r[key] for r in sel) / len(sel) if sel else None)


def mp_table(rows, cls):
    rows = [r for r in rows if r['B0_hit'] is not None and cls(r) != 'UNKNOWN']
    out = {'LONG': rate([r for r in rows if cls(r) == 'LONG'], 'mp_hit'),
           'LONG_B0miss': rate([r for r in rows if cls(r) == 'LONG' and r['B0_hit'] == 0], 'mp_hit'),
           'ALL': rate(rows, 'mp_hit'),
           'B0miss': rate([r for r in rows if r['B0_hit'] == 0], 'mp_hit')}
    for c in CLASSES:
        sel = [r for r in rows if cls(r) == c]
        out['class:' + c] = dict(mp=rate(sel, 'mp_hit'), B0=rate(sel, 'B0_hit'))
    return out


def verdict(lc_share, mp_long):
    if lc_share is None:
        return None
    if lc_share >= .40 and mp_long is not None and mp_long < .70:
        return 'GAP'
    if lc_share < .20:
        return 'NOT_MAIN'
    return 'MIDDLE'


def compute():
    rows = load()
    single = [r for r in rows if r['stratum'] in ('UCR', 'TSB-SINGLE')]
    multi = [r for r in rows if r['stratum'] == 'MULTI']
    base = lambda r: r['class']
    scopes = {'SINGLE': single,
              'UCR': [r for r in single if r['stratum'] == 'UCR'],
              'TSB-SINGLE': [r for r in single if r['stratum'] == 'TSB-SINGLE'],
              'MISS52': [r for r in single if r['miss52'] == '1'],
              'MULTI(desc)': multi}
    res = dict(n_events=len(rows), n_series=len({r['id'] for r in rows}),
               n_single=len(single), n_multi_events=len(multi), n_multi_series=len({r['id'] for r in multi}),
               class_counts_all={c: sum(r['class'] == c for r in rows) for c in CLASSES + ('UNKNOWN',)},
               unknown_single=[[r['id'], r['unknown_levels']] for r in single if r['class'] == 'UNKNOWN'],
               unknown_cells_single=sum(bool(r['unknown_levels']) for r in single),
               B0_na=sorted({r['id'] for r in rows if r['B0_hit'] is None}),
               mp_na=sorted({r['id'] for r in rows if r['mp_hit'] is None}),
               stratum_vs_series_csv=sorted({(r['id'], r['stratum'], r['series_csv_stratum']) for r in rows
                                             if r['stratum'].replace('MULTI', 'TSB-MULTI') != r['series_csv_stratum']}),
               miss52_B0_hits=sum(r['B0_hit'] or 0 for r in scopes['MISS52']),
               period_status={s: len({r['id'] for r in single if r['period'] == s})
                              for s in sorted({r['period'] for r in single})})
    res['main'] = {k: scope_table(v, base) for k, v in scopes.items()}
    res['mp'] = {k: mp_table(v, base) for k, v in scopes.items()}
    variants = {
        'threshold_95': lambda r: classify(r, 95),
        'threshold_99.9': lambda r: classify(r, 99.9),
        'consistent_period': base,
        'pseudo_event': lambda r: r['class_pseudo'],
        'unknown_as_not_novel': lambda r: classify(r, unknown=0.),
        'unknown_as_novel': lambda r: classify(r, unknown=100.)}
    res['sensitivity'], res['decision_sensitivity'] = {}, {}
    for name, f in variants.items():
        sc = scopes if name != 'consistent_period' else {
            k: [r for r in v if r['period'] == 'consistent'] for k, v in scopes.items()}
        tabs = {k: scope_table(sc[k], f) for k in ('SINGLE', 'UCR', 'TSB-SINGLE', 'MISS52')}
        mpt = mp_table(sc['SINGLE'], f)
        res['sensitivity'][name] = dict(tables=tabs, mp=mpt)
        c = tabs['SINGLE']['cells']['miss:LONG+CYCLE']
        res['decision_sensitivity'][name] = dict(
            lc_share=c['share'], lc_ge=c['ge'], mp_long=mpt['LONG']['rate'],
            verdict_count=verdict(c['share'], mpt['LONG']['rate']),
            verdict_ge=verdict(c['ge'], mpt['LONG']['rate']))
    # Pseudo vs single-window percentile shift (extreme-value bias of the block maximum).
    shift = {}
    for k in LEVELS:
        for v in ('z', 'raw'):
            d = [r[f'{k}_{v}'] - r[f'{k}_{v}_pseudo'] for r in single
                 if r[f'{k}_{v}'] is not None and r[f'{k}_{v}_pseudo'] is not None]
            shift[f'{k}_{v}'] = dict(n=len(d), median=float(np.median(d)), p90=float(np.percentile(d, 90)),
                                     max=float(max(d)), novel_single=sum(r[f'{k}_{v}'] >= 99 for r in single
                                                                          if r[f'{k}_{v}'] is not None),
                                     novel_pseudo=sum(r[f'{k}_{v}_pseudo'] >= 99 for r in single
                                                      if r[f'{k}_{v}_pseudo'] is not None))
    res['pseudo_shift'] = shift
    res['pseudo_transition'] = {}
    for r in single:
        key = f"{r['class']}->{r['class_pseudo']}"
        res['pseudo_transition'][key] = res['pseudo_transition'].get(key, 0) + 1
    # §6 middle rule needs "families where LONG/CYCLE are the majority": B0 misses by family and group.
    miss = [r for r in single if r['B0_hit'] == 0 and r['class'] != 'UNKNOWN']

    def comp(key):
        out = {}
        for k in sorted({key(r) for r in miss}):
            sel = [r for r in miss if key(r) == k]
            c = {cl: sum(r['class'] == cl for r in sel) for cl in CLASSES}
            out[k] = dict(misses=len(sel), **c, lc_share=(c['LONG'] + c['CYCLE']) / len(sel),
                          ids=sorted(r['id'] for r in sel if r['class'] in ('LONG', 'CYCLE')))
        return out
    res['miss_by_family'] = comp(lambda r: r['family'])
    res['miss_by_group'] = {k: v for k, v in comp(lambda r: r['group_id']).items()
                            if v['misses'] >= 2 and v['lc_share'] > .5}
    res['miss52_composition'] = {c: sum(r['class'] == c for r in scopes['MISS52']) for c in CLASSES + ('UNKNOWN',)}
    m = res['main']['SINGLE']['cells']['miss:LONG+CYCLE']
    mp_long = res['mp']['SINGLE']['LONG']['rate']
    res['decision'] = dict(lc_share=m['share'], lc_ge=m['ge'], lc_lo=m['lo'], lc_hi=m['hi'], mp_long=mp_long,
                           verdict_count=verdict(m['share'], mp_long), verdict_ge=verdict(m['ge'], mp_long))
    return res


def pct(v):
    return '—' if v is None else f'{100*v:.1f}%'


def ci(d):
    return f"{pct(d['ge'])} [{pct(d['lo'])}, {pct(d['hi'])}]"


def fr(d):
    return f"{d['hits']}/{d['n']} = {pct(d['rate'])}"


def main_table(t):
    lines = ['| 類別 | 漏：件數 | 漏：比例 | 漏：組等權 [95% CI] | 中：件數 | 中：比例 | 中：組等權 [95% CI] | 類內漏報率 | 類內漏報率（組等權） |',
             '|---|---:|---:|---|---:|---:|---|---:|---|']
    for c in CLASSES + ('LONG+CYCLE',):
        mi, hi = t['cells'][f'miss:{c}'], t['cells'][f'hit:{c}']
        mr = t['cells'].get(f'missrate:{c}')
        r1 = '' if mr is None else f"{mr['misses']}/{mr['n']} = {pct(mr['share'])}"
        r2 = '' if mr is None else ci(mr)
        lines.append(f"| {c} | {mi['n']} | {pct(mi['share'])} | {ci(mi)} | {hi['n']} | {pct(hi['share'])} | {ci(hi)} | {r1} | {r2} |")
    return lines


def markdown(res):
    lines = []
    for name, t in res['main'].items():
        lines.append(f"\n### {name}（{t['events']} 件、{t['groups']} 組；B0 漏 {t.get('miss')}、中 {t.get('hit')}；"
                     f"排除 UNKNOWN {t['excluded_unknown']}、無 B0 判定 {t['excluded_b0_na']}）\n")
        lines += main_table(t)
    lines.append('\n### 長尺度 MP 偵測器（同 1% 候選政策）\n')
    lines.append('| 範圍 | LONG | LONG 且 B0 漏 | 全部事件 | B0 漏的事件 | SHORT | CYCLE | AMP | NONE |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for name, t in res['mp'].items():
        lines.append(f"| {name} | {fr(t['LONG'])} | {fr(t['LONG_B0miss'])} | {fr(t['ALL'])} | {fr(t['B0miss'])} | "
                     + ' | '.join(fr(t['class:' + c]['mp']) for c in ('SHORT', 'CYCLE', 'AMP', 'NONE')) + ' |')
    lines.append('\n### 敏感度（單事件；B0 漏掉的事件中各類件數）\n')
    lines.append('| 設定 | 件數 | 漏報 | SHORT | CYCLE | LONG | AMP | NONE | 排除 UNKNOWN | LONG+CYCLE | 組等權 LONG+CYCLE | MP 在 LONG | §6（件數／組等權） |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|')
    sets = [('門檻 99（主）', res['main']['SINGLE'], res['mp']['SINGLE'], res['decision'])]
    sets += [(k, v['tables']['SINGLE'], v['mp'], res['decision_sensitivity'][k]) for k, v in res['sensitivity'].items()]
    for name, t, mpt, d in sets:
        c = t['cells']
        lc = c['miss:LONG+CYCLE']
        lines.append(f"| {name} | {t['events']} | {t['miss']} | " + ' | '.join(str(c[f'miss:{k}']['n']) for k in CLASSES) +
                     f" | {t['excluded_unknown']} | {lc['n']} ({pct(lc['share'])}) | {ci(lc)} | {fr(mpt['LONG'])} | "
                     f"{d['verdict_count']} / {d['verdict_ge']} |")
    lines.append('\n### 事件區取最大值的極值偏差（單事件；單窗百分位 − pseudo-event 百分位）\n')
    lines.append('| 尺度 | n | 中位數 | 90 百分位 | 最大 | 單窗 ≥99 | pseudo ≥99 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    for k, d in res['pseudo_shift'].items():
        lines.append(f"| {k} | {d['n']} | {d['median']:.2f} | {d['p90']:.2f} | {d['max']:.2f} | {d['novel_single']} | {d['novel_pseudo']} |")
    lines.append('\n### B0 漏掉的單事件，按 family\n')
    lines.append('| family | 漏報 | SHORT | CYCLE | LONG | AMP | NONE | LONG+CYCLE 比例 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k, d in res['miss_by_family'].items():
        lines.append(f"| {k} | {d['misses']} | " + ' | '.join(str(d[c]) for c in CLASSES) + f" | {pct(d['lc_share'])} |")
    lines.append('\nLONG+CYCLE 過半且至少 2 件漏報的來源組：' + '；'.join(
        f"{g}（{d['misses']} 件：{', '.join(i.split('::')[1][:40] for i in d['ids'])}）" for g, d in res['miss_by_group'].items()))
    lines.append('\n52 件（不論 store B0 命中）組成：' + '、'.join(f'{k} {v}' for k, v in res['miss52_composition'].items()))
    lines.append('\n轉換（原類別->pseudo 類別）：' + '、'.join(f'{k} {v}' for k, v in sorted(res['pseudo_transition'].items())))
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
