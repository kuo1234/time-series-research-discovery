"""NIGHT13 C2. Authorized host only: bash run.sh marks13.py <cpu_sha>.

Only marks/*.csv and marks/decision.md are aggregate outputs. Never export
marks/private, which contains local event IDs, coordinates and opening records.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import io
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE.parent/d) for d in ('night13_plan', 'night12', 'night11')]
import score13
import seal13
from marks13_core import WINDOWS, file_rows, replay, select


def ratio(a, b):
    return a/b if b else 'NA'


@lru_cache(maxsize=4)
def bootstrap(g):
    draw = np.random.default_rng(13).integers(g, size=(10000, g))
    weights = np.zeros((10000, g))
    np.add.at(weights, (np.arange(10000)[:, None], draw), 1)
    weights.setflags(write=False)
    return weights


def cluster(sources, a, b, denominator=None):
    """Paired source draws shared across methods. Recompute ratios on each draw."""
    labels, ix = np.unique(sources, return_inverse=True)
    g = len(labels)
    if g < 2:
        return dict(status='unavailable_one_source')
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.ones(len(ix)) if denominator is None else np.asarray(denominator, float)
    if a.shape != b.shape or a.shape != den.shape or a.shape != ix.shape or np.any(den < 0):
        raise ValueError('paired cluster inputs')
    weights = bootstrap(g)
    counts = np.bincount(ix, weights=den)
    total = counts.sum()
    denom = weights @ counts
    keep = denom > 0
    out = dict(sources=g, valid_draws=int(keep.sum()), denominator=total)
    if not total:
        return dict(out, status='unavailable_zero_denominator')
    for field, v in [('absolute', a), ('reference_mean', b), ('delta', a-b)]:
        sums = np.bincount(ix, weights=v)
        lo, hi = np.quantile((weights @ sums)[keep]/denom[keep], [.025, .975])
        out[field] = sums.sum()/total
        prefix = '' if field == 'delta' else field+'_'
        out[prefix+'low'], out[prefix+'high'] = lo, hi
        if np.all(counts > 0):
            equal = sums/counts
            out[prefix+'equal_source'] = equal.mean()
            out[prefix+'equal_low'], out[prefix+'equal_high'] = np.quantile(
                (weights @ equal)/g, [.025, .975])
    delta = a-b
    contribution = np.bincount(ix, weights=delta)
    valid = counts < total
    loo = (delta.sum()-contribution[valid])/(total-counts[valid])
    drop = np.argsort(-contribution, kind='stable')[:2]
    drop = drop[contribution[drop] > 0]
    best = np.argmax(delta)
    worst = np.argsort(delta, kind='stable')[:10]
    out.update(net=delta.sum(), file_positive=int((delta > 0).sum()),
               file_negative=int((delta < 0).sum()), file_zero=int((delta == 0).sum()),
               source_positive=int((contribution > 0).sum()), source_negative=int((contribution < 0).sum()),
               loo_min=loo.min() if loo.size else 'NA', loo_max=loo.max() if loo.size else 'NA',
               loo_nonpositive=int((loo <= 0).sum()), worst_file=delta.min(),
               worst_ten_sum=delta[worst].sum(),
               drop_worst_ten=ratio(delta.sum()-delta[worst].sum(), total-den[worst].sum()),
               drop_best_file=ratio(delta.sum()-delta[best], total-den[best]),
               drop_top_two_positive=ratio(delta.sum()-contribution[drop].sum(), total-counts[drop].sum()))
    return out


def header(panel, arm, ref, policy, n, status='ok'):
    return dict(panel=panel, arm=arm, reference=ref, policy=policy, n=n, status=status)


def write_table(path, rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    if not fields:
        raise ValueError('empty output')
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n', restval='NA')
        w.writeheader()
        w.writerows(rows)


def add(dest, row):
    for k, v in row.items():
        if k.endswith('_max_loss'):
            dest[k] = max(dest[k], v)
        else:
            dest[k] += v


def policy(k, kind):
    return f'{kind}.{k}windows' if kind in WINDOWS else kind+'.25extra'


EXPECTED = dict(points=18160361, boxes=1902, alarms=1908840, normal=1488905, empty=960,
                total=16308, short=13640, single=11536, long=2668,
                covered_total=3008, covered_short=1907, covered_single=1312, covered_long=1101,
                centers=5551, d0_short=449, d0_single=72, d0_long=619)


class Report:
    def __init__(self):
        self.files = Counter()
        self.base = defaultdict(Counter)
        self.tables = {t: defaultdict(Counter) for t in ('marks', 'budget', 'paired', 'funnel')}
        self.ci = defaultdict(list)

    def consume(self, prior, data):
        z = data['base']
        if prior['clean']:
            panels = ['CLEAN']
        else:
            panels = ['U350', 'U279' if prior['outside'] else 'OTHER71']
            if not prior['pilot']:
                panels.append('OMIT30')
            if z['covered_total'] == z['total']:
                panels.append('NO_M2_MISS')
            if z['seen_total'] == z['total']:
                panels.append('NO_REMAINING')
            panels.append('MIXED' if z['long'] and z['short'] else 'LONG_ONLY' if z['long'] else 'SHORT_ONLY')
        for panel in panels:
            self.files[panel] += 1
            self.base[panel].update(z)
            for name, table in self.tables.items():
                if name == 'funnel' and panel != 'U350':
                    continue
                for key, row in data[name].items():
                    add(table[panel, *key], row)
            if panel not in ('U350', 'U279', 'OMIT30', 'OTHER71'):
                continue
            for k, kind, arm, ref in data['paired']:
                primary = (kind, arm, ref) == ('context', 'pool', 'ink3')
                if k != 5 or (not primary and panel != 'U350'):
                    continue
                if kind in WINDOWS and ref == 'pool' and arm != 'reject':
                    continue
                a, b = [data['budget'][k, kind, q] for q in (arm, ref)]
                if (primary or ref.startswith('budget_')) and a['sent'] != b['sent']:
                    raise ValueError('main pair not matched')
                left = z['single']-z['d0_single' if kind == 'joint' else 'seen_single']
                self.ci[panel, kind, arm, ref].append((prior['source'], a, b, left))

    def regression(self):
        n = self.files['U350']
        rows = []
        for arm, table, expected in [
                ('M2_D0', self.base['U350'], EXPECTED),
                ('group.ink3', self.tables['budget']['U350', 5, 'group', 'ink3'],
                 dict(visible=431, count5=367, spaced5=362, new_single=259, normal=7994)),
                ('context.ink3', self.tables['budget']['U350', 5, 'context', 'ink3'],
                 dict(new_single=262, normal=7860))]:
            for metric, target in expected.items():
                value = table[metric]
                rows.append(dict(header('U350', arm, 'history', metric, n,
                                        'ok' if value == target else 'mismatch'),
                                 value=value, expected=target, delta=value-target))
        for status in ('ok', 'missing', 'mismatch', 'unsupported'):
            value = self.base['U350']['replay_'+status]
            rows.append(dict(header('U350', 'D0', 'VP2.L4_LOCK2', 'replay_'+status, n,
                                    'ok' if value == (n if status == 'ok' else 0) else 'incomplete'),
                             value=value, expected=n if status == 'ok' else 0))
        z = self.base['U350']
        if z['night12_checked']:
            rows.append(dict(header('U350', 'windows', 'NIGHT12', 'first_and_starts', n,
                                    'ok' if z['night12_equal'] == n else 'mismatch'),
                             value=z['night12_equal'], expected=n))
        rows.append(dict(header('U350', 'M2', 'NIGHT11', 'per_file', n,
                                'ok' if z['prior_equal'] == n else 'mismatch'),
                         value=z['prior_equal'], expected=n))
        return rows

    def source_rows(self):
        for (panel, kind, arm, ref), records in self.ci.items():
            sources, a, b, left = zip(*records, strict=True)
            for metric in ('new_single', 'new_short', 'new_long', 'new_total', 'normal', 'normal5',
                           'normal61', 'sent', 'recall_single', 'per100_single'):
                den = None
                key = metric
                scale = 1
                if metric == 'recall_single':
                    den, key = left, 'new_single'
                if metric == 'per100_single':
                    if any(x['sent'] != y['sent'] for x, y in zip(a, b, strict=True)):
                        continue
                    den, key, scale = [v['sent'] for v in a], 'new_single', 100
                if kind == 'joint':
                    key = key.replace('new_', 'gain_')
                    metric = metric.replace('new_', 'd0_gain_')
                stats = cluster(sources, [scale*v[key] for v in a], [scale*v[key] for v in b], den)
                yield {**header(panel, arm, ref, policy(5, kind), len(a)), 'metric': metric, **stats}

    def leave_out(self):
        """Only remaining-panel totals. No source names or individual rows."""
        for (panel, kind, arm, ref), records in self.ci.items():
            if kind != 'context' or arm != 'pool' or ref != 'ink3':
                continue
            sources, a, b, _ = zip(*records, strict=True)
            _, ix = np.unique(sources, return_inverse=True)
            if len(set(ix)) < 2:
                continue
            for key in ('new_single', 'normal'):
                diff = np.array([x[key]-y[key] for x, y in zip(a, b, strict=True)])
                sums = np.bincount(ix, weights=diff)
                for rank, i in enumerate(np.argsort(-sums, kind='stable'), 1):
                    n = int((ix != i).sum())
                    net = int(diff.sum()-sums[i])
                    yield dict(header(panel, arm, ref, policy(5, kind), n),
                               metric=key, omitted_contribution_rank=rank, net=net, delta=net/n)

    def export(self, dest):
        tables = defaultdict(list)
        checks = self.regression()
        tables['preflight'] = checks
        tables['source_ci'] = list(self.source_rows())
        tables['leave_out'] = list(self.leave_out())
        for panel, n in self.files.items():
            z = self.base[panel]
            row = dict(header(panel, 'M2_D0', 'M2', 'frozen', n), **z,
                       long_fraction=ratio(z['long_fraction_sum'], z['long']),
                       long_weighted=ratio(z['long_covered_points'], z['long_points']),
                       long_mean_best_iou=ratio(z['long_iou_sum'], z['long']),
                       long_mean_max_gap=ratio(z['long_max_gap_sum'], z['long']),
                       long_mean_abs_start=ratio(z['start_abs_sum'], z['covered_long']),
                       long_mean_abs_end=ratio(z['end_abs_sum'], z['covered_long']))
            if z['replay_ok'] != n:
                row.update(d0_union='NA', d0_union_normal='NA', d0_projected_single='NA',
                           status='additional_only' if panel == 'CLEAN' else 'incomplete_replay')
            tables['baseline'].append(row)
        for t in ('budget', 'marks', 'paired'):
            for (panel, k, kind, arm, *refs), v in self.tables[t].items():
                n = self.files[panel]
                ref = refs[0] if refs else 'D0' if kind == 'joint' else 'M2+first'
                row = dict(header(panel, arm, ref, policy(k, kind), n), **v)
                if t == 'budget':
                    gain = v['gain_single']
                    if self.base[panel]['replay_ok'] != n:
                        for name in list(row):
                            if name.startswith('extra_d0'):
                                row[name] = 'NA'
                    row.update(delivery=ratio(v['sent'], v['cap']), refusal_files=ratio(v['unsent'], n),
                               per100_single=ratio(100*gain, v['sent']),
                               per100_total=ratio(100*v['gain_total'], v['sent']),
                               normal_per_total=ratio(v['normal'], v['gain_total']),
                               normal_per_single=ratio(v['normal'], gain),
                               normal5_per_single=ratio(v['normal5'], gain),
                               normal61_per_single=ratio(v['normal61'], gain))
                    if kind in WINDOWS:
                        row.update(quota_gap=v['visible']-v['count5'],
                                   spacing_gap=v['count5']-v['spaced5'],
                                   pooled_gap=v['pooled_cap']-v['new_single'],
                                   rank_gap=v['spaced5']-v['new_single'] if arm in ('ink3','clip3','s3') else 'NA')
                    if panel in ('CLEAN', 'NO_M2_MISS', 'NO_REMAINING'):
                        tables['clean'].append(row)
                tables[t].append(row)
        failures = ('candidate', 'ink', 'residual', 'fine', 'score', 'local_max', 'spacing',
                    'quota', 'exact', 'alarm', 'peak', 'success')
        fields = sorted({f'first_{mode}_{k}' for mode in ('Bi', 'CAP240') for k in failures}
                        .union(*(v.keys() for v in self.tables['funnel'].values())))
        for (panel, arm, state, group), v in self.tables['funnel'].items():
            if any(sum(v[f'first_{mode}_{k}'] for k in failures) != v['events']
                   for mode in ('Bi', 'CAP240')):
                raise ValueError('funnel stage count')
            row = header(panel, arm, 'C_LONG', 'C_JOINT.Bi_CAP240.a0.1', v['events'])
            row.update(state=state, group=group, **{k: v[k] for k in fields})
            tables['singleton_funnel'].append(row)
        for name, rows in tables.items():
            write_table(dest/(name+'.csv'), rows)
        main = self.tables['paired']['U350', 5, 'context', 'pool', 'ink3']
        delta = main['single_net']
        passed = delta > 0 and main['normal_delta'] <= 0
        valid = all(r['status'] == 'ok' for r in checks)
        ci = next(r for r in tables['source_ci'] if r['panel'] == 'U350' and
                  r['policy'] == 'context.5windows' and r['arm'] == 'pool' and
                  r['reference'] == 'ink3' and r['metric'] == 'new_single')
        decision = '回歸或重播未通過，暫不判定' if not valid else '達標' if passed else '未達標'
        text = f"""# NIGHT13 C2 定位

U350 固定 context 五窗，pool 對 ink3：新增單點毛得 {main['single_gain']}、毛失 {main['single_lost']}、淨變 {delta:+d}，正常標點差 {main['normal_delta']:+d}。主定位機制：**{decision}**。每檔單點差的來源整群 95% 區間 [{ci.get('low','NA')}, {ci.get('high','NA')}]（seed 13，10,000 次）。本批已曝光。

- `preflight.csv` 核對歷史與 VP2 定位窗；`baseline.csv` 為固定 M2 與 D0。CLEAN 僅計追加。原輸出不變，沒有提議取代 D0。長件起訖誤差以命中件的最佳 IoU 框計。
- `marks.csv` 分別列保留 D0、Bi 一框一峰、M2 後追加的事件帳；`new` 排除母框和首窗碰過的整件。`paired.csv` 按事件 ID 比對，joint 以 D0 未中者計。毛失最大值按檔計。
- `budget.csv` 的 cap 為上限，1／3 窗只在相應前綴重新分配；budget 前綴逐檔配平拒答。窗外直接搜點另計，5／61 以中心展開、檔緣截短、重疊取聯集。extra_seen 扣母框及首窗，extra_d0 扣原投影窗。每百點及正常代價以 joint 的 D0 新增、其餘的 new 為分母依據。oracle 只算合法查閱窗可見上限；pooled_cap 為同窗共用五點配額的單點上限。
- `singleton_funnel.csv` 每種狀態以 all 為分母，其餘為交疊分層。C_JOINT 全檔，reject 各自使用合法域；曲線均為既封 C_LONG 加分前與 C_JOINT 加分後，未依標點另改分。精確只計原點。`clean.csv` 獨列 CLEAN、M2 全覆蓋與加首窗後無漏件檔。NA 表示無適用分母或該政策不適用。
"""
        with (dest/'decision.md').open('x', encoding='utf-8') as f:
            f.write(text)
        return valid


class OldViews(pickle.Unpickler):
    """VP2 legacy score-host record only, SHA checked before decoding.

    No arbitrary globals. All NIGHT11 and NIGHT13 arrays use allow_pickle=False.
    """
    def find_class(self, module, name):
        if (module, name) == ('numpy', 'dtype'):
            return np.dtype
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == 'scalar':
            return super().find_class(module, name)
        raise pickle.UnpicklingError('unsupported legacy record type')


def old_windows(key, x, d0, pred):
    root = Path('../vit_parallel2/private/REAL/pred')/key
    try:
        if pred is None:
            return [], 'missing'
        rec = score13.get(root/'seal.json', pred[key])
        if rec['key'] != key or rec['T'] != len(x['d']):
            raise ValueError('VP2 identity')
        data = (root/'views.pkl.gz').read_bytes()
        if hashlib.sha256(data).hexdigest() != rec['files']['views.pkl.gz']:
            raise ValueError('legacy views digest')
        views = OldViews(io.BytesIO(gzip.decompress(data))).load()
        grid = views['grids']['Bi', '0.1']
        detail = views['detail']['Bi', '0.1', 'K']['L4_LOCK2']
        return replay(x['d'], x['boxes'], d0, grid, detail), 'ok'
    except FileNotFoundError:
        return [], 'missing'
    except pickle.UnpicklingError:
        return [], 'unsupported'
    except (KeyError, ValueError):
        return [], 'mismatch'


def verify_duplicates(files, manifest, root, links, origin):
    pilot = {j:k for k, (folder, j) in links.items() if folder == 'night10'}
    real = {j:k for k, (folder, j) in links.items() if folder == 'night10u'}
    if len(pilot) != 46 or len(real) != 350 or set(real) != set(origin) or set(files) != set(links):
        raise ValueError('roster mismatch')
    dup = {j: v['pilot'] for j, v in origin.items() if v['pilot']}
    if len(dup) != 30 or len(set(dup.values())) != 30:
        raise ValueError('pilot count')
    for j, u in dup.items():
        k, h = real[j], pilot[u]
        if files[k]['meta'] != files[h]['meta']:
            raise ValueError('pilot decision mismatch')
        for folder, pins in [(score13.N/'blind', manifest['files']),
                             (root/'pred', {i:files[i]['sha'] for i in (k, h)})]:
            def load(i):
                return np.load(seal13.check(folder/f'{i}.npz', pins[i]), allow_pickle=False)
            with load(k) as a, load(h) as b:
                if set(a.files) != set(b.files) or any(not np.array_equal(a[v], b[v]) for v in a.files):
                    raise ValueError('pilot values differ')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cpu_sha')
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('enable assertions')
    os.umask(0o077)
    os.chdir(HERE)
    root, dest = HERE/'cpu', HERE/'marks'
    files, manifest = score13.preflight(root, args.cpu_sha)
    private = dest/'private'
    dest.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    import score12
    import events
    import marks13_core
    scripts = [Path(m.__file__) for m in (score12, events, marks13_core)] + [Path(__file__)]
    code = {v.name: seal13.sha(v) for v in scripts}
    opened = seal13.write(private/'opened.json', dict(at=time.time(), seal=args.cpu_sha, code=code))
    links = score13.get(score13.N/'links.json', manifest['links'])
    origin = score13.get(Path('../night10u/links.json'), score13.ORIGIN)
    verify_duplicates(files, manifest, root, links, origin)
    vp2 = Path('../vit_parallel2/out/REAL_pred.json')
    pred = score13.get(vp2, 'a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519')['files'] if vp2.exists() else None
    old_path = Path('../night12/sealed.json')
    old_lists = score13.get(old_path, 'd9a331ae0ffb57421a810a2a3fbbad2cba5b91e60fe2ea317e0533b91745dfef')['files'] if old_path.exists() else None
    report = Report()
    sources, seen = set(), set()
    path = private/'singletons.jsonl.gz'
    with gzip.open(path, 'xt', encoding='utf-8') as stream:
        for k, prior, y in score12.labels({k:v['meta'] for k, v in files.items()}):
            if k in seen:
                raise ValueError('duplicate file')
            seen.add(k)
            meta = files[k]['meta']
            x = seal13.load(score13.N/'blind'/f'{k}.npz', manifest['files'][k])
            plans, signals = select(x, meta)
            with np.load(seal13.check(root/'pred'/f'{k}.npz', files[k]['sha']), allow_pickle=False) as z:
                curves = {a:z[a] for a in ('M2', 'W2', 'PERM', 'C_LONG', 'C_JOINT')}
            d0, windows, status = [], [], 'not_applicable'
            if not prior['clean']:
                old = origin[links[k][1]]
                d0 = old['D']
                windows, status = old_windows(old['key'], x, d0, pred)
                sources.add(prior['source'])
            data = file_rows(y, x, curves, meta, plans, signals, d0, windows, stream, k)
            z = data['base']
            z['replay_'+status] = 1
            hist = prior['alarms']['M2']
            z['prior_equal'] = int(all(hist[k] == z[field] for k, field in
                [('short', 'covered_short'), ('long', 'covered_long'), ('empty', 'empty'),
                 ('points', 'alarms'), ('boxes', 'boxes'), ('normal', 'normal')]))
            if old_lists is not None:
                review, prev = meta['review'], old_lists[k]
                z['night12_checked'] = 1
                z['night12_equal'] = int(review['first'] == prev['first']['peak'] and all(
                    review['windows'][name]['starts'] == [a for a, _ in prev['arms'][name][:5]]
                    for name in WINDOWS))
            report.consume(prior, data)
            if len(seen) % 25 == 0:
                print('C2 checked', len(seen), flush=True)
    if (len(seen) != 366 or len(sources) != 23 or
            any(report.files[k] != n for k, n in dict(U350=350, CLEAN=16, OMIT30=320,
                                                      U279=279, OTHER71=71).items())):
        raise ValueError('incomplete C2 panels')
    if code != {v.name: seal13.sha(v) for v in scripts}:
        raise ValueError('score code changed')
    seal13.check(root/'sealed.json', args.cpu_sha)
    valid = report.export(dest)
    receipt = seal13.write(private/'receipt.json', dict(opening=opened, valid=valid,
                           events=seal13.sha(path), at=time.time(),
                           outputs={f.name: seal13.sha(f) for f in dest.iterdir() if f.is_file()}))
    print('C2', 'OK' if valid else 'CHECK PREFLIGHT', receipt, flush=True)
    if not valid:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
