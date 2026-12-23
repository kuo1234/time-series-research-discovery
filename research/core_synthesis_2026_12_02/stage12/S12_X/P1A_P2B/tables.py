"""Validate candidate ranks, paired hashes, completeness; render descriptive tables."""
import argparse
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'out'
B0 = 'L12patch'
L = ['3', '6', '9', '12']
ARMS = [B0, 'max', 'L12col'] + [f'L{l}{r}' for l in L[:-1] for r in ['patch', 'col']]
WIDTHS = (1, 4, 16, 64)
PLACES = ('center', 'border', 'edge')
MODES = ('full', 'frozen', 'F1', 'prefix', 'wide', 'match', 'wide_match', 'gap')


def ties(r, arm):
    v = r['arms'][arm]
    scores = v['values']
    assert len(scores) == 100 and v['valid'] == [True]*100 and all(map(math.isfinite, scores))
    top = max(scores)
    starts = [2400+60*i for i, x in enumerate(scores) if x == top]
    hits = [int(s < r['b'] and s+240 > r['a']) for s in starts]
    assert starts[0] == v['top'] and hits[0] == v['target']
    return int(len(starts) > 1), hits[0], hits[-1], min(hits), max(hits), st.mean(hits)


def review6(old):
    d = {}
    signature = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in
                 [('runner', ROOT/'review6.py'), ('previous', OUT/'manifest.json')]}
    signature['weights'] = json.loads((OUT/'manifest.json').read_text())['weights']
    diff = []
    for s in range(6):
        for mode in MODES:
            obj = json.loads((ROOT/f'r6/{s}_{mode}.json').read_text())
            assert obj['signature'] == signature
            short = mode in MODES[:2]
            orig = 'full' if short else 'F1'
            names = [n for seed, m, n in old if seed == s and m == orig]
            assert [r['name'] for r in obj['rows']] == names
            for r in obj['rows']:
                n = r['name']
                d[s, mode, n] = r
                ref = old[s, orig, n]
                assert (r['a'], r['b']) == (ref['a'], ref['b'])
                assert r['event'] == (ref['event'] and mode not in MODES[5:])
                assert set(r['arms']) == set(ref['arms'])
                for arm, z in r['arms'].items():
                    ties(r, arm)
                    if mode in ('full', 'F1', 'prefix'):
                        prev = old[s, mode, n]['arms'][arm]
                        diff.append(max(abs(x-y) for x, y in zip(prev['values'], z['values'])))
                        assert z['target'] == prev['target']
                if mode == 'frozen' and r['event']:
                    assert r['away_changed'] == r['away_delta'] == 0
                if short:
                    for z in r['pair']['layers'].values():
                        col = z['col']
                        if not any(col):
                            assert z['width'] == 0 and z['peak'] is None
                            continue
                        i = col.index(max(col))
                        low = max([j for j in range(i) if col[j] < col[i]/2], default=-1)
                        high = min([j for j in range(i+1, 15) if col[j] < col[i]/2], default=15)
                        assert z['width'] == high-low-1 and z['peak'] == i
                if mode in ('match', 'wide_match', 'gap'):
                    ref = d[s, 'wide' if mode == 'wide_match' else 'prefix', n]
                    assert r['input_sha'] == d[s, 'prefix', 'clean']['input_sha']
                    assert r['source_sha'] == ref['input_sha']
                    if mode == 'gap':
                        assert r['clip']['gaps'] == ref['clip']['center']
                        assert r['clip']['gaps_all'] == ref['clip']['unique']
                    else:
                        assert r['clip']['sign'] == ref['clip']['sign']
                else:
                    assert r['input_sha'] == d[s, orig, n]['input_sha']
    assert max(diff) < 1e-6
    lines = ['## 第六次 §3.2：同機重算', '',
             f'原三畫法對前次逐候選最大絕對差 {max(diff):.3g}，取早目標入選逐列一致。'
             '下表 N/SHA 為列數與不同輸入數，逐列與去重統計相同；正常列報目標誤選。']

    def header(fields):
        lines.extend(['', '|'+fields+'|', '|'+'---|'*(fields.count('|')+1)])

    def row(*args):
        lines.append('|'+'|'.join(map(str, args))+'|')

    header('畫法|條件|臂|N/SHA|並列|早|晚|最不利|最有利|均勻期望|點 AP|超點|段|正常 %')
    names = ['clean', 'shift', 'double', 'jump', 'drift']
    for mode in MODES:
        short = mode in MODES[:2]
        for n in (['event', 'clean', 'roll', 'thick', 'noaa'] if short else names):
            g = [r for (_, m, k), r in d.items() if m == mode and
                 (r['event'] if n == 'event' else k == n)]
            count = len({r['input_sha'] for r in g})
            assert count == len(g) == (72 if n == 'event' else 6)
            for arm in ARMS if short else [B0]:
                z = [r['arms'][arm] for r in g]
                vals = [sum(x) for x in zip(*(ties(r, arm) for r in g))]
                fp = sum(x['fp'] for x in z)
                row(mode, n, arm, f'{len(g)}/{count}', *vals[:-1], f'{vals[-1]:.3f}',
                    f"{st.mean(x['ap'] for x in z):.4f}" if g[0]['event'] else '—',
                    fp, sum(x['runs'] for x in z), f"{100*fp/sum(x['normal'] for x in z):.2f}")
    lines.extend(['', '### 配對半高寬（欄）；差為 L12 減 L3，末欄為重擬合差減固定差'])
    header('寬|N|重擬合 L3|L12|差|固定 L3|L12|差|差的改變')
    for w in (*WIDTHS, 'all', '事後：固定未超界'):
        values = []
        for mode in MODES[:2]:
            g = [r for (s, m, n), r in d.items() if m == mode and r['event']
                 and (w == 'all' or w == r['b']-r['a'] or
                      (w == '事後：固定未超界' and not d[s, 'frozen', n]['clip']['unique']))]
            a, b = [st.mean(r['pair']['layers'][l]['width'] for r in g) for l in ('3', '12')]
            values.extend((a, b, b-a))
        row(w, len(g), *(f'{x:.3f}' for x in values+[values[2]-values[5]]))
    for mode in MODES[:2]:
        g = [r for (_, m, _), r in d.items() if m == mode and r['event']]
        lines.extend(['', f"{mode}：未交集圖有像素改變 {sum(r['away_changed'] > 0 for r in g)}/72，"
                      f"未交集圖讀出最大絕對差 {max(r['away_delta'] for r in g):.6g}；"
                      f"中心圖超界 {sum(r['clip']['center'] for r in g)} 點。"])
    lines.extend(['', '### 超界取樣；每條件 6 條，中心分母 1440，唯一分母 51480，含重疊分母 201600'])
    header('畫法|條件|中心超界|全段唯一超界|含重疊超界|中心斷線|全段唯一斷線')
    for mode in MODES[2:]:
        for n in names:
            row(mode, n, *(sum(d[s, mode, n]['clip'][k] for s in range(6))
                           for k in ('center', 'unique', 'total', 'gaps', 'gaps_all')))
    lines.extend(['', f"後續共 {len(d)} 次，計分合計 {sum(r['seconds'] for r in d.values()):.1f} s，"
                  f"GPU allocated 峰值 {max(r['peak'] for r in d.values())/2**30:.2f} GiB。"])
    return '\n'.join(lines)+'\n'


def read():
    data = {}
    digest = hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest()
    for seed in range(6):
        for mode in ('full', 'F1', 'prefix'):
            d = json.loads((OUT/f'{seed}_{mode}.json').read_text())
            assert d['manifest'] == digest
            names = (['clean', *[f'{p}{w}' for w in WIDTHS for p in PLACES], 'roll', 'thick', 'noaa']
                     if mode == 'full' else ['clean', 'shift', 'double', 'jump', 'drift'])
            assert [r['name'] for r in d['rows']] == names
            base = d['rows'][0]['pairs']
            for r in d['rows']:
                assert [v['start'] for v in r['pairs']] == list(range(5220, 5581, 60))
                for pair, clean in zip(r['pairs'], base):
                    assert (pair['sha'] == clean['sha']) == (pair['changed'] == 0)
                    for l in L:
                        z = pair['layers'][l]
                        col = z['col']
                        assert len(col) == 15
                        if not pair['changed']:
                            assert not any(col) and z['peak'] is None and z['width'] == 0
                        if any(col):
                            assert z['peak'] == col.index(max(col))
                            half = [i for i, c in enumerate(col) if c >= max(col)/2]
                            near = {z['peak']}
                            for _ in range(15):
                                near.update(i for i in half if i-1 in near or i+1 in near)
                            assert z['width'] == len(near)
                assert set(r['arms']) == set(ARMS if mode == 'full' else [B0])
                for v in r['arms'].values():
                    assert len(v['values']) == 100
                    order = sorted(range(100), key=lambda i: -v['values'][i])
                    keep = []
                    for i in order:
                        if i-1 not in keep and i+1 not in keep:
                            keep.append(i)
                    assert v['nms'] == keep and v['top'] == 2400+60*keep[0]
                    assert v['center_raw'] == order.index(50)+1
                    assert v['center_nms'] == (keep.index(50)+1 if 50 in keep else None)
                    first = next(j+1 for j, i in enumerate(keep)
                                 if 2400+60*i < r['b'] and 2640+60*i > r['a'])
                    assert v['rank'] == first and v['target'] == (first == 1)
                data[seed, mode, r['name']] = r
    return data


def build(data):
    lines = ['# 合成配對結果（tables.py）', '']

    def header(text, fields):
        lines.extend(['', '## '+text, '', '|'+fields+'|', '|'+'---|'*(fields.count('|')+1)])

    def row(*args):
        lines.append('|'+'|'.join(map(str, args))+'|')

    def burden(group):
        return (sum(z['fp'] for z in group), sum(z['runs'] for z in group),
                f"{100*sum(z['fp'] for z in group)/sum(z['normal'] for z in group):.2f}")

    full = [r for (_, m, _), r in data.items() if m == 'full']
    events = [r for r in full if r['event']]
    header('P1a：各寬度命中 /18；72 次各一名', '臂|1|4|16|64|中|救|失|純正常窗|AP|正常超點|段|%')
    for arm in ARMS:
        hits = [r['arms'][arm]['target'] for r in events]
        diff = [h-r['arms'][B0]['target'] for h, r in zip(hits, events)]
        g = [r['arms'][arm] for r in events]
        row(arm, *(sum(h for h, r in zip(hits, events) if r['b']-r['a'] == w) for w in WIDTHS),
            sum(hits), diff.count(1), diff.count(-1), 72-sum(hits),
            f"{st.mean(z['ap'] for z in g):.4f}", *burden(g))
    header('P1a：事後追查新增命中，依底圖列件數', '臂|0|1|2|3|4|5|救回且 max 漏')
    for arm in ARMS:
        gains = [s for (s, m, _), r in data.items() if m == 'full' and r['event']
                 and r['arms'][arm]['target'] > r['arms'][B0]['target']]
        row(arm, *(gains.count(i) for i in range(6)),
            sum(r['arms'][arm]['target'] and not r['arms'][B0]['target']
                and not r['arms']['max']['target'] for r in events))
    header('P1a：正常目標入選 /6；24 次均為正常窗', '臂|原|平移|粗線|關 AA|平均前綴 p99|平均測試 p99|超點|段|%')
    for arm in ARMS:
        g = [r['arms'][arm] for r in full if not r['event']]
        row(arm, *(sum(r['arms'][arm]['target'] for r in full if r['name'] == n)
                   for n in ('clean', 'roll', 'thick', 'noaa')),
            *(f"{st.mean(z[key] for z in g):.5f}" for key in ('p99', 'tail')), *burden(g))
    header('P1a：中心圖，分位置平均半高寬（欄）與峰落入注入欄次數 /6',
           '位置|寬|L3|L6|L9|L12')
    for p in PLACES:
        for w in WIDTHS:
            cells = []
            for l in L:
                widths, ok = [], 0
                for seed in range(6):
                    r = data[seed, 'full', p+str(w)]
                    z = r['pairs'][3]['layers'][l]
                    widths.append(z['width'])
                    if z['peak'] is not None:
                        ok += (r['a']-5400)//16 <= z['peak'] <= (r['b']-5401)//16
                cells.append(f'{st.mean(widths):.2f} / {ok}')
            row(p, w, *cells)
    header('P2b：中心圖與六張鄰圖；距離為中心圖平均單位 token L2',
           '畫法|條件|中心同圖 /6|鄰圖改變 /36|平均異像素|L3|L6|L9|L12|中心原排名中位|中心入選|交集入選 /6|純正常窗|AP|正常超點|段|%')
    for mode in ('F1', 'prefix'):
        for name in ('clean', 'shift', 'double', 'jump', 'drift'):
            rr = [data[s, mode, name] for s in range(6)]
            centers = [r['pairs'][3] for r in rr]
            g = [r['arms'][B0] for r in rr]
            hits = sum(z['target'] for z in g)
            row(mode, name, sum(not c['changed'] for c in centers),
                sum(c['changed'] > 0 for r in rr for c in r['pairs'] if c['start'] != 5400),
                f"{st.mean(c['changed'] for c in centers):.1f}",
                *(f"{st.mean(st.mean(c['layers'][l]['col']) for c in centers):.5g}" for l in L),
                st.median(z['center_raw'] for z in g), sum(z['top'] == 5400 for z in g),
                hits, 6-hits if rr[0]['event'] else 6,
                f"{st.mean(z['ap'] for z in g):.4f}" if rr[0]['event'] else '—', *burden(g))
    rows = list(data.values())
    lines.extend(['', f"共 {len(rows)} 次，計分流程合計 {sum(r['seconds'] for r in rows):.1f} s，"
                  f"GPU allocated 峰值 {max(r['peak'] for r in rows)/2**30:.2f} GiB，"
                  f"RSS 峰值 {max(r['rss_kib'] for r in rows)/2**20:.2f} GiB。"])
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    output = ROOT/'TABLES.md'
    data = read()
    result = build(data)+'\n'+review6(data)
    if args.check:
        assert result == output.read_text()
        print('OK')
    else:
        output.write_text(result)
