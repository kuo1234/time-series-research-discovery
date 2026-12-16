"""Render the report tables from saved results, using only Python's stdlib."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
B, P = 'FIX240', 'FIX240-PREF'


def macro(rows, value):
    groups = defaultdict(list)
    for r in rows:
        if r['hits']:
            groups[r['group']].append(value(r))
    return mean(map(mean, groups.values()))


def recall(r):
    return r['hits'].count('1')/len(r['hits'])


def table(header, lines):
    return '\n'.join([header, '|'+'---|'*(header.count('|')-1), *lines])


def render():
    ci = json.loads((HERE/'bootstrap.json').read_text())
    with (HERE/'series.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 559*8
    sections = []
    for scope, title in [('main', '排除 E 來源組'), ('all', '全部')]:
        systems = defaultdict(list)
        for r in data:
            if scope == 'all' or r['E'] == '0':
                systems[r['system']].append(r)
        b = systems[B]
        valid = [r for r in b if r['hits']]
        n = sum(len(r['hits']) for r in b)
        sections.append(f"### {title}\n\n{len(b)} 條／{len(set(r['group'] for r in b))} 組；"
                        f"有事件 {len(valid)} 條／{len(set(r['group'] for r in valid))} 組，"
                        f"共 {n:,} 件。入選 {sum(int(r['k']) for r in b):,} 窗，"
                        f"正常 {sum(int(r['normal']) for r in b):,} 點。")
        effects, burden, availability = [], [], []
        for name, rows in systems.items():
            base = P if 'PREF' in name else B
            ref = {r['id']: r for r in systems[base]}
            assert len(rows) == len(ref) == len(b)
            def total(key):
                return sum(int(r[key]) for r in rows)
            def metric(key):
                if any(not r[key] and r['hits'] for r in rows):
                    return '—'
                return f"{macro(rows, lambda r: float(r[key])):.4f}"
            burden.append(f"|{name}|{metric('AUC-PR')}|{metric('VUS-PR')}|"
                          f"{total('false_windows'):,} ({total('false_windows')/total('k'):.2%})|"
                          f"{total('fp'):,} ({total('fp')/total('normal'):.4%})|"
                          f"{total('runs'):,}|{total('fp')/total('runs'):.2f}|"
                          f"{1000*total('enc')/total('T'):.2f}|")
            if name == base:
                continue
            counts = Counter()
            gain, loss = set(), set()
            for r in rows:
                old = ref[r['id']]
                assert r['k'] == old['k'] and r['group'] == old['group']
                if r['missing'] != 'ok':
                    assert all(r[k] == old[k] for k in ('hits', 'fp', 'false_windows', 'runs'))
                for a, f, s in zip(old['hits'], r['hits'], r['second'], strict=True):
                    counts[a+f] += 1
                    if a+f == '01':
                        gain.add(r['group'])
                        counts['second'] += int(s)
                    if a+f == '10':
                        loss.add(r['group'])
            assert sum(counts[k] for k in ('11','01','10','00')) == n
            estimate, lo, hi = ci[scope+'/'+name]
            before, after = macro(systems[base], recall), macro(rows, recall)
            assert abs(after-before-estimate) < 1e-12 and lo <= hi
            if scope == 'main' and name == 'PERk/mean':
                label = 'FUSE_GAIN' if lo > 0 else 'FUSE_LOSS' if hi < 0 else 'FUSE_NO_GAIN'
                sections.append(f"主判讀：**{label}**。")
            effects.append(f"|{name}|{before:.3%} → {after:.3%}|{estimate*100:+.3f} "
                           f"[{lo*100:+.3f}, {hi*100:+.3f}]|{counts['11']}|"
                           f"{counts['01']}/{len(gain)}|{counts['second']}+{counts['01']-counts['second']}|"
                           f"{counts['10']}/{len(loss)}|{counts['00']}|")
            if name.endswith('/mean'):
                c = Counter(r['missing'] for r in rows)
                paired = [r for r in rows if r['missing'] == 'ok']
                delta = macro(paired, lambda r: recall(r)-recall(ref[r['id']]))
                availability.append(f"|{name}|{c['ok']}|{c['absent']}|{c['empty']}|"
                                    f"{c['base_empty']}|{delta*100:+.3f}|")
        sections.extend([
            table('|融合|基準 → 召回|Δ pp [95% CI]|保留|救回件/組|單支中+融合才中|流失件/組|仍漏|', effects),
            table('|系統|AP|VUS-PR|全正常窗|正常超 p99 點|段數|點/段|編碼/千點|', burden),
            table('|融合|可配對|無第二臂檔|第二臂空|僅基準空|可配對 Δ pp|', availability)])
    return '\n\n'.join(sections)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--write', action='store_true')
    args = parser.parse_args()
    text = render()
    path = HERE/'REPORT.md'
    if args.write:
        head, _, tail = path.read_text().split('<!-- tables -->')
        path.write_text(head+'<!-- tables -->\n\n'+text+'\n\n<!-- tables -->'+tail)
    elif args.check:
        if text != path.read_text().split('<!-- tables -->')[1].strip() or '—' in text:
            raise SystemExit('tables differ or metrics incomplete')
        print('OK: both strata, 12 contrasts and 16 burden rows')
    else:
        print(text)
