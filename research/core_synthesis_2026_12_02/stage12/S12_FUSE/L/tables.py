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


def supplement():
    s = json.loads((HERE/'supplement.json').read_text())
    coverage = []
    for scope, name in [('main', '排除 E 來源組'), ('all', '全部')]:
        c = s['coverage'][scope]
        n, k = c['events'], c['covered']
        coverage.append(f"|{name}|{k:,}/{n:,}|{k/n:.3%}|{n-k}|{c['affected']}|{c['lost']}|")
    intervals = []
    for key, name, scale in [('covered', '排除 E，僅可覆蓋事件：召回（pp）', 100),
                             ('minus_two', '全部僅移除 #797、#806 來源組：召回（pp）', 100),
                             ('AUC-PR', '排除 E：AP', 1), ('VUS-PR', '排除 E：VUS-PR', 1)]:
        d, lo, hi = (format(v*scale, '+.3f' if scale == 100 else '+.5f')
                     for v in s['intervals'][key])
        intervals.append(f'|{name}|{d}|[{lo}, {hi}]|')
    retention = []
    for key, name in [('11', '兩支都中'), ('00', '兩支都漏'), ('10', '只有 B0 中'), ('01', '只有 PERk 中')]:
        r = s['retention'][key]
        retention.append(f"|{name}|{r['n']:,}|{r['mean']:,}|{r['maximum']:,}|")
    top = s['largest']
    num, family = top['id'].split('::')[1].split('_')[:2]
    single, multi = s['strata']['single'], s['strata']['multi']
    pos, neg, flat = s['groups']
    return [
        '## 審查後補充（探索）',
        '以下比較 B0＋PERk 與 B0，以平均融合為主。沿用主表的配對來源組 bootstrap，'
        '未做多重比較調整；預登記主表與 **FUSE_NO_GAIN** 判讀不變。',
        '### 可覆蓋率與事後敏感度',
        '可覆蓋指事件與任一完整候選窗相交，不限入選窗。候選從 train_end 每 60 點起算，'
        '最後完整窗可能早於全序列切齊的右界結束，所以完全無法覆蓋與前述延伸至右界外是不同統計。'
        '僅可覆蓋分析保留原選窗與額度，重算各序列召回分母，排除分母為零者。',
        table('|範圍|可覆蓋件/總件|事件可覆蓋率|不可覆蓋件|受影響序列|失去全部事件序列|', coverage),
        table('|事後比較|配對差|95% CI|', intervals),
        '只移除 #797、#806 所在組時仍保留其餘 E 組，全體的正差轉負，顯示估計對來源組構成敏感。'
        'AP、VUS-PR 的改善反映點分數排序與範圍品質，不能據此推定固定額度下能多找事件。',
        '### 排除 E 後的獨有命中與集中度',
        'PERk 缺支時以 B0 回退，計入兩支都中或都漏。取大仍須重新排序與抑制，兩支都中的事件也可能流失。',
        table('|單支狀態|事件數|平均融合命中|取大融合命中|', retention),
        f"平均融合下，{pos} 組召回增加、{neg} 組減少、{flat} 組持平。"
        f"{family} #{num} 一條（{top['events']} 件）占救回 {top['gain']}/{single['gain']+multi['gain']}、"
        f"流失 {top['loss']}/{single['loss']+multi['loss']}。"
        f"單事件 {single['n']} 條救回 {single['gain']}、流失 {single['loss']}；"
        f"多事件 {multi['n']} 條救回 {multi['gain']}、流失 {multi['loss']}。"]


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
    return '\n\n'.join(sections + supplement())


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
        print('OK: both strata, 12 contrasts, 16 burden rows and exploratory supplement')
    else:
        print(text)
