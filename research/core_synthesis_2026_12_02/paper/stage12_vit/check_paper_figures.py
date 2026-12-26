"""Check the paper figures offline, optionally rebuilding the inputs from E1/E2/E5/E6."""
import argparse
import csv
import gzip
import hashlib
import re
import sys
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Trusted paper checkout, including under python -I.
from check_tables import DIGESTS, one, read, require
from check_appendices import CPU_DIGEST
from check_subgroups import encode
from paper_figures import draw, signed

HISTORY_SHA = 'ef73b909a63983e17f3c9e747e5121b291d1685bfc9c8980630d5085d8bdb86d'
INPUTS = ('scale_controls', 'alarm_controls', 'long_protection')


def scale_data(history):
    # E1 records these comparisons in percentage points, already rounded.
    raw = history.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HISTORY_SHA, 'Expected E1 HISTORY.md at dfbbcfea')
    lines = raw.decode().split('### 1. 封存 M2｜Evaluation 350檔')[1].split('\n\n')[1].splitlines()
    rows = {line.split('|')[1]: line.split('|')[2:6] for line in lines[2:]}
    out = []
    for panel, pos in [('U350', 0), ('U279', 2)]:
        for name, key in [('B0', 'B0'), ('等圖片 TTA', 'TTA'), ('多倍率等權', 'Equal'), ('長度切換 LEN', 'LEN')]:
            d, lo, hi = re.findall(r'[+-]\d+\.\d+', rows[name][pos+1])
            out.append(dict(panel=panel, reference=key, reference_vus=rows[name][pos],
                            m2_vus=rows['M2'][pos], delta_pp=d, low_pp=lo, high_pp=hi))
    return out


def alarm_data(cpu):
    decision, risks, events = read(cpu, CPU_DIGEST, ['decision.csv', 'risk.csv', 'event_summary.csv'])
    filters = dict(scope='U350', smooth='Bi', rule='fixed', source='ALL', alpha='0.1', merged='0')
    risk = {a: one(risks, method=a, **filters) for a in ('N0', 'M2')}
    rows = []
    for name, num, den in [('FP_SEGMENTS', 'FP', 'T'), ('FP_POINTS', 'outside', 'normal_points')]:
        r = one(decision, scope='U350', claim=name)
        require(r['smooth']=='Bi' and r['rule']=='fixed' and float(r['alpha'])==.1 and
                float(r['merged'])==0 and r['left_method']=='M2' and r['right_method']=='N0', name)
        require(risk['N0'][den] == risk['M2'][den], den)
        for arm, side in [('N0','right'), ('M2','left')]:
            val = int(risk[arm][num]) / int(risk[arm][den]) * (10000 if num == 'FP' else 1)
            require(abs(val - float(r[side])) < 1e-12, name)
        rows.append(dict(metric=name, denominator=risk['M2'][den], n0_count=risk['N0'][num],
                         m2_count=risk['M2'][num], n0_value=r['right'], m2_value=r['left'],
                         difference_unit=r['unit'], delta=r['delta'], low=r['lo'], high=r['hi']))
    # Bind Table III values to their scoring rules, including the TP convention.
    main = (HERE / 'MANUSCRIPT.md').read_text(encoding='utf-8')
    table = main.split('**表 III　')[1].split('\n\n')[1].splitlines()
    for claim, label in [('VUS_NONE', '未平滑 VUS-PR'),
                         ('AUTHOR_F1MAX_BI', 'Bi 作者程式版全相交 F1-max'),
                         ('F1_FIXED', 'Bi 固定 α 的作者程式版全相交 F1')]:
        r = one(decision, scope='U350', claim=claim)
        require(f"|{label}|{float(r['right']):.6f}|{float(r['left']):.6f}|" in table, claim)
    for width, field in [('short', 'C'), ('short', 'P'), ('one', 'P')]:
        r = one(events, width=width, **filters)
        require(f"／{int(r['N']):,}|{int(r['N0_'+field]):,}|{int(r['M2_'+field]):,}|" in main, field)
    for panel, claim in [('U350', 'VUS_NONE'), ('U350', 'AUTHOR_F1MAX_BI'),
                         ('U350', 'MATCH_F1MAX_BI'), ('U350', 'F1_FIXED'),
                         ('U279', 'AUTHOR_F1MAX_BI')]:
        r = one(decision, scope=panel, claim=claim)
        require(r['left_method'] == 'M2' and r['right_method'] == 'N0' and r['unit'] == 'pp', claim)
        delta, low, high = [signed(r[k]) for k in ('delta','lo','hi')]
        require(delta + '［' + low.lstrip('+') + ', ' + high.lstrip('+') + '］'
                in main.replace(' 個百分點［','［'), claim+' interval')
    peak_text = main.split('**單點保護的反例。**')[1].split('。兩個範圍')[0]
    for panel in ('U350', 'U279'):
        for rule in ('fixed','matched_points'):
            alpha = '0.1' if rule == 'fixed' else 'K'
            r = one(events, width='one', **dict(filters, scope=panel, rule=rule, alpha=alpha))
            sentence = f"{int(r['N0_P']):,} → {int(r['M2_P']):,} 件"
            scope = peak_text.split('改為逐檔等警報點數後')[int(rule == 'matched_points')]
            counts = scope.split('U279')
            require(len(counts) == 2 and sentence in counts[int(panel == 'U279')],
                    panel + ' ' + rule + ' one-point peak counts')
            status = one(decision, scope=panel, claim='ONE', metric='PN', rule=rule)
            require(status['status'] == 'INSUFFICIENT', panel+' one-point evidence')
    return rows


def protection_data(second):
    # Read the pre-existing paired safety counts and verify them against event identities.
    counts, = read(second, DIGESTS[1], ['stats/counts.csv'])
    rows = []
    with ZipFile(second) as z:
        report = z.read('README.md').decode()
        with z.open('alarm/events.csv.gz') as stream, gzip.open(stream, 'rt') as src:
            events = [r for r in csv.DictReader(src) if r['length_bin']=='long'
                      and r['split'] in ('CHECK2', 'SHIFT2')]
    for panel in ('CHECK2', 'SHIFT2'):
        c = one(counts, panel=panel)
        before, after = (int(c[a+'_long']) for a in ('DONLY_RAW', 'DONLY_LOCK2'))
        match = re.search(rf'{panel} (?:長命中 )?{before}→{after}（新增 (\d+)、失去 (\d+)）', report)
        require(match, panel+' safety line')
        gained, lost = map(int, match.groups())
        group = [r for r in events if r['split'] == panel]
        require(len(group) == int(c['long']) == len({(r['key'], r['eid']) for r in group}), panel)
        require(sum(r['A']=='0' and r['C_lock']=='1' for r in group) == gained and
                sum(r['A']=='1' and r['C_lock']=='0' for r in group) == lost and
                sum(int(r['A']) for r in group) == before and before+gained-lost == after, panel)
        rows.append(dict(panel=panel, long_events=c['long'], before=before, after=after,
                         gained=gained, lost=lost))
    return rows


def local(name):
    with (HERE / 'tables' / (name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify_tables(scales, alarms, positions):
    main = (HERE / 'MANUSCRIPT.md').read_text(encoding='utf-8')
    for row in scales:
        if row['panel'] == 'U350':
            other = one(scales, panel='U279', reference=row['reference'])
            ci = f"{row['delta_pp']}［{row['low_pp'].lstrip('+')}, {row['high_pp'].lstrip('+')}］"
            require(f"|{row['reference_vus']}|{other['reference_vus']}|{ci}|" in main, row)
            require(f"|{row['m2_vus']}|{other['m2_vus']}|參考|" in main, 'M2')
    for row in alarms:
        vals = [float(row[a+'_value']) for a in ('n0','m2')]
        pair = '|'.join(f'{v:.6f}' if row['metric']=='FP_SEGMENTS' else f'{v:.4%}' for v in vals)
        require('|'+pair+'|' in main, row)
    for arm in ('DONLY_RAW', 'L4_RAW', 'DONLY_LOCK2', 'L4_LOCK2'):
        r = one(positions, panel='U350', arm=arm)
        cells = '|'.join(f'{int(r[k]):,}' for k in
                         ('short_hits', 'single_hits', 'long_hits', 'normal_peaks', 'repeat_peaks'))
        require('|'+cells+'|' in main, arm)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sealed', type=Path, nargs=3, metavar=('HISTORY', 'CPU_ZIP', 'SECOND_ZIP'))
    parser.add_argument('--output', type=Path, help='Write to a NEW directory instead of checking')
    args = parser.parse_args()
    if args.sealed:
        h, c, s = args.sealed
        data = [scale_data(h), alarm_data(c), protection_data(s)]
    else:
        data = [local(n) for n in INPUTS]
    files = {f'tables/{n}.csv': encode(rows) for n, rows in zip(INPUTS, data)}
    positions, sources = local('localization'), local('u279_sources')
    if not args.output:
        verify_tables(data[0], data[1], positions)
    for name, svg in draw(*data, positions, sources).items():
        files['figures/'+name+'.svg'] = svg
    if args.output:
        args.output.mkdir()
    else:
        main = (HERE / 'MANUSCRIPT.md').read_text(encoding='utf-8')
        for name in files:
            if name.endswith('.svg'):
                require(main.count(']('+name+')') == 1, name+' missing or repeated')
        require('唯一警報為 [1,8)，主峰在 2，附加峰在 4' in main and
                '僅把附加峰由 4 移到 5，M 由 1 升至 2' in main, 'Check Figure 1 against §V-I')
    for name, content in files.items():
        if args.output:
            dest = args.output / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(content.encode())
        else:
            require((HERE / name).read_bytes() == content.encode(), name+' differs from export')
        print(name, 'OK')
