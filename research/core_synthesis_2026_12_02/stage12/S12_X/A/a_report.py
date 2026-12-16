"""CPU only, seconds: rebuild every workstream-A table from a_events.csv (+ cache manifest if
present) -> a_tables.md, a_summary.json.  usage: python3 a_report.py"""
import csv
import json
import statistics as st
from pathlib import Path

ORDER = ['A0', 'W240_Srel', 'W240_S240',
         'C60_Srel', 'C60_SW4', 'C60_S60',
         'C15_S60', 'C15_Srel', 'C15_SW4', 'C15_ALN', 'C15_UNION',
         'C7.5_S60', 'C7.5_Srel', 'C7.5_SW4', 'C7.5_ALN',
         'C5_S60', 'C5_Srel', 'C5_SW4', 'C5_ALN',
         'C3_S60', 'C3_Srel', 'C3_SW4', 'C3_ALN']
FUS = [f'{f}/{h}' for f in ('F_B0+C15', 'F_B0+C5', 'F_B0+C3', 'F_B0+C60', 'F_B0+ALL') for h in ('mean', 'max')]
SHORT = {'TSBADU::496': '#496', 'TSBADU::387': '#387', 'TSBADU::797': '#797', 'TSBADU::806': '#806',
         'UCR2021::048': '#048', 'UCR2021::234': '#234', 'UCR2021::081': '#081', 'UCR2021::189': '#189',
         'UCR2021::001': '#001', 'TSBADU::419': '#419', 'TSBADU::780': '#780', 'UCR2021::134': '#134'}


def short(sid):
    return SHORT[sid[:sid.index('::')+5]]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load():
    rows = list(csv.DictReader(open('a_events.csv')))
    by = {}
    for r in rows:
        by.setdefault(r['id'], {})[r['arm']] = r
    return rows, by


def table(head, body):
    out = ['|'+'|'.join(head)+'|', '|'+'|'.join('---' if i == 0 else '---:' for i in range(len(head)))+'|']
    out += ['|'+'|'.join(str(c) for c in r)+'|' for r in body]
    return '\n'.join(out)


def f3(v):
    return '—' if v is None else f'{v:.3f}'


def summarize(by, ids, arms):
    res = {}
    for arm in arms:
        d = dict(n=0, unusable=0, rescued=[], lost=[], dvus=[], dauc=[], dpct=[], ath_miss=[], fp=[], tmax_over=0,
                 nat=0, nat_n=0, mx=0, top=0, gpu=0., cov=[], lp05=[])
        for sid in ids:
            b, r = by[sid].get('A0'), by[sid].get(arm)
            if r is None:
                continue
            if r.get('usable_ref') == '0':
                d['unusable'] += 1
                continue
            d['n'] += 1
            h0, h = int(b['hit']), int(r['hit'])
            if not h0 and h:
                d['rescued'].append(short(sid))
            if h0 and not h:
                d['lost'].append(short(sid))
            d['dvus'].append(float(r['VUS'])-float(b['VUS']))
            d['dauc'].append(float(r['AUC'])-float(b['AUC']))
            d['dpct'].append(float(r['pct'])-float(b['pct']))
            if not h0:
                d['ath_miss'].append(int(r['ath']))
            if num(r.get('tmax_fp_per10k')) is not None:
                d['fp'].append(float(r['tmax_fp_per10k']))
                d['tmax_over'] += int(r['tmax_event_over'])
            if r.get('nat_usable') == '1':
                d['nat_n'] += 1
                d['nat'] += int(r['nat_hit'])
            d['mx'] += int(r['max_hit'])
            d['top'] += int(r['top_hit'])
            d['gpu'] += num(r.get('gpu_seconds')) or 0.
            if num(r.get('coverage_test')) is not None:
                d['cov'].append(float(r['coverage_test']))
            if num(r.get('legal_test_p05')) is not None:
                d['lp05'].append(float(r['legal_test_p05']))
        res[arm] = d
    return res


def summary_table(res, nmiss_ids, nhit_ids):
    body = []
    for arm, d in res.items():
        if not d['n'] and not d['unusable']:
            continue
        body.append([arm, f"{d['n']}/{d['n']+d['unusable']}", ' '.join(d['rescued']) or '0',
                     ' '.join(d['lost']) or '0',
                     f"{st.mean(d['dvus']):+.4f}" if d['dvus'] else '—',
                     f"{sum(v > 1e-3 for v in d['dvus'])}/{sum(v < -1e-3 for v in d['dvus'])}",
                     f"{st.median(d['dpct']):+.2f}" if d['dpct'] else '—',
                     ' '.join(str(a) for a in d['ath_miss']) or '—',
                     f"{st.median(d['fp']):.1f}" if d['fp'] else '—', d['tmax_over'],
                     f"{d['nat']}/{d['nat_n']}", d['mx'], d['top'],
                     f"{min(d['lp05']):.2f}" if d['lp05'] else '—', f"{d['gpu']:.0f}"])
    return table(['臂', '可用', '救回（相對 A0）', '新增漏報', 'ΔVUS 平均', 'VUS 勝/負', 'Δ峰百分位 中位',
                  'A0 漏報件的告警到命中名次', '前綴最大門檻 誤報點/萬', '越前綴最大門檻件數',
                  '原生政策命中', 'max 池化命中', 'top10% 池化命中', '合法參考比例 p05 最小', 'GPU 秒'], body)


def per_series(by, ids, arms):
    body = []
    for sid in ids:
        row = [short(sid), by[sid]['A0']['layer'], by[sid]['A0']['P0'], by[sid]['A0']['cls'] or '—']
        for arm in arms:
            r = by[sid].get(arm)
            if r is None:
                row.append('·')
            elif r.get('usable_ref') == '0':
                row.append('不可用')
            else:
                row.append(f"{'**中**' if r['hit'] == '1' else '漏'} {r['ath']} / {float(r['pct']):.2f} / {float(r['VUS']):.3f}")
        body.append(row)
    return table(['ID', '層', 'P₀', '分類']+arms, body)


def trace(by, sid):
    body = []
    for arm in ['A0', 'C60_Srel', 'C15_Srel', 'C15_ALN', 'C7.5_Srel', 'C5_Srel', 'C3_Srel', 'F_B0+ALL/mean']:
        r = by[sid].get(arm)
        if r is None or r.get('usable_ref')=='0':
            continue
        body.append([arm, f"{float(r['pct']):.3f}", f"{float(r['best_event_win']):.4f}", f"{float(r['top_win']):.4f}",
                     r['rank_pre_nms'], r['ath'], r['budget'], r['false_alarms_in_budget'], r['hit'],
                     f"{r['max_ath']}/{r['max_hit']}", f"{r['top_ath']}/{r['top_hit']}",
                     r.get('usable_ref', '')])
    return table(['臂', 'point：事件峰百分位', 'pooling：最佳事件窗均值', '最高窗均值', 'rank：NMS 前名次',
                  'NMS 後告警到命中名次', 'budget', '預算內誤報', '命中', 'max 池化 名次/命中',
                  'top10% 池化 名次/命中', '參考可用'], body)


def usable(r):
    return r is not None and r.get('usable_ref') != '0'


def paired_delta(by, ids, pairs):
    """Each (arm, base) on the series where BOTH are usable; hit changes relative to base."""
    body = []
    for arm, base in pairs:
        rows = [(by[s][base], by[s][arm]) for s in ids if usable(by[s].get(base)) and usable(by[s].get(arm))]
        if not rows:
            continue
        same = sum(r.get('real') == b.get('real') and r.get('real') is not None for b, r in rows)
        resc = [short(r['id']) for b, r in rows if b['hit'] == '0' and r['hit'] == '1']
        lost = [short(r['id']) for b, r in rows if b['hit'] == '1' and r['hit'] == '0']
        dv = [float(r['VUS'])-float(b['VUS']) for b, r in rows]
        da = [float(r['AUC'])-float(b['AUC']) for b, r in rows]
        fa = (sum(int(r['false_alarms_in_budget']) for b, r in rows), sum(int(b['false_alarms_in_budget']) for b, r in rows),
              sum(int(r['budget']) for b, r in rows))
        body.append([f'{arm} − {base}', len(rows), same, ' '.join(resc) or '0', ' '.join(lost) or '0',
                     f'{st.mean(dv):+.4f}', f'{sum(v > 1e-3 for v in dv)}/{sum(v < -1e-3 for v in dv)}',
                     f'{st.mean(da):+.4f}', f'{fa[0]}/{fa[2]} vs {fa[1]}/{fa[2]}'])
    return table(['比較', '共同可評條數', '其中同一檔（別名）', '救回', '新增漏報', 'ΔVUS 平均', 'VUS 勝/負', 'ΔAP 平均',
                  '預算內完全落在正常段的告警（臂 vs 基準）'], body)


def stride_tables(by, ids):
    out = []
    for fam in ('W240', 'C60', 'C15', 'C7.5', 'C5', 'C3'):
        arms = [a for a in ORDER if a.startswith(fam+'_')] if fam != 'W240' else ['A0', 'W240_Srel', 'W240_S240']
        out.append(f'**{fam}**\n\n'+summary_table(summarize(by, ids, arms), None, None))
    return '\n\n'.join(out)


def main():
    rows, by = load()
    ids = [sid for sid in by if not sid.startswith('UCR2021::134')]
    order = ['漏', '補', '命中']
    ids.sort(key=lambda s: (order.index(by[s]['A0']['layer']), s))
    miss = [s for s in ids if by[s]['A0']['hit'] == '0']
    hit = [s for s in ids if by[s]['A0']['hit'] == '1']
    parts = ['# 工作線 A 表格（a_report.py 由 a_events.csv 重建）']
    a0 = [by[s]['A0'] for s in by]
    parts.append('## 重現檢查\n\n' + table(['ID', 'A0 vs S7 store 最大差', '顯式拼接 vs 官方（覆蓋點）', 'C15_S60_PER1 vs lab PER1 最大差', 'PER1 lab VUS', '重現 VUS'],
        [[short(r['id']), r['b0_store_err'], r['explicit_vs_official'],
          by[r['id']].get('C15_S60_PER1', {}).get('per1_lab_maxdiff', '—'),
          f3(num(by[r['id']].get('C15_S60_PER1', {}).get('per1_lab_VUS'))),
          f3(num(by[r['id']].get('C15_S60_PER1', {}).get('per1_replay_full_vus')))] for r in a0]))
    main_arms = ['A0', 'W240_Srel', 'C60_Srel', 'C15_Srel', 'C15_ALN', 'C15_UNION', 'C7.5_Srel', 'C5_Srel', 'C3_Srel']
    parts.append('## 主要比較：共同候選格 240／60、NMS 120、1% 預算（每格：命中 告警到命中名次 / 峰百分位 / VUS-PR）\n\n'
                 + per_series(by, ids, main_arms))
    parts.append('### 融合（A7）\n\n'+per_series(by, ids, ['A0']+FUS))
    parts.append('## 臂彙總（11 條；救回與新增漏報都相對 A0；不可用＝有測試查詢窗合法參考 < 3）\n\n'
                 + summary_table(summarize(by, ids, ORDER+FUS), miss, hit))
    parts.append('## 「W 改變、S 相同」：各 W 的 S_rel 臂直接減 W240_Srel（只用兩者都可評的序列）\n\n'
                 + paired_delta(by, ids, [(f'{w}_Srel', 'W240_Srel') for w in ('C60', 'C15', 'C7.5', 'C5', 'C3')]))
    parts.append('## 「W 固定、S 改變」：各步距減同 W 的 S60（W240 的 S60 = A0）\n\n'
                 + paired_delta(by, ids, [('W240_Srel', 'A0'), ('W240_S240', 'A0')]
                                + [(f'{w}_{x}', f'{w}_S60') for w in ('C60', 'C15', 'C7.5', 'C5', 'C3')
                                   for x in ('Srel', 'SW4', 'ALN', 'UNION') if x != 'UNION' or w == 'C15']))
    parts.append('## 相對 A0 的配對（只用兩者都可評的序列）\n\n'
                 + paired_delta(by, ids, [(a, 'A0') for a in ORDER[1:]+FUS]))
    parts.append('## 「W 固定、S 改變」（舊版彙總，相對 A0，僅供參考）\n\n'+stride_tables(by, ids))
    for sid in ids+[s for s in by if s.startswith('UCR2021::134')]:
        if short(sid) in ('#387', '#419', '#496', '#189', '#081', '#806', '#797', '#048', '#134'):
            parts.append(f'## 逐步追蹤 {short(sid)}（point → pooling → rank → NMS → budget）\n\n'+trace(by, sid))
    d134 = [s for s in by if s.startswith('UCR2021::134')]
    if d134:
        parts.append('## 診斷樣本 #134（不混入彙總）\n\n'+per_series(by, d134, main_arms))
    man = Path('manifest.jsonl')
    if man.exists():
        ms = [json.loads(line) for line in man.read_text().splitlines()]
        fam = {}
        for m in ms:
            f = fam.setdefault(m['family'], dict(n=0, sec=0., bytes=0, dtype=m['dtype']))
            f['n'] += m['n']
            f['sec'] += m['encode_seconds']
            f['bytes'] += m.get('bytes') or 0
        parts.append('## 編碼成本與快取\n\n'+table(['家族', '編碼窗數', '編碼秒（渲染+CLIP）', '窗/秒', '快取 dtype', '快取 GB'],
            [[k, v['n'], f"{v['sec']:.0f}", f"{v['n']/max(v['sec'], 1e-9):.1f}", v['dtype'], ('0（已刪）' if v['dtype'] == 'deleted' else f"{v['bytes']/2**30:.2f}")] for k, v in fam.items()]))
    Path('a_tables.md').write_text('\n\n'.join(parts)+'\n')
    js = {arm: {k: v for k, v in d.items()} for arm, d in summarize(by, ids, ORDER+FUS).items()}
    Path('a_summary.json').write_text(json.dumps(js, indent=1, ensure_ascii=False))
    print('ok', len(rows))


if __name__ == '__main__':
    main()
