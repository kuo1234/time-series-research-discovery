"""CPU only, seconds: rebuild every workstream-B table from b_events.csv + b_stats.json (+ ../A/a_events.csv
for the A0 baseline) -> b_tables.md, b_summary.json.  usage: python3 b_report.py"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'A'))
from a_report import short, table   # noqa: E402

ARMS = (['B0', 'SAMEPOS', 'SAMECOL', 'PH05', 'PH10', 'PH20', 'PH30', 'OVL', 'RANDM0', 'RANDM1', 'RANDM2', 'RANDO',
         'SHUF0', 'SHUF1', 'UNM0', 'B0+OM-FIX/mean', 'B0+OM-FIX/max', 'B0+ORD-FIX/mean', 'B0+ORD-FIX/max', 'SOFT0', 'SOFT0.25', 'SOFT0.5', 'SOFT1', 'SOFT2', 'SOFT4', 'B0+PH10/mean', 'B0+PH10/resid',
         'ORD-COLX30', 'ORD-IND', 'ORD-FIX', 'ORD-SHIFT', 'ORD-DTW', 'ORD-PERM',
         'OM-COLX30', 'OM-IND', 'OM-FIX', 'OM-SHIFT', 'OM-DTW', 'OM-PERM'])
REPS = ('W240','C15','W240-L6','C15-L6','W240-L12h')
LAYERS = ['漏', '補', '命中']


def load():
    by = {}
    for r in csv.DictReader(open('b_events.csv')):
        by.setdefault(r['id'], {}).setdefault(r['rep'], {})[r['arm']] = r
    return by


def summ(by, ids, rep, base_rep, base_arm='B0'):
    body, js = [], {}
    for arm in ARMS:
        rows = [(by[s][base_rep][base_arm], by[s][rep][arm]) for s in ids if rep in by[s] and arm in by[s][rep]]
        if not rows:
            continue
        resc = [short(r['id']) for b, r in rows if b['hit'] == '0' and r['hit'] == '1']
        lost = [short(r['id']) for b, r in rows if b['hit'] == '1' and r['hit'] == '0']
        dv = [float(r['VUS'])-float(b['VUS']) for b, r in rows]
        dp = [float(r['pct'])-float(b['pct']) for b, r in rows]
        ath = [r['ath'] for b, r in rows if b['hit'] == '0']
        fp = [float(r['tmax_fp_per10k']) for b, r in rows if r.get('tmax_fp_per10k')]
        hits = sum(int(r['hit']) for b, r in rows)
        fb = sum(int(r['fallback'] or 0) for b, r in rows)
        emp = [float(r['empty_patch']) for b, r in rows if r.get('empty_patch')]
        vp = [float(r['valid_p05']) for b, r in rows if r.get('valid_p05')]
        js[arm] = dict(n=len(rows), hits=hits, rescued=resc, lost=lost, dvus=dv, dpct=dp)
        body.append([arm, len(rows), hits, ' '.join(resc) or '0', ' '.join(lost) or '0', f'{st.mean(dv):+.4f}',
                     f'{sum(v > 1e-3 for v in dv)}/{sum(v < -1e-3 for v in dv)}', f'{st.median(dp):+.2f}',
                     ' '.join(ath) or '—', f'{st.median(fp):.1f}' if fp else '—',
                     sum(int(r['max_hit']) for b, r in rows), sum(int(r['nat_hit']) for b, r in rows if r.get('nat_hit')),
                     f'{max(emp):.3f}' if emp else '—', f'{min(vp):.3f}' if vp else '—', fb])
    head = ['臂', '條', '命中', f'救回（相對 {base_rep} {base_arm}）', '新增漏報', 'ΔVUS 平均', 'VUS 勝/負', 'Δ峰百分位 中位',
            '基準漏報件的告警到命中名次', '前綴最大門檻 誤報點/萬', 'max 池化命中', '原生政策命中',
            '測試查詢 patch 空集合率（最大）', '有效參考窗比例 p05（最小）', '回退 B0 次數']
    return table(head, body), js


def grid(by, ids, rep, arms):
    body = []
    for s in ids:
        if rep not in by[s]:
            continue
        r0 = by[s][rep]['B0']
        row = [short(s), r0['layer'], r0['P0']]
        for a in arms:
            r = by[s][rep].get(a)
            row.append('·' if r is None else f"{'**中**' if r['hit'] == '1' else '漏'} {r['ath']} / {float(r['pct']):.2f} / {float(r['VUS']):.3f}")
        body.append(row)
    return table(['ID', '層', 'P₀']+arms, body)


def paired(by, ids, rep, a, controls):
    body = []
    for s in ids:
        if rep not in by[s]:
            continue
        x = by[s][rep]
        row = [short(s), x['B0']['P0'], f"{float(x[a]['pct']):.2f}"]
        for c in controls:
            cs = [x[k] for k in c.split('|')]
            mp = st.mean(float(r['pct']) for r in cs)
            mv = st.mean(float(r['VUS']) for r in cs)
            row += [f'{mp:.2f}', f"{float(x[a]['VUS'])-mv:+.4f}"]
        body.append(row)
    head = ['ID', 'P₀', f'{a} 峰百分位']
    for c in controls:
        head += [f'{c} 峰百分位（平均）', f'{a} − {c} ΔVUS']
    return table(head, body)


def hist_table(stats, rep):
    body = []
    for k, v in stats.items():
        sid, r = k.split('|')
        if r != rep:
            continue
        h = v['hist_ph10_test']
        tot = max(1, sum(h))
        nz = [i for i, c in enumerate(h) if c]
        body.append([short(sid), v['P0'], v['W'], v['S'], f'{h[0]/tot:.4f}',
                     f'{min(nz) if nz else 0}–{max(nz) if nz else 0}',
                     ' '.join(f'{i}:{c/tot:.3f}' for i, c in enumerate(h) if c),
                     f"{v['empty_patch'].get('PH10') or 0:.4f}", v['fallback'].get('PH10', 0),
                     f"{v['empty_patch'].get('SHUF0') or 0:.4f}", f"{v['seconds']:.0f}"])
    return table(['ID', 'P₀', 'W', 'S', '（查詢欄×合法參考窗）零合法欄比例', '合法欄數範圍', 'PH10 合法欄數直方圖（比例）',
                  'PH10 查詢 patch 空集合率', 'PH10 回退 B0 次數', 'SHUF0 空集合率', 'GPU 秒'], body)


def ordered_table(by, ids, rep):
    body = []
    for s in ids:
        if rep not in by[s]:
            continue
        x = by[s][rep]
        row = [short(s), x['B0']['P0']]
        for a in ('ORD-IND', 'ORD-FIX', 'ORD-SHIFT', 'ORD-DTW', 'ORD-PERM', 'OM-IND', 'OM-FIX', 'OM-SHIFT', 'OM-DTW', 'OM-PERM'):
            r = x[a]
            row.append(f"{float(r['ord_resid_event']):.4f} / {float(r['ord_resid_normal_p99']):.4f} / "
                       f"{float(r['ord_warp_event']):.1f} / {float(r['ord_warp_normal_mean']):.2f}")
        body.append(row)
    return table(['ID', 'P₀']+[f'{a}：事件窗最佳殘差 / 正常窗 p99 / 事件窗變形 / 正常窗平均變形'
                              for a in ('IND', 'FIX', 'SHIFT', 'DTW', 'PERM', 'OM-IND', 'OM-FIX', 'OM-SHIFT', 'OM-DTW', 'OM-PERM')], body)


def trace(by, sid, rep):
    body = []
    for a in ('B0', 'PH10', 'RANDM0', 'SHUF0', 'SOFT1', 'SAMECOL', 'ORD-IND', 'ORD-FIX', 'ORD-SHIFT', 'ORD-DTW',
              'OM-IND', 'OM-FIX', 'B0+PH10/resid'):
        r = by[sid][rep].get(a)
        if r is None:
            continue
        body.append([a, f"{float(r['pct']):.3f}", f"{float(r['best_event_win']):.4f}", f"{float(r['top_win']):.4f}",
                     r['rank_pre_nms'], r['ath'], r['budget'], r['false_alarms_in_budget'], r['hit'],
                     f"{r['max_ath']}/{r['max_hit']}", f"{r['top_ath']}/{r['top_hit']}"])
    return table(['臂', 'point：事件峰百分位', 'pooling：最佳事件窗均值', '最高窗均值', 'rank：NMS 前名次',
                  'NMS 後告警到命中名次', 'budget', '預算內誤報', '命中', 'max 池化 名次/命中', 'top10% 池化 名次/命中'], body)


def geometry(stats):
    views=json.loads(Path('views.json').read_text())
    rows=[]
    for name,m in stats.items():
        sid,rep=name.split('|'); v=views[short(sid)[1:]+'_'+rep]; total=sum(v['legal'])
        assert min(v['legal'])>0
        for a in ARMS:
            if '+' in a: continue  # fused after matching; components listed separately
            h=m['hist'].get(a)
            if h is None:
                h=[0]*16
                if a.endswith('-DTW'): h[3:6]=[2*total,2*total,11*total]
                elif a.endswith('-SHIFT') and rep.startswith('W240'):
                    for j in range(15): h[min(14,j+4)-max(0,j-4)+1]+=total
                else: h[1 if a.endswith('-FIX') or a in ('SAMECOL','SAMEPOS') else 15]=15*total
            assert sum(h)==total*(225 if a=='RANDO' else 15)
            valid=1-h[0]/sum(h)
            rows.append(dict(id=sid,rep=rep,arm=a,valid_vs_legal=valid,valid_vs_bank=valid*v['legal_bank_ratio'],
                empty_window=1-valid,empty_query=m['empty_patch'].get(a,0),fallback_count=m['fallback'].get(a,0),
                hist_0_to_15=json.dumps(h)))
    with open('geometry.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def review(by, ids, stats):
    manifest={(m['id'],m['family']):m for m in map(json.loads,open('../A/manifest.jsonl'))}
    assert len(stats)==60 and len(ids)==11
    assert len({json.dumps(m['config'],sort_keys=True) for m in stats.values()})==1
    for name,m in stats.items():
        sid,rep=name.split('|'); fam=('L6_' if rep.endswith('-L6') else '')+rep.split('-')[0]
        assert m['version']=='B-v2-20261216' and m['token_sha']==manifest[sid,fam]['sha256']
        assert all(m['hist'][a]==m['hist']['PH10'] for a in ['RANDM0','RANDM1','RANDM2','SHUF0','SHUF1'])
        data=by[sid][rep]; assert set(data)==set(ARMS)
        assert all(data['SOFT0'][k]==data['B0'][k] for k in ('AUC','VUS','selected','peak'))
    for r in csv.DictReader(open('fusion.csv')):
        by[r['id']][r['rep']][r['arm']]=r
    for r in csv.DictReader(open('legacy_rand.csv')):
        by[r['id']]['W240']['T-A1 RAND']=r
    body=[]; events=[]
    for rep in REPS:
        for arm in sorted(by[ids[0]][rep]):
            rows=[]; resc=[]; lost=[]
            for sid in ids+[s for s in by if short(s)=='#134']:
                if arm=='T-A1 RAND' and short(sid)=='#134': continue
                b=by[sid]['A0']['B0']; r=by[sid][rep][arm]
                assert (r['budget'],r['n_cand'])==(b['budget'],b['n_cand'])
                assert len(r['selected'].split(','))==int(r['budget'])
                delta=int(r['hit'])-int(b['hit'])
                if '+OM-FIX/' in arm or '+ORD-FIX/' in arm:
                    events.append(dict(rep=rep,arm=arm,id=sid,layer=b['layer'],K=b['budget'],B0=b['hit'],hit=r['hit'],delta=delta,
                        base_selected=b['selected'],selected=r['selected'],base_rank=b['ath'],rank=r['ath'],normal_alerts=r['false_alarms_in_budget'],fp10k=r['tmax_fp_per10k']))
                if short(sid)=='#134': continue
                rows.append(r)
                if delta==1: resc.append(short(sid))
                if delta==-1: lost.append(short(sid))
            avg=lambda k:st.mean(float(r[k]) for r in rows)
            normal=sum(int(r['false_alarms_in_budget']) for r in rows)
            assert sum(int(r['budget']) for r in rows)==81
            body.append([rep,arm,sum(int(r['hit']) for r in rows),' '.join(resc) or '—',' '.join(lost) or '—',
                         f"{avg('AUC'):.4f}",f"{avg('VUS'):.4f}",f'{normal}/81 ({normal/81:.2%})',
                         f"{avg('tmax_fp_per10k')/100:.3f}%",f"{avg('t99_fp_per10k')/100:.3f}%"])
    with open('fixed_events.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
    Path('burden.md').write_text('# 共同格、同 81 告警；增減相對原始 A0，正常點率逐條等權；不含 #134\n\n'+table(
        ['表示','臂','中','救回','新漏','AP','VUS','完全正常窗','正常點 > 前綴最大','正常點 > 前綴 p99'],body)+'\n')


def main():
    by = load()
    # A0 baseline rows into the W240 table under rep 'A0'
    for r in csv.DictReader(open(Path(__file__).resolve().parents[1]/'A/a_events.csv')):
        if r['arm'] == 'A0' and r['id'] in by:
            by[r['id']]['A0'] = {'B0': r}
    stats = json.loads(Path('b_stats.json').read_text())
    ids = [s for s in by if not s.startswith('UCR2021::134')]
    ids.sort(key=lambda s: (LAYERS.index(by[s]['W240']['B0']['layer']), s))
    parts = ['# 工作線 B 表格（b_report.py 由 b_events.csv、b_stats.json 重建）']
    js = {}
    main_arms = ['B0', 'SAMEPOS', 'SAMECOL', 'PH10', 'RANDM0', 'SHUF0', 'SOFT1', 'ORD-IND', 'ORD-FIX', 'ORD-SHIFT',
                 'ORD-DTW', 'ORD-PERM', 'OM-IND', 'OM-FIX', 'OM-SHIFT', 'OM-PERM']
    for rep in REPS:
        parts.append(f'## {rep}：每條 × 主要臂（命中 告警到命中名次 / 峰百分位 / VUS-PR）\n\n'+grid(by, ids, rep, main_arms))
        t, j1 = summ(by, ids, rep, rep)
        parts.append(f'## {rep}：臂彙總（相對同表示 B0）\n\n'+t)
        js[rep+'_vs_own_B0'] = j1
        if rep != 'W240':
            t, j2 = summ(by, ids, rep, 'A0')
            parts.append(f'## {rep}：臂彙總（相對 A0 = W240 L12 B0）\n\n'+t)
            js[rep+'_vs_A0'] = j2
        parts.append(f'## {rep}：相位 vs 同數量隨機 vs 相位打亂（逐條）\n\n'
                     + paired(by, ids, rep, 'PH10', ['RANDM0|RANDM1|RANDM2', 'SHUF0|SHUF1', 'RANDO']))
        parts.append(f'## {rep}：PH10 合法欄數與空集合（實際參考庫、測試查詢）\n\n'+hist_table(stats, rep))
        parts.append(f'## {rep}：有序比對的殘差與變形成本（分開記錄）\n\n'+ordered_table(by, ids, rep))
        for s in ids+[x for x in by if x.startswith('UCR2021::134')]:
            if short(s) in ('#387', '#419', '#806', '#048', '#496') and rep in by[s]:
                parts.append(f'## {rep} 逐步追蹤 {short(s)}\n\n'+trace(by, s, rep))
    d134 = [s for s in by if s.startswith('UCR2021::134')]
    for rep in REPS:
        if d134 and rep in by[d134[0]]:
            parts.append(f'## 診斷樣本 #134（{rep}）\n\n'+grid(by, d134, rep, main_arms))
    geometry(stats)
    review(by, ids, stats)
    Path('b_tables.md').write_text('\n\n'.join(parts)+'\n')
    Path('b_summary.json').write_text(json.dumps(js, indent=1, ensure_ascii=False))
    print('ok')


if __name__ == '__main__':
    main()
