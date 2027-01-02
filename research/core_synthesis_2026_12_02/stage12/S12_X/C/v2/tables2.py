"""CPU only: results.json -> CSV tables (run from C/v2 after eval2.py)."""
import csv, json
import numpy as np

R = json.load(open('results.json'))
S, Q = R['synthetic'], R['real']
LAYER = {**dict.fromkeys(['496', '387', '797', '806'], 'strict'),
         **dict.fromkeys(['048', '234', '081', '189'], 'supplement'),
         **dict.fromkeys(['001', '419', '780'], 'prior_hit')}
CARMS = ['C0s', 'C1s', 'C2s', 'C3', 'C3p5', 'L3', 'C5x15', 'C5p3', 'L5']


def write(name, rows):
    with open(name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def synthetic():
    rows, cyc = [], []
    for kind in ('abb', 'aca'):
        for arm in CARMS:
            ds = [S[f'{kind}_{i}']['arms'][arm] for i in range(8)]
            for lab in ('first', 'replaced', 'persistent'):
                m = [d[lab] for d in ds]
                on = [x['online'] for x in m if x['online']]
                rows.append(dict(kind=kind, arm=arm, label=lab, n=8, AP=mean([x['AP'] for x in m]),
                    VUS=mean([x['VUS'] for x in m]), hit1=sum(x['off1']['hit'] for x in m),
                    hit5=sum(x['off5']['hit'] for x in m),
                    release_minus_be=mean([x['off1']['release_minus_a'] for x in m]),
                    online_calibrated=len(on), online_hit=sum(x['hit'] for x in on),
                    control_alarms_per_1000=mean([d['control_online']['normal_per_1000']
                                                  for d in ds if d['control_online']])))
            ex = np.sum([d['exceed'] for d in ds], 0)
            lags = [d['peak_lag'] for d in ds]
            cyc.append(dict(kind=kind, arm=arm, **{f'exceed_e{t:+d}': int(ex[t+1]) for t in range(-1, 4)},
                            lag0=lags.count(0), lag1=lags.count(1), lag_other=8-lags.count(0)-lags.count(1),
                            lags=' '.join(map(str, lags)),
                            ratio_e=mean([d['cycle_ratio'][1] for d in ds]),
                            ratio_e1=mean([d['cycle_ratio'][2] for d in ds])))
    write('synth.csv', rows)
    write('synth_cycle.csv', cyc)


def anchor_mean(d, arm, f):
    v = [f(d['arms'][f'{arm}_{t}']) for t in ('a0', 'sh') if f'{arm}_{t}' in d['arms']]
    v = [x for x in v if x is not None]
    return (float(np.mean(v)) if v else None), len(v)


def real():
    rows = []
    for arm in ['B0', 'B0PREF']+CARMS:
        ap, vus, h1, h5, tm, fa, oh, ot, ob, n, nanch = [], [], [], [], [], [], [], [], [], 0, []
        for sid, d in Q.items():
            if arm.startswith('B0'):
                if arm not in d['arms']:
                    continue
                g = lambda f: (f(d['arms'][arm]), 1)
            else:
                g = lambda f: anchor_mean(d, arm, f)
            v, k = g(lambda m: m['AP'])
            if v is None:
                continue
            n += 1
            nanch.append(k)
            ap.append(v)
            vus.append(g(lambda m: m['VUS'])[0])
            h1.append(g(lambda m: m['off1']['hit'])[0])
            h5.append(g(lambda m: m['off5']['hit'])[0])
            tm.append(g(lambda m: m['off1']['timely'] or 0)[0] if not arm.startswith('B0') else None)
            fa.append(g(lambda m: m['off1']['fa_windows'])[0])
            oh.append(g(lambda m: m['online']['hit'] if m.get('online') else None)[0])
            ot.append(g(lambda m: (m['online']['timely'] or 0) if m.get('online') else None)[0])
            ob.append(g(lambda m: m['online']['normal_per_1000'] if m.get('online') else None)[0])
        rows.append(dict(arm=arm, n=n, anchors=sum(nanch), AP=mean(ap), VUS=mean(vus), hit1=round(sum(h1), 2),
            hit5=round(sum(h5), 2), overlap_ready_in_event1=round(sum(tm), 2) if tm[0] is not None else None, fa_windows1=mean(fa),
            online_n=sum(x is not None for x in oh), online_hit=round(sum(x for x in oh if x is not None), 2),
            online_timely=round(sum(x for x in ot if x is not None), 2), online_per_1000=mean(ob)))
    write('real_arms.csv', rows)


def fusion():
    rows = []
    for p in ('1', '5'):
        for base in ('B0', 'B0PREF'):
            ref = {s: d['arms'][base][f'off{p}'] for s, d in Q.items() if base in d['arms']}
            methods = [(base, None, None)]
            for other in (['C0s', 'C1s', 'C2s'] if base == 'B0' else ['C1s']):
                for kind in ('max', 'sum'):
                    for t in ('a0', 'sh'):
                        methods.append((f'{base}+{other}_{kind}', t, f'{base}+{other}_{kind}_{t}'))
                if base == 'B0':
                    for t in ('a0', 'sh'):
                        methods.append((other, t, f'{other}_{t}'))
            for label, tag, key in methods:
                got = {}
                for s in ref:
                    d = Q[s]
                    if key is None:
                        got[s] = ref[s]
                    elif key in d['fused']:
                        got[s] = d['fused'][key][f'off{p}']
                    elif key in d['arms']:
                        got[s] = d['arms'][key][f'off{p}']
                rows.append(dict(budget=p+'%', base=base, method=label, anchor=tag or '-', n=len(got),
                    hits=sum(m['hit'] for m in got.values()),
                    rescued=' '.join(s for s, m in got.items() if m['hit'] and not ref[s]['hit']),
                    lost=' '.join(s for s, m in got.items() if ref[s]['hit'] and not m['hit']),
                    geometry_ready_in_event=sum(m['timely'] or 0 for m in got.values()),
                    fa_windows=sum(m['fa_windows'] for m in got.values()),
                    normal_points=sum(m['normal_points'] for m in got.values())))
            if base == 'B0':
                rows.append(dict(budget=p+'%', base=base, method='B0+RAND_max (expected)', anchor='-',
                    n=len(ref), hits=round(sum(Q[s]['fused'][f'B0+RAND_max_p{p}'] for s in ref), 3),
                    rescued='', lost='', geometry_ready_in_event='', fa_windows='', normal_points=''))
    write('fusion.csv', rows)


def events():
    rows = []
    for s, d in Q.items():
        a, b = d['event']
        r = dict(id=s, layer=LAYER[s], P0=d['meta']['p'], event_len=b-a+1, N=d['N'], overlap=d['n_overlap'],
                 K1=d['K']['0.01'], P_rand1_hyper=round(d['random']['0.01'][0], 4),
                 P_rand1_nms=round(d['random']['0.01'][1], 4), K5=d['K']['0.05'],
                 P_rand5_nms=round(d['random']['0.05'][1], 4))
        for arm in ['B0', 'B0PREF', 'C0s_a0', 'C0s_sh', 'C1s_a0', 'C1s_sh', 'C2s_a0', 'C2s_sh']:
            m = d['arms'].get(arm)
            o = m['off1'] if m else None
            r[arm] = '' if o is None else (f"hit +{o['release_minus_a']}{' geometry only' if arm.startswith('B0') else '' if o['timely'] else ' late'}"
                                           if o['hit'] else f"miss r{o['best_rank']}")
        for key in ['B0+C1s_max_a0', 'B0+C1s_max_sh', 'B0+C1s_sum_a0', 'B0+C1s_sum_sh']:
            o = d['fused'].get(key, {}).get('off1')
            r[key] = '' if o is None else (f"hit +{d['meta']['T']-1-a} offline" if o['hit'] else 'miss') + f" fa{o['fa_windows']}"
        r['B0+RAND_expected'] = round(d['fused']['B0+RAND_max_p1'], 3)
        for t in ('a0', 'sh'):
            m = d['arms'].get('C1s_'+t, {}).get('online')
            if not m:
                r['C1s_online_'+t] = 'uncalibrated'
                continue
            r['C1s_online_'+t] = (f"{'hit +'+str(m['release_minus_a']) if m['hit'] else 'miss'}"
                                  f"{'' if not m['hit'] or m['timely'] else ' late'} | {m['normal_per_1000']:.0f}/1000")
        rows.append(r)
    write('real_events.csv', rows)


if __name__ == '__main__':
    synthetic()
    real()
    fusion()
    events()
