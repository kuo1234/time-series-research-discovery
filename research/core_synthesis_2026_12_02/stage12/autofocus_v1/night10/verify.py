"""Offline public consistency checks. Run with python3 -IB verify.py."""
import hashlib
import json
import math
from pathlib import Path

if not __debug__:
    raise RuntimeError('checks disabled')

ROOT = Path(__file__).resolve().parent
ARMS = {f'R{i}' for i in range(8)}
GROUPS = ('MIX10-C', 'SINGLE10-B', 'LONG10')


def check_panel(p):
    n = p['files']
    assert set(p['rank']) == (set() if n == 16 else ARMS)
    for arm, row in p['rank'].items():
        for metric in ('fast250', 'AP'):
            assert 0 <= row[metric] <= 1
            for ref in ('R0', 'R1'):
                d = row[f'{metric}_{ref}']
                assert 0 <= d['won'] <= n - d['lost'] <= n
                assert abs(d['delta'] - (row[metric] - p['rank'][ref][metric])) < 1e-12
    base = p['alpha']['R0']
    for policy in ('alpha', 'pts', 'fp'):
        arms = p[policy]
        assert set(arms) == ARMS
        for r in arms.values():
            assert all(type(i) is int and i >= 0 for i in r.values())
            assert r['single'] <= r['short'] and r['normal'] <= r['points']
            assert r['empty'] <= r['alarms'] and r['active'] <= n
            if policy == 'pts':
                assert r['points'] == base['points']
            if policy == 'fp':
                assert r['normal'] == base['normal']
            for ref, old in [('R0', base), ('R1', arms['R1'])]:
                for g in ('single', 'short', 'long'):
                    gain, lost = r[f'gain_{g}_{ref}'], r[f'lost_{g}_{ref}']
                    assert gain <= r[g] and lost <= old[g] and r[g] - old[g] == gain - lost
            if n == 16:
                assert r['points'] == r['normal'] and r['alarms'] == r['empty']
    assert set(p['locations']) == {'W2', 'L6', 'L7'}
    for arm, r in p['locations'].items():
        assert all(type(i) is int and i >= 0 for i in r.values())
        assert r['sent'] == r['ref_sent'] <= 2 * n
        assert r['merged_sent'] == r['D_sent'] + r['sent']
        assert r['normal'] <= r['normal5'] <= 5 * r['sent']
        assert r['sent'] == sum(r[k] for k in ('normal','repeat','D_repeat','extension','short','long'))
        for g in ('single', 'short', 'long'):
            assert r[g] - r['ref_'+g] == r['gain_'+g] - r['lost_'+g]
            assert r['D_lost_'+g] == 0 and r['merged_'+g] >= r['D_'+g] + r[g]
        if arm != 'W2':
            assert r['long'] == r['long_L_only'] + r['long_S_only'] + r['long_both']


def verify(data):
    panels = data['panels']
    assert set(panels) == {*GROUPS, 'OMIT_SINGLE', 'REAL30', 'CLEAN'}
    assert data['max_error'] <= 1e-9 and sum(data['cache'].values()) == 368
    assert data['cache']['NO_CLASS'] == 128
    for name, p in panels.items():
        assert p['files'] == {'CLEAN': 16, 'REAL30': 30, 'OMIT_SINGLE': 20}.get(name, 10)
        check_panel(p)
    for panel, parts in [('REAL30', GROUPS), ('OMIT_SINGLE', GROUPS[::2])]:
        p = panels[panel]
        for typ in ('alpha', 'pts', 'fp', 'locations'):
            for arm, row in p[typ].items():
                for k, val in row.items():
                    assert sum(panels[s][typ][arm][k] for s in parts) == val
        for arm in ARMS:
            for metric in ('fast250', 'AP'):
                avg = sum(panels[s]['rank'][arm][metric] for s in parts) / len(parts)
                assert abs(p['rank'][arm][metric] - avg) < 1e-12
    real = panels['REAL30']
    for arm, vus, ap in [('R0', .591223482, .429964342), ('R1', .594538058, .433356523),
                         ('R2', .593893974, .431195142)]:
        r = real['rank'][arm]
        assert math.isclose(r['fast250'], vus, abs_tol=1e-9) and math.isclose(r['AP'], ap, abs_tol=1e-9)
    assert [real['alpha']['R2'][k] for k in ('short','long','normal')] == [511,65,84597]
    assert [real['pts']['R2'][k] for k in ('short','long','normal')] == [505,62,83022]
    gates = {}
    for ref in ('R0', 'R1'):
        for metric in ('fast250', 'AP'):
            gates[metric+'_'+ref] = real['rank']['R6'][metric] > real['rank'][ref][metric]
        for policy in ('alpha', 'pts'):
            row = real[policy]['R6']
            for g in ('single', 'long'):
                gates[f'{policy}_{g}_{ref}'] = row[f'lost_{g}_{ref}'] == 0
            gates[f'{policy}_short_{ref}'] = row['short'] >= real[policy][ref]['short']
        for name in ('REAL30', 'CLEAN'):
            a = panels[name]['alpha']
            for k in ('empty', 'normal'):
                gates[f'{name}_{k}_{ref}'] = a['R6'][k] <= a[ref][k]
    return gates


if __name__ == '__main__':
    data = (ROOT/'summary.json').read_bytes()
    decision = json.loads((ROOT/'decision.json').read_bytes())
    assert hashlib.sha256(data).hexdigest() == decision['sha256']
    gates = verify(json.loads(data))
    assert gates == decision['gates'] and all(gates.values()) == decision['pass']
    print('Checked 144 alarm rows and 18 location rows. R6:', sum(gates.values()), '/', len(gates))
