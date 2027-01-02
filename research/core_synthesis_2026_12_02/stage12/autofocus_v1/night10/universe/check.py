"""Offline cross-checks of the public U350 aggregate against VP2 and the pilot."""
import hashlib
import json
import math
from pathlib import Path

if not __debug__:
    raise RuntimeError('checks disabled')

root = Path(__file__).resolve().parent
controls = {'R0', 'R1'}
r_arms = {f'R{i}' for i in range(8)}
guarded = {f'U{i}' for i in range(3,8)}
arms = r_arms | guarded | {'U2'}


def close(x, y, tol=1e-12):
    assert math.isfinite(x) and abs(x-y) <= tol, (x, y)


def panel(p):
    n = p['files']
    assert 1 < p['sources'] <= n and set(p['rank']) == arms
    assert set(p['steps']) == guarded
    for hist in p['steps'].values():
        assert sum(hist.values()) == n and all(0 <= int(k) <= 10 for k in hist)
    for a, values in p['rank'].items():
        assert set(values) == {'fast250','AP','standard','point_fixed','author_fixed',
                               'author_max','one_fixed','one_max'}
        for metric, r in values.items():
            assert 0 <= r['mean'] <= 1
            for ref in controls:
                d = r[ref]
                close(d['delta'], r['mean'] - p['rank'][ref][metric]['mean'])
                if 'won' in d:
                    assert 0 <= d['won'] <= n - d['lost'] <= n
                for key in ('ci','loo'):
                    lo, hi = d[key]
                    assert -1 <= lo <= hi <= 1
                    if a == ref:
                        assert lo == hi == 0
            if a in guarded and metric in {'author_fixed','one_fixed','point_fixed'}:
                close(r['R0']['delta'], 0.)
    base = p['alpha']['R0']
    for policy in ('alpha','pts','fp'):
        rows = p[policy]
        assert set(rows) == arms
        for a, r in rows.items():
            assert all(type(i) is int and i >= 0 for i in r.values())
            assert r['single'] <= r['short'] and r['normal'] <= r['points']
            assert r['empty'] <= r['alarms'] and r['active'] <= n
            if policy == 'pts':
                assert r['points'] == base['points']
            if policy == 'fp':
                assert r['normal'] == base['normal']
            for ref, old in [('R0', base), ('R1', rows['R1'])]:
                for g in ('single','short','long'):
                    gain, lost = r[f'gain_{g}_{ref}'], r[f'lost_{g}_{ref}']
                    assert gain <= r[g] and lost <= old[g] and r[g] - old[g] == gain - lost
            if a in guarded and policy != 'fp':
                assert all(v == base[t] for t,v in r.items() if not t.startswith('peak_')
                           and not t.endswith('_R1'))
    assert set(p['locations']) == {'L6','L7','W2'}
    for a, r in p['locations'].items():
        assert r['sent'] == r['ref_sent'] <= 2*n
        assert r['merged_sent'] == r['D_sent'] + r['sent']
        assert r['normal'] <= r['normal5'] <= 5*r['sent']
        if a != 'W2':
            assert r['long'] == r['long_L_only'] + r['long_S_only'] + r['long_both']
        for g in ('short','single','long'):
            assert not r['D_lost_'+g]
            assert r[g] - r['ref_'+g] == r['gain_'+g] - r['lost_'+g]


def verify(data):
    assert sum(data['cache'].values()) == 4900 and data['max_error'] <= 1e-9
    panels = data['panels']
    assert {a:r['files'] for a,r in panels.items()} == dict(U350=350,U279=279,OMIT30=320)
    for p in panels.values():
        panel(p)
    full, rest = panels['U350'], panels['OMIT30']
    assert full['sources'] == 23 and full['locations']['W2']['D_sent'] == 5551
    assert full['alpha']['R0']['alarms'] == 1902 and full['alpha']['R0']['empty'] == 960
    assert full['alpha']['R1']['normal'] - full['alpha']['R0']['normal'] == -7444
    assert full['alpha']['R1']['empty'] - full['alpha']['R0']['empty'] == 5
    for arm, vals in [('R0',[.677520,.612629,.514672,.582613,.435557,.650503]),
                      ('R1',[.682104,.618471,.514223,.582367,.435856,.655214])]:
        for metric, target in zip(('fast250','AP','author_fixed','author_max','one_max'), vals):
            close(full['rank'][arm][metric]['mean'], target, 5.01e-7)
        close(panels['U279']['rank'][arm]['fast250']['mean'], vals[-1], 5.01e-7)
    pilot = json.loads((root.parent/'summary.json').read_bytes())['panels']['REAL30']
    for policy in ('alpha','pts','fp','locations'):
        for a, row in pilot[policy].items():
            for k, val in row.items():
                assert full[policy][a][k] - rest[policy][a][k] == val
    for a in r_arms:
        for t in ('fast250','AP'):
            close(full['rank'][a][t]['mean'],
                  (320*rest['rank'][a][t]['mean'] + 30*pilot['rank'][a][t])/350)


def supplemental(data, receipt):
    def digest(name):
        return hashlib.sha256((root/name).read_bytes()).hexdigest()

    for key in ('native','selected','sensitivity'):
        assert digest(key+'.json') == receipt[key]
    native = json.loads((root/'native.json').read_bytes())
    chosen = json.loads((root/'selected.json').read_bytes())
    assert chosen['selected_after_quick'] and chosen['upstream'] == native['upstream']
    assert digest('selected.py') == chosen['code'] and digest('native_vus.py') == native['code']
    assert set(native['arms']) == {'R6','U4'}
    p = data['panels']['U350']
    for a, r in {**native['arms'], 'R7':chosen}.items():
        assert r['files'] == 350 and r['seconds'] > 0 and 0 <= r['max_error'] <= 1e-9
        close(r['vus'], p['rank'][a]['fast250']['mean'], r['max_error'] + 1e-12)
    extra = json.loads((root/'sensitivity.json').read_bytes())
    for a in ('R6','R7','U2','U4'):
        for ref in ('R0','R1'):
            e = extra[a][ref]
            rank = p['rank'][a]['fast250'][ref]
            close(e['vus']['mean'], rank['delta'])
            for t in ('ci','loo'):
                for v,w in zip(e['vus'][t], rank[t], strict=True):
                    close(v,w)
            for t in ('short','single','long','normal','empty'):
                close(350*e[t]['mean'], p['alpha'][a][t]-p['alpha'][ref][t], 1e-9)
    for a in ('L6','L7'):
        loc = p['locations'][a]
        for t, r in extra[a].items():
            close(350*r['mean'], loc[t]-loc['ref_'+t])


if __name__ == '__main__':
    b = (root/'summary.json').read_bytes()
    receipt = json.loads((root/'receipt.json').read_bytes())
    assert hashlib.sha256(b).hexdigest() == receipt['summary']
    data = json.loads(b)
    verify(data)
    supplemental(data, receipt)
    print('Checked 3 panels, 126 alarm rows, 9 location rows, VP2, pilot, native and sensitivity summaries.')
