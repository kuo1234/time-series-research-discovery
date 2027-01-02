"""Check the exposed follow-up, including zero gross event changes under G."""
import hashlib
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError('checks disabled')
root = Path(__file__).resolve().parent
data = (root/'summary.json').read_bytes()
assert hashlib.sha256(data).hexdigest() == '58495e7a22b0cdea21fb808cc356af27648c7346e6209ceda9daea38dd7277cb'
s = json.loads(data)
pilot = json.loads((root.parent/'summary.json').read_bytes())['panels']
assert s['cache'] == dict(HIT=111, MISS=129, NO_CLASS=128)
assert s['panels'].keys() == pilot.keys() - {'OMIT_SINGLE'}
for group, p in s['panels'].items():
    ref = pilot[group]
    n = p['files']
    assert n == ref['files']
    for k in ('S3','S4','S5','S7'):
        assert sum(p['weights'][k].values()) == n
    if group != 'CLEAN':
        for k, base in [('S0','R0'), ('S1','R1'), ('S2','R6')]:
            for t in ('fast250','AP'):
                assert p['rank'][k][t] == ref['rank'][base][t]
    for pol in ('alpha','pts','fp'):
        for a, row in p[pol].items():
            assert all(type(v) is int and v >= 0 for v in row.values())
            for base, old in [('S0',p['alpha']['S0']), ('S1',p[pol]['S1'])]:
                for g in ('long','short','single'):
                    assert row[g]-old[g] == row[f'gain_{g}_{base}']-row[f'lost_{g}_{base}']
            if pol in ('alpha','pts') and a in p['weights']:
                for t in ('normal','alarms','empty','single','short','long','points'):
                    assert row[t] == p['alpha']['S0'][t]
                assert not any(v for t,v in row.items() if t.endswith('_S0'))
print('Checked 120 follow-up alarm rows and identical guarded event sets.')
