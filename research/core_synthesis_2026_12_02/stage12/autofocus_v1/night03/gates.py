"""Recompute SIDE.md normal-center gate and retain the stricter five-point diagnostic separately."""
from pathlib import Path
import json,hashlib,sys
if not __debug__:raise RuntimeError('enable validation')
r=Path(sys.argv[1]);digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(r/'prefix.json')=='1ab6899e23c11dba6c12a63268e1afe97cc0142b377c08ad926b89c853cbe9dd'
assert digest(r/'side_report.json')=='fd394721f53fe0dbc0a1b95383753c08e3ab75cd0eff588bf5a80b3dc0160dc3'
report=json.loads((r/'side_report.json').read_bytes());prefix=json.loads((r/'prefix.json').read_bytes());decisions={}
for panel,p in report['panels'].items():
    arms=p['arms'];t=arms['NET/EDGE'];decisions[panel]={};z=prefix[panel];assert set(z['prefix'])=={'1','2','3','4'}
    for m,a in arms.items():
        last={k:0 for k in ('short','single','long','normal','empty','normal5')}
        for j in range(1,5):
            x=z['prefix'][str(j)][m];assert x['windows']==10*j and all(x[k]>=last[k] for k in last)
            assert x['short']+x['long']+x['normal']<=x['windows'] and x['single']<=x['short'];last=x
        assert all(last[k]==a[f] for k,f in zip(['windows','short','single','long','normal','normal5','empty'],['extra','gain_s','gain_i','gain_l','cost','normal5','empty']))
        for g in 'sil':
            counts=z['vs_edge'][m];assert counts['plus_'+g]-counts['minus_'+g]==a['gain_'+g]-arms['EDGE/EDGE']['gain_'+g]
    for m in ('AGREE/EDGE','PIX/EDGE'):
        c=arms[m];delta=p['paired']['NET/EDGE vs '+m];primary=t['gain_s']>c['gain_s'] and not delta['only_right_l'] and t['cost']<=c['cost'] and (panel!='SINGLE10-B' or t['gain_i']>c['gain_i'])
        strict=primary and t['normal5']<=c['normal5'];assert p['gate'][m]==strict
        decisions[panel][m]=dict(center_policy=primary,also_window_cost=strict)
assert sum(a['center_policy'] for b in decisions.values() for a in b.values())==1
print(json.dumps(dict(by_panel=decisions,overall='STOP'),sort_keys=True,indent=2))
