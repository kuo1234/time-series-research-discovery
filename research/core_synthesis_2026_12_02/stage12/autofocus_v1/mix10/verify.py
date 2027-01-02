"""Run a trusted copy. Aggregate only. Does not execute anything from DIR."""
from pathlib import Path as P
import hashlib,json,sys
if not __debug__:raise RuntimeError('checks required')
r=P(sys.argv[1]);read=lambda f:(r/f).read_bytes()
for line in read('SHA256SUMS').decode().splitlines():
    h,f=line.split();assert P(f).name==f and not (r/f).is_symlink() and hashlib.sha256(read(f)).hexdigest()==h
for j,(name,h) in enumerate([('summary.json','b43c5cd2923ed58dca2d348da2cbf291f5582543b00378933cea7a14bc9f7b97'),('summary2.json','fe05a7afc7bcceac8c29b46eb711b5419aca43c72965b5659817d1b5d1365a4e')]):
    assert hashlib.sha256(read(name)).hexdigest()==h;x=json.loads(read(name));b=x['base'];arms=x['arms'];assert len(arms)==[34,132][j] and b['files']==10 and b['K']==184
    for k,a in arms.items():
        assert a['hit_s']+a['hit_l']+a['normal']+a['dup']==a.get('K',184)
        assert a['lost_l']==0 and a['hit_l']==28+a['gain_l' if j else 'new_l'] and a['hit_s']==37+a['gain_s' if j else 'new_s']-a['lost_s']
        if j:assert a['moves']==arms[k.split(':')[0]]['moves']<=b['cap4']
    if j:
        for n,short,long in [('TWO',40,29),('GAIN',39,28)]:
            z=arms[n];assert (z['hit_s'],z['hit_l'],z['lost_s'],z['normal'],z['norm_up'])==(short,long,0,63,0)
    else:assert b['short']==138 and b['long']==41 and not b['single'] and b['T']-600==377622
print('PASS: 166 paired aggregate arms across two rounds')
