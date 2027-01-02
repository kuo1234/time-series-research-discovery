"""Offline checks and compact comparison export. Requires anonymous aggregates only."""
from pathlib import Path
import csv, hashlib, json
root=Path(__file__).resolve().parent
raw=(root/'panels.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='9f3b0fe02abf965fc5c204a3c69fefc2749c6a88abf77ce3fa1c397ca619a8a9'
report=json.loads(raw); ck=report['checks']
for f,h in {**ck['implementation'],'correct_loo.py':ck['loo_correction']}.items():
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
assert ck['replay']==[52,52] and ck['replicates']==200 and not ck['guarantee']
rows=[]
for tag,panel in report['panels'].items():
    n=panel['base']['files']; assert n==(10 if tag in 'AB' else 16)
    for name,t in panel['totals'].items():
        for key,limit in [('normal',2),('empty',2),('w',2),('n5_',10)]:
            counts=[t[f'{key}{i}_files'] for i in range(limit+1)]
            assert sum(counts)==n and sum(i*c for i,c in enumerate(counts))==t['normal5' if key=='n5_' else key]
        assert t['positions']==5*t['w'] and t['normal5']>=5*t['empty']
        assert t['subset_count']==n+t['w1_files']
        for kind in ['short','single','long']:
            diff=panel['fixed'][name]
            assert t[kind]-panel['totals']['EDGE2'][kind]==diff['gain_'+kind]-diff['loss_'+kind]
            diff=panel['prefix'][name]; net=diff['gain_'+kind]-diff['loss_'+kind]
            if tag in 'AB':
                loo=panel['loo'][name]; assert sum(loo[kind])==(loo['groups']-1)*net
            if t['w1_files']==n or t['w2_files']==n:
                assert net==t[kind]-panel['totals']['EDGE'+str(t['w']//n)][kind]
        if name not in panel['random200']: continue
        row=dict(panel=tag,arm=name,files=n)
        row.update({k:t[k] for k in 'w0_files w1_files w2_files w positions short single long normal empty normal5 subset_count'.split()})
        for vs in ['prefix','fixed']:
            row.update({vs+'_'+k:v for k,v in panel[vs][name].items()})
        for k in 'short single long normal empty normal5'.split():
            row['matched_prefix_'+k]=t[k]-panel['prefix'][name]['gain_'+k]+panel['prefix'][name]['loss_'+k] if k in ('short','single','long') else t[k]-panel['prefix'][name]['delta_'+k]
            row['subset_mean_'+k]=panel['subset_mean'][name][k]
            row['random_mean_'+k]=panel['random200'][name][k]['mean']
        rows.append(row)
assert len(rows)==52
with (root/'comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
print('PASS: all 4 panels, 37 arms including location contrasts, 13 main rows per panel')
