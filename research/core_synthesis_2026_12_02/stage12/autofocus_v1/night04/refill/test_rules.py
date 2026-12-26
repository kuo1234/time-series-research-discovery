"""Tiny generated fixtures only; no record access."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import predict, score, numpy as np
rng=np.random.default_rng(2468)
order=[20,80,140,200]; center={20:18,80:81,83:85,140:141,200:200}
row=predict.groups(order,center,[140,80,20,200],rng); arms=row['arms']
assert len(arms)==37 and arms['T1_ASK2']==[[],[]]
assert arms['T1_REFILL2']==[[140],[141]] and arms['T2_REFILL2'][0]==[80,140]
assert arms['T1_KEEP1_REFILL']==[[20,140],[18,141]]
assert arms['EDGE2_back']==[[20,80],[20,81]]
assert any(83 in a[0] for a in row['match']['2']['random'])
y=np.zeros(320,dtype=int); y[[18,81,141]]=1; y[180:265]=1
base,types,measure=score.outcomes(y,[(80,90)])
assert base['short']==2 and base['single']==2 and base['long']==1 and base['in_frame']==1
comp=score.delta(measure(arms['T1_REFILL2']),measure(arms['EDGE1']),types)
assert comp['gain_short']==comp['loss_short']==1
x={k:rng.standard_normal(600) for k in ('d','fine','local')}
x.update(starts=np.arange(0,541,30),dual=rng.standard_normal((19,60)),boxes=[(5,15)])
s,_=predict.contrast(x,600)
for t in range(600):
    r=next(i for i,v in enumerate(x['starts']) if v<=t<v+60)
    c=t-x['starts'][r]; a=x['dual'][r]
    assert s[t]==a[c]-np.median([a[j] for j in range(60) if 3<=abs(c-j)<=8])
assert predict.extract(x)[2]
x['dual'][:]=1
assert not predict.extract(x)[2]
print('fixture checks passed')
