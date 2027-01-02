from base import *
from selective import run,compress,check
import itertools
count=0
for n in range(1,8):
 for states in itertools.product(range(3),repeat=n):
    old={i for i,x in enumerate(states) if x};locked={i for i,x in enumerate(states) if x==2};free=old-locked
    for length in [2,3,4]:
        chosen=compress(old,locked,n,np.arange(n),length);assert len(chosen)==max(len(drop) for j in range(len(free)+1) for drop in itertools.combinations(free,j) if check(n,old,old-set(drop),length));count+=1
print('DP',count)
freeze=put('freeze2.json',dict(code={p:file(p) for p in ['selective.py','method.py','base.py','freeze2.py','PLAN2.md']},inputs='3ce0b6ae1fb4088c0709316b2b4fc96954ea7cccdffc86cdd1dd2083a0f733a5',prev='c42f7aab14418063acd82f30c1a5a15d9f04cc939bf3d81b6a5ae287793d0bf6',time=time.time()));cfg=get('freeze2.json',freeze);manifest=get('inputs.json',cfg['inputs'])['files'];assert len(manifest)==10
p=P('output2');p.mkdir();files={}
for j,key in enumerate(sorted(manifest)):
    x=array(P('in')/(key+'.npz'),manifest[key]);z=run(x,j);assert len(z['arms'])==132;files[key]=put(p/(key+'.json'),z)
assert all(file(f)==h for f,h in cfg['code'].items());print('SEALED',put('sealed2.json',dict(time=time.time(),freeze=freeze,files=files)))
