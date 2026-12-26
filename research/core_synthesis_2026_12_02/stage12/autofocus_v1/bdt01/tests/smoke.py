import sys,io,numpy as np,pathlib
sys.path.insert(0,str(pathlib.Path.cwd()))
from test_selector import fixture,QUERY
import seal
from pathlib import Path as P
seal.run=P(sys.argv[1]);seal.run.mkdir();seal.blind=seal.run/'inputs';seal.blind.mkdir();(seal.run/'pred').mkdir();(seal.run/'empty').mkdir();cfg=seal.load('config.json');seal.arms=set(cfg['arms'])|{f'{a}:{r}' for a in cfg['random'] for r in range(100)}
x=fixture(QUERY);p=seal.blind/'a.npz';np.savez(p,**x);seal.manifest={'a':seal.digest(p)}
for state in (0,1,2):
    temp=seal.run/'labels'
    if state<2:temp.write_text(str(state))
    else:temp.rename(seal.run/'hidden')
    seal.batch([(0,'a')],state!=0)
print('isolated probe passed')
