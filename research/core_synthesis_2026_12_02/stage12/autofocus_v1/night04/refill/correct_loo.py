"""Post-opening audit correction only. Never generates or modifies a selection."""
import json, sys
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lock, score
import numpy as np

ORIGINAL='cc828cbdb8d84e5d97f03a56851305de2332e6aa98c1ea63588d948fa186446d'
summary=lock.read(lock.HERE/'panels.json',ORIGINAL)
pin=summary['checks']['seal']
seal=lock.read(lock.HERE/'seal.json',pin)
cfg,_,files=lock.verify(seal['lock'])
assert json.loads((lock.HERE/'opened.json').read_bytes())['seal']==pin
path=lock.HERE/'private.jsonl'; assert lock.digest(path)==seal['predictions']
load=score.load_grouping(cfg,files)
by_panel={tag:defaultdict(lambda:defaultdict(Counter)) for tag in 'AB'}
seen=set()
with path.open() as f:
    for line in f:
        row=json.loads(line); k=row['key']; assert k not in seen; seen.add(k)
        tag,source,y=load(k)
        if tag not in by_panel: continue
        data=Path('in')/(k+'.npz'); assert lock.digest(data)==files[k]
        with np.load(data,allow_pickle=False) as x:
            _,types,measure=score.outcomes(y,x['boxes'])
        for arm,choice in row['arms'].items():
            count=len(choice[0]); ref=[v[:count] for v in row['arms']['EDGE2']]
            assert row['match'][str(count)]['prefix']==ref
            by_panel[tag][arm][source].update(score.delta(measure(choice),measure(ref),types))
assert seen==files.keys()
for tag,methods in by_panel.items():
    panel=summary['panels'][tag]; assert methods.keys()==panel['loo'].keys()
    for name,groups in methods.items():
        full=panel['prefix'][name]; n=len(groups)
        for key,value in full.items():
            assert sum(g[key] for g in groups.values())==value
        adjusted={'groups':n}
        def save(key,get):
            retained=sorted(sum(get(g) for j,g in groups.items() if j!=drop) for drop in groups)
            assert sum(retained)==(n-1)*get(full)
            adjusted[key]=retained
        for kind in score.KINDS:
            save(kind,lambda g:g['gain_'+kind]-g['loss_'+kind])
        for field in ('loss_long','delta_normal','delta_normal5','delta_empty'):
            save(field,lambda g:g[field])
        panel['loo'][name]=adjusted
summary['checks'].update(loo_correction=lock.digest(__file__),original_summary=ORIGINAL,loo_unit='record key; coarser source not verified')
print('AUDITED',lock.write('audited.json',summary))
