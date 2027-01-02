"""Descriptive analysis after opening. Replay only the sealed P2 primary list."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from opening14 import load, cases, blind, r, digest, io13
from stats14 import prior


def audit(ink, missing, starts, sent, y=None):
    domain = {i for a in starts for i in range(a,a+61)}
    assert len(domain)==61*len(starts) and len(sent)==5*len(starts)
    result = Counter(missing=len(missing),hidden=len(missing-domain),selected=0,exhausted=0,
                     blocked=0,blocked_single=0,blocked_normal=0,blocked_other=0,blocked_tie=0)
    blocked = {}
    accepted = []
    for i in sorted(domain,key=lambda j:(-ink[j],j)):
        if len(accepted)==len(sent):
            result['exhausted'] += int(i in missing)
        elif i in blocked:
            if i not in missing:
                continue
            j = blocked[i]
            result['blocked'] += 1
            result['blocked_tie'] += int(ink[i]==ink[j])
            result['blocked_single' if j in missing else
                   'blocked_other' if y is not None and y[j] else 'blocked_normal'] += 1
        else:
            accepted.append(i)
            result['selected'] += int(i in missing)
            for j in range(i-2,i+3):
                blocked.setdefault(j,i)
    assert accepted==sent
    assert len(missing)==sum(result[k] for k in ('hidden','blocked','exhausted','selected'))
    return result


def run(pin):
    book = load(pin)
    tab = defaultdict(Counter)
    for key,p,y,m,d0,quota in cases(book):
        if p['clean']:
            continue
        box = np.zeros_like(y)
        for a,b in m['boxes']:
            box[a:b] = True
        missing = {int(a) for a,b in r.runs(y) if b-a==1 and not box[a]}
        grid = m['windows']['context']
        sent = grid['arms']['ink_g3_r0']
        row = audit(blind(book,key)['ink'],missing,grid['starts'],sent,y)
        hits = missing.intersection(sent)
        row.update(n=1,free25=min(25,len(missing)),marks=len(sent),normal=int((~y[sent]).sum()),
                   hit_files=int(bool(hits)))
        d = m['short']
        for name,points in [('mix',d['outside']['mix']),('dynamic',d['dynamic']),
                            ('peaks3',d['batch_prefix'][:quota['peaks_3']])]:
            found = missing.intersection(points)
            row.update({name+'_sent':len(points),name+'_single':len(found),
                        name+'_shared':len(found & hits),name+'_only':len(found-hits)})
        name = 'zero' if not missing else 'one_to_25' if len(missing)<=25 else 'over_25'
        for group in ('all',name):
            tab[group].update(row)
    assert tab['all']['missing']==10224 and tab['all']['selected']==268
    path = Path('attrition.csv')
    prior.save(path,[dict(panel='U350',arm='ink_g3_r0',reference='M2',mode='P2',policy='context.5',
                          status='diagnostic',group=g,**row) for g,row in tab.items()])
    print('ATTRITION',digest(path),digest(__file__))


if __name__=='__main__':
    run(sys.argv[1])
