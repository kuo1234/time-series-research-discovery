"""Post-opening attribution: direct spacing conflicts and the fate of V proposals."""
from collections import Counter,defaultdict
from join import ready,case
from position import P,s,read,digest
from collect import BOUND,OUT
from bounds import Optimizer
import csv


def analyze(c,b,prior):
    result=Counter()
    proofs=[]
    forced={r['force']:r for r in prior if r['force'] is not None}
    assert forced.keys()==c.visible_single-c.u
    proposed={x for w in b['windows'] for x in w['proposals']['V']}
    keep={x for x in c.o if c.at[x] in c.groups[0]}
    op=Optimizer(c)
    for x,r in forced.items():
        conflict=any(abs(x-y)<3 for y in keep)
        trapped=r['status']=='infeasible'
        assert not conflict or trapped
        result['outside']+=1
        result['direct_spacing']+=int(conflict)
        result['other_infeasible']+=int(trapped and not conflict)
        result['possible']+=int(not trapped)
        if x not in proposed:
            continue
        result['proposed']+=1
        result['proposed_blocked']+=int(trapped)
        result['proposed_spacing']+=int(conflict)
        result['paid_U']+=int(x in b['paid']['U_V2'])
        result['paid_O']+=int(x in b['paid']['O_V2'])
        result['second']+=int(any(w['proposals']['V'][1]==x for w in b['windows']))
        for a,pool in (('U',c.u|proposed),('O',set(c.o)|proposed)):
            best=op.get(pool,mode='safe')
            on=op.get(pool,mode='safe',force=x)
            result[a+'_possible']+=int(on is not None)
            result[a+'_optimal']+=int(on is not None and on['single']==best['single'])
            if on is not None:
                assert not trapped
        proofs.append(dict(x=x,blocked=trapped,spacing=conflict))
    return result,dict(details=proofs,log=op.log)


if __name__=='__main__':
    src,items=ready()
    files=read(P/'bounds.json',BOUND)
    totals=defaultdict(Counter)
    counts=Counter()
    book={}
    for k,d in sorted(items.items()):
        row=Counter()
        if d['sites']['visible']>d['sites']['represented']:
            c,t,b=case(src,k,d)
            prior=read(P/'bounds'/(k+'.json'),files[k])['proofs']
            row,book[k]=analyze(c,b,prior)
        for panel in d['panels']:
            key=panel,d['anon']
            totals[key].update(row)
            counts[key]+=1
    keys=sorted(set().union(*(r.keys() for r in totals.values())))
    with (OUT/'attribution_source.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['panel','source','n',*keys])
        for key,row in sorted(totals.items()):
            w.writerow([*key,counts[key],*[row[x] for x in keys]])
    print(sum((r for (panel,_),r in totals.items() if panel=='Full822'),Counter()))
    print(s.save(P/'post.json',dict(parent=BOUND,source=s.digest(OUT/'attribution_source.csv'),
                                   proofs=book,hash=digest(book))))
