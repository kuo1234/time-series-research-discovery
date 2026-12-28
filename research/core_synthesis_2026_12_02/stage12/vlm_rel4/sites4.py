"""Exploratory split of P3 to P4 loss: available sites vs indivisible groups."""
from copy import copy
from collections import Counter
from audit4 import dp
from capacity4 import solve
from collect4 import AUDIT
from open4 import W,read,s,load,setup


def main():
    src,items=setup()
    audit=read(W/'audit.json',AUDIT)
    summary={}
    proofs={}
    totals=Counter()
    for k,d in sorted(items.items()):
        c,_=load(src,k,d)
        sites={p for row in c.v['rows'] for ps in row['choices'] for p in ps}
        assert set(c.o)<=sites<=set(c.pos)
        reduced=copy(c)
        reduced.pos=sorted(sites)
        reduced.available=c.hit(sites)
        reduced.target=reduced.available-c.ignored
        reduced.visible_single=c.visible_single&sites
        lower=audit[k]['P4_O']['single']
        upper=audit[k]['P3']['single']
        best=dp(reduced,'P3')
        assert lower<=best<=upper
        if lower!=upper:
            result=solve(reduced,'P3')
            ps=result['witness']['single']
            assert set(ps)<=sites and c.metrics(ps)['single']==best
            proofs[k]=dict(points=ps,proof=result['proof']['single'])
        row=dict(visible=len(c.visible_single),represented=len(reduced.visible_single),
                 regroup=best,no_site=upper-best,group_loss=best-lower,
                 site_files=int(best<upper),group_files=int(best>lower))
        summary[k]=row
        if d['scope']!='tune':
            totals.update(row)
    assert totals['no_site']+totals['group_loss']==106
    print(dict(totals),len(proofs),s.save(W/'sites.json',dict(data=summary,witnesses=proofs)))


if __name__=='__main__':
    main()
