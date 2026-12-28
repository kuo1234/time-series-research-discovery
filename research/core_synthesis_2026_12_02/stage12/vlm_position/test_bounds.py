"""Check published REL4 controls per file before interpreting a new optimum."""
from join import ready, case
from bounds import Optimizer


def controls(c,d,op):
    for name,pool,edits,expected in [
            ('O',c.o,2,c.metrics(c.o)['single']),
            ('U',c.u,2,d['sites']['regroup']),
            ('full',c.pos,2,d['audit']['P3']['single']),
            ('one',c.pos,1,d['audit']['P3a']['single'])]:
        sol=op.get(pool,edits=edits)
        assert sol['single']==expected,name
    assert op.get(c.pos,outer=2)==op.get(c.pos)


if __name__=='__main__':
    src,items=ready()
    count=0
    for k,d in sorted(items.items()):
        if d['sites']['no_site'] or d['sites']['group_loss']:
            c,_,_=case(src,k,d)
            controls(c,d,Optimizer(c))
            count+=1
    assert count==43
    print(count,'real files with separated endpoints passed')
