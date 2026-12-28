"""Post-opening opportunity checks. No selections or coordinates exported."""
from opening import setup,load,W,read,s
from check import MEASURE
from measure import Events


def one_move(ev,v):
    """Upper bound for one exchange, leaving all other 24 original marks in place."""
    ctx=v['options'][0]
    marks=ctx['marks']
    starts=ctx['starts']
    paid=ev.at(marks)
    target=ev.groups[0]-paid-ev.covered-ev.at(range(v['first'],v['first']+61))
    visible={p:a for a in starts for p in range(a,a+61) if ev.id[p] in target}
    flags=dict(single_move=0,same_window=0,interior=0)
    for drop in marks:
        held=set(marks)-{drop}
        if not paid<=ev.at(held):
            continue
        for p,a in visible.items():
            if all(abs(p-i)>=3 for i in held):
                assert len(held|{p})==25 and paid<ev.at(held|{p})
                flags['single_move']=1
                if a<=drop<a+61:
                    flags['same_window']=1
                    old=[i for i in marks if a<=i<a+61]
                    if min(old)<drop<max(old) and min(old)<p<max(old):
                        flags['interior']=1
    return flags


def main(pin):
    src,items,c=setup()
    results=read(W/'measured.json',MEASURE)
    plateau=read(W/'plateau.json',pin)
    output={}
    for k,d in items.items():
        v,y,w=load(src,k,d)
        ev=Events(y,v)
        q=plateau[k]
        protected=False
        if q['top']:
            l,p,a,b=q['top']
            hit=ev.at([a])-ev.keep
            added=ev.at([b])-ev.keep
            edge=ev.id[a] in ev.groups[2] and (l,ev.id[a]) not in ev.base_edges
            protected=bool(ev.id[p] and not hit and not edge and added&ev.short)
        extra=one_move(ev,v)
        assert extra['interior']<=extra['same_window']<=extra['single_move']
        t=results[k]['outer']
        assert t['ctx']['single']+extra['single_move']<=t['all']['ctx_flexible']
        output[k]=dict(**extra,corrected_slots=int(bool(q['top'])),corrected_opportunity=int(protected),
                       changed_pairs=q['changed_pair'],changed_boxes=q['changes'])
    print(s.save(W/'sensitivity.json',output))
    for field in next(iter(output.values())):
        print(field,sum(v[field] for k,v in output.items() if items[k]['scope']!='tune'))


if __name__=='__main__':
    import sys
    main(sys.argv[1])
