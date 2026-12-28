"""Validate the assignment objective against brute force on actual lost hits."""
from itertools import combinations,permutations
from join import ready,case
from score import assign


def main():
    src,items=ready()
    tested=0
    for k,d in sorted(items.items()):
        if not d['sites']['visible']:
            continue
        c,t,b=case(src,k,d)
        lost=set(c.o)&c.visible_single-set(c.vit)
        for a in c.starts:
            l=sorted(x for x in lost if c.win[x]==a)
            r=sorted(x for x in c.vit if c.win[x]==a)
            if not l:
                continue
            n=min(len(l),len(r))
            expected=min((sum(abs(x-y) for x,y in pair),pair) for sub in combinations(l,n)
                         for other in permutations(r,n) if (pair:=tuple(zip(sub,other))))
            actual=assign(l,r)
            assert (sum(abs(x-y) for x,y in actual),actual)==expected
            tested+=1
    assert tested
    print('real lost windows checked:',tested)


if __name__=='__main__':
    main()
