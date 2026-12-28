"""Real envelopes only; check exhaustive edit sets and the full-file selector."""
from itertools import combinations,product
from position import inputs, rebuild, Window, choose, q


def main():
    items=inputs()
    for k in sorted(items)[:3]:
        rows,actions,views,p0=rebuild(k,items[k])
        windows=[Window(r,views) for r in rows]
        w=min(windows,key=lambda t:len(t.o))
        expected=set()
        for n in range(3):
            for leave in combinations(w.o,n):
                for add in combinations(w.points-set(w.o),n):
                    ps=tuple(sorted(set(w.o)-set(leave)|set(add)))
                    if all(y-x>=3 for x,y in zip(ps,ps[1:])):
                        expected.add(ps)
        assert len(expected)==len(w.ps) and set(map(tuple,w.ps))==expected
        options=[t.whole for t in windows]
        cost,points=choose(windows,options)
        truth=min((sum(-int(t.values[p]) for t,ps in zip(windows,group) for p in ps),
                   len(set(flat)-set(actions['O']['points'])),flat)
                  for group in product(*[[tuple(x) for x in r['choices']] for r in rows])
                  if q.valid(flat:=sum(group,())))
        assert (*cost,points)==truth
    print('real windows: exhaustive edits and whole groups passed')


if __name__=='__main__':
    main()
