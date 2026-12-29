"""Compare last sealed conditional background decisions at identical FILE coordinates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import last
import evaluate as ev
from evaluate import np, pr, world


def score(work):
    rows, actions = last.predictions(work)
    which = np.array([z[2] for z in rows])
    results, conf, examples, counts = [], [], [], []
    for i,name in enumerate(last.st.TYPES):
        mask = which==i
        panel = [z for z in rows if z[2]==i]
        info = [(r,v,n,None,[lock]) for r,v,t,n,lock,*_ in panel]
        coords = np.array([z[5] for z in panel])
        for (_,_,n,_,locked),c in zip(info,coords,strict=True):
            assert c in pr.allowed(n,locked[0])[1]
            assert pr.rules.legal((*world.D,*locked[0][0]),c)
        data = (info,None,None)
        y = ev.labels(data)
        base,seen,remaining = ev.baseline(data,y,0)
        counts.append(dict(panel=name, **{k:int(v.sum()) for k,v in base.items()}))
        m = ev.metrics(y,seen,remaining,coords)
        f = actions["F"][mask]
        for tag,arr in actions.items():
            a = arr[mask]
            if tag in ("conservative","keep","F"):
                assert (a>=f).all()
            def roots(x):
                return int(x.reshape(-1,64).any(1).sum())
            up = a & ~f & m["normal"]
            down = f & ~a & m["normal"]
            silent = a & y[2] & (base["sent"]==0)
            results.append(dict(panel=name, method=tag, silent=int(silent.sum()), up_roots=roots(up),
                                down=int(down.sum()), down_roots=roots(down),
                                lost_roots=roots(f & ~a & (m["long"]|m["short"])),
                                **ev.pair(m,a,m,f)))
            if tag=="F":
                continue
            for row in ev.bootstrap(name,base,m,a,m,f):
                conf.append(dict(method=tag, **row))
            for event,select in (("fp",up),("saved",down),("lost_long",f & ~a & m["long"]),
                                 ("lost_short",f & ~a & m["short"]),("new_long",a & ~f & m["long"])):
                idx = np.flatnonzero(select)
                if idx.size:
                    r,v,_,n,_,c,raw,b,t = panel[idx[0]]
                    examples.append(dict(panel=name,method=tag,outcome=event,root=r,version=v,n=n,
                                         events=str(world.events(r,v)[1]),position=c,FILE=raw,BANK=b,TEXTURE=t))
    ev.save("last_locked",counts)
    ev.save("last_rows",results)
    ev.save("last_intervals",conf)
    ev.save("last_examples",examples)


if __name__=="__main__":
    score(Path(sys.argv[1]))
