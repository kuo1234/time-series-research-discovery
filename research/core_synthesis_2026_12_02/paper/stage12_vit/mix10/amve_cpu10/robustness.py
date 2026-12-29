"""Independent event audit and two-stage paired resampling, diagnostic only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import np, pr, sel, world, pack, digest, rules


def audit(data, cuts, panel):
    events = [world.events(r,v)[1] for r,v,*_ in data[0]]
    for j, tag in enumerate(pr.LOCKS):
        positions = sel.responses(cuts, data, j*2+1, ev.WIN)
        old_hash, kept_hash = [], []
        counts = {f"{k}_{name}":0 for k in ("before","after","lost","gained")
                  for name in ("single","short","long")}
        also = dict(old_windows=0, shifted=0, old_long_anchor_only=0, old_short_route_only=0,
                    old_both=0, absent=0, added_at_partial_box=0, old_short_only_recovered=0)
        for row, truth, extra in zip(data[0],events,positions,strict=True):
            r, v, n, _, locked = row
            pts,k = locked[j]
            def window(c):
                center = c if j == 3 else rules.seed(c)
                return [c,center-2,center+3]
            fixed = [*world.D,*pts]
            old = [window(c) for c in pts]
            new = old + ([[int(extra),int(extra)-2,int(extra)+3]] if extra>=0 else [])
            old_hash.append([r,v,list(world.D),old])
            kept_hash.append([r,v,list(world.D),new[:len(old)]])
            also["old_windows"] += len(old)
            also["shifted"] += int(new[:len(old)] != old)
            new_points = list(world.D)+[c for c,lo,hi in new]
            for l,h in truth:
                hit = lambda group:any(l<=p<h for p in group)
                a, b = hit(fixed), hit(new_points)
                for name, valid in [("short", h-l<=60), ("long", h-l>60), ("single", h-l==1)]:
                    if valid:
                        for key, flag in [("before",a), ("after",b), ("lost",a and not b), ("gained",b and not a)]:
                            counts[f"{key}_{name}"] += int(flag)
                if b and not a and any(l<hi and h>lo for lo,hi in world.BOX):
                    also["added_at_partial_box"] += 1
                if h-l>60:
                    x,y = hit(pts[:k]), hit(pts[k:])
                    if not a:
                        also["absent"] += 1
                    elif x and y:
                        also["old_both"] += 1
                    elif x:
                        also["old_long_anchor_only"] += 1
                    else:
                        assert y
                        also["old_short_route_only"] += 1
                        also["old_short_only_recovered"] += int(l<=extra<h)
        assert old_hash == kept_hash
        assert not any(x for key,x in counts.items() if key.startswith("lost_"))
        yield dict(panel=panel, lock=tag, **counts, **also,
                   old_sha256=digest(pack(old_hash)), kept_sha256=digest(pack(kept_hash)))


def paired(cal,data,n=2000):
    """Resample the same calibration roots for both methods and all 64 siblings together."""
    rng = np.random.default_rng(10190107)
    y = ev.labels(data)
    base, seen, missing = ev.baseline(data,y,0)
    ids = np.array([x[3] for x in cal[0]])
    test = np.array([x[3] for x in data[0]])
    f,b = cal[2][:,1,:2].T
    # Resample normal roots as pairs. Group sizes can change between draws.
    k = rng.integers(len(f),size=(n,len(f)))
    def cut(v,alpha):
        rank = min(len(v), ((len(v)+1)*(1000-alpha)+999)//1000)
        return np.partition(v,rank-1)[rank-1] if rank else np.inf
    fcut = np.array([cut(f[idx],10) for idx in k])
    bcut = np.array([[cut(b[idx[ids[idx]==g]],5) for g in range(3)] for idx in k])
    roots = len(test)//64
    weights = rng.multinomial(roots, np.full(roots,1/roots), size=n)
    fields = ["long","normal","normal5","clean_active","sent"]
    sources = [ev.metrics(y,seen,missing,data[1][:,1,j]) for j in (0,1)]
    errs = [np.zeros((n,len(fields)),int) for _ in range(2)]
    for first in range(0,n,40):
        s = slice(first, first+40)
        a = data[2][:,1,1] > bcut[s][:,test]
        b = data[2][:,1,0] > fcut[s,None]
        for j, key in enumerate(fields):
            diff = a*sources[1][key].astype(np.int8) - b*sources[0][key].astype(np.int8)
            block = diff.reshape(-1,roots,64).sum(axis=2)
            errs[0][s,j] = block.sum(1)
            errs[1][s,j] = (block*weights[s]).sum(1)
    for i,which in enumerate(("normal_only","normal_and_test")):
        for j,key in enumerate(fields):
            d = errs[i][:,j]
            l,m,h = np.quantile(d,[.025,.5,.975])
            yield dict(resample=which, draws=n, metric=key, low=l, median=m, high=h,
                       lower=int((d<0).sum()), tied=int((d==0).sum()), higher=int((d>0).sum()))


if __name__ == "__main__":
    work = Path(sys.argv[1])
    cal = pr.load_panel(work,"cal")
    cuts = sel.thresholds(cal)
    kept = []
    for panel in ("new","old","shift","dev"):
        data = pr.load_panel(work,panel)
        kept.extend(audit(data,cuts,panel))
        if panel=="new":
            ev.save("joint",list(paired(cal,data)))
    ev.save("retention",kept)
