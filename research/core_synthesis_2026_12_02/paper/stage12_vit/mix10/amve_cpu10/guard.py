"""Optional stricter background gates. No candidate changes and no label fitting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import pr, sel, np, OUT, prev, world
from transfer import extra


def grid(original, stress):
    """Freeze thresholds on nuisance maxima from unrelated roots."""
    for beta in [0, .25, .5, .75, 1.]:
        x, y = [s[:, 1, 1]-beta*s[:, 1, 0] for s in (original, stress)]
        for alpha in (1, 5, 10, 20, 50):
            def tail(a):
                k = min(len(a), ((len(a)+1)*(1000-alpha)+999)//1000)
                return np.sort(a)[k-1]
            a = tail(x)
            for rule, v in [("initial", a), ("mixture", tail(np.r_[x,y])), ("max", max(a,tail(y)))]:
                yield beta, alpha, rule, v


def ceiling(m, send, v, group, panel):
    """Oracle only. Largest monotone cut for each group retaining all new precise hits."""
    output = []
    for cat in (-1, 0, 1, 2):
        eligible = send & ((group == cat) if cat >= 0 else True)
        keep = eligible & (m["long"] | m["short"])
        bound = v[keep].min(initial=np.inf)
        after = eligible & (v >= bound)
        assert (after & keep).sum() == keep.sum()
        output.append(dict(panel=panel, group=cat, weakest_kept=bound,
                           **ev.pair(m, after, m, eligible)))
    return output


def diagnostics(panel, data, y, base, seen, missing, a, b, arm, ref):
    rows, pos, score = data
    c, d = pos[:, 1, 1], pos[:, 1, 0]
    out = []
    for name, p, q in [("BANK", a, c), ("FILE", b, d)]:
        m = ev.metrics(y, seen, missing, q)
        fixed = np.array([bool(r[4][0][0]) for r in rows])
        # Recount repeated hits by the old routes that had already found that identity.
        hist = {"D": 0, "long": 0, "short": 0, "both": 0}
        for i in np.flatnonzero(p & m["repeat"]):
            j = m["event"][i]
            low, high = y[0][i,j], y[1][i,j]
            pts, k = rows[i][4][0]
            hit = lambda anchors: any(low <= c0 < high for c0 in anchors)
            z, t = hit(pts[:k]), hit(pts[k:])
            assert z or t or hit(world.D)
            hist["both" if z and t else "long" if z else "short" if t else "D"] += 1
        out.append(dict(panel=panel, method=name, sent=p.sum(), other_pass=(p & (b if name=="BANK" else a)).sum(),
                        moved=(p & (c != d)).sum(), moved_long=(p & (c != d) & m["long"]).sum(),
                        same_long=(p & arm["long"] & ref["long"]).sum(),
                        clean_silent=(p & y[2] & ~fixed).sum(),
                        old_no_supplement=(~fixed).sum(), no_supplement=(~fixed & ~p).sum(),
                        clean_union=((fixed | p) & y[2]).sum(),
                        **{"repeat_"+k:v for k,v in hist.items()}))
    return out


def run(work):
    cal = pr.load_panel(work,"cal")
    cuts = sel.thresholds(cal)
    gates = list(grid(cal[2], extra(work)[1]))
    entries, oracle, routes, rates = [], [], [], []
    for panel in ("dev", "new", "shift", "old"):
        data = pr.load_panel(work,panel)
        rows, pos, scores = data
        a = sel.responses(cuts, data, 1, ev.WIN) >= 0
        b = sel.responses(cuts, data, 1, ev.REF) >= 0
        s = scores[:,1,1]
        actions = [(beta, alpha, rule, cut, a & ((s-beta*scores[:,1,0]) > cut))
                   for beta, alpha, rule, cut in gates]
        y = ev.labels(data)
        base, seen, missing = ev.baseline(data,y,0)
        arm, ref = [ev.metrics(y, seen, missing, pos[:,1,j]) for j in (1,0)]
        group = np.array([r[3] for r in rows])
        routes.extend(diagnostics(panel, data, y, base, seen, missing, a, b, arm, ref))
        oracle.extend(ceiling(arm, a, s, group, panel))
        for beta, alpha, rule, cut, action in actions:
            assert (action <= a).all()
            entries.append(dict(panel=panel, beta=beta, risk_per_thousand=alpha, rule=rule,
                                cutoff=cut, **ev.pair(arm, action, arm, a)))
        for u, w in [("ALL", 10), ("NOISE", 5)]:
            for name in pr.METHODS[1:]:
                tag = f"{name}.{u}.{w}"
                send = sel.responses(cuts, data, 1, tag) >= 0
                p = pos[:,1,pr.METHODS.index(name)]
                m = ev.metrics(y, seen, missing, p)
                other = sel.responses(cuts, data, 1, f"FILE.{u}.{w}") >= 0
                for k, mask, mask2 in [("dynamic",send,other), ("own",send,send),
                                        ("reverse",other,other), ("all",p>=0,p>=0)]:
                    rates.append(dict(panel=panel, tag=tag, method=k, moved=(mask & (p != pos[:,1,0])).sum(),
                                      **ev.pair(m, mask, ref, mask2)))
        print(panel,len(entries))
    for tag, records in [("guards", entries), ("oracle", oracle), ("routes", routes), ("matched", rates)]:
        ev.save(tag,records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
