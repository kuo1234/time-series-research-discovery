"""Report every fixed candidate threshold on three correlated shapes."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shift_trial as st
import evaluate as ev
from evaluate import np, pr, world


def score(work):
    rows, actions = st.decision(work)
    results, counts, conf = [], [], []
    for t, name in enumerate(st.TYPES):
        series = rows[t::3]
        keys = [(r, v, n, cats[1], [lock]) for r,v,i,n,cats,lock,p,s in series]
        assert all(row[2] == t for row in series)
        points = np.array([x[-2] for x in series])
        for i, (_, _, n, _, locks) in enumerate(keys):
            pts, _ = locks[0]
            fixed = [*world.D, *pts]
            for c in points[i]:
                assert c in pr.allowed(n, locks[0])[1]
                assert [*fixed, c][:-1] == fixed and pr.rules.legal(fixed, c)
        data = (keys,None,None)
        y = ev.labels(data)
        base, seen, missing = ev.baseline(data, y, 0)
        counts.append(dict(panel=name, **{k:int(v.sum()) for k,v in base.items()}))
        ref, bank = [ev.metrics(y,seen,missing,points[:,j]) for j in (0,1)]
        sent = actions["BANK"][t::3]
        for tag, response in actions.items():
            mask = response[t::3]
            own = ref if tag == "FILE" else bank
            row = ev.pair(own,mask,bank,sent)
            clean_silent = np.sum(mask & y[2] & (base["sent"] == 0))
            results.append(dict(panel=name, tag=tag, silent=clean_silent, **row))
            if tag not in ("FILE","BANK"):
                assert mask.sum() <= sent.sum() and not row["gain_long"] and not row["gain_short"]
            if tag in ("BANK",st.WATCH):
                for k, m, flags in [("FILE",ref,actions["FILE"][t::3]), ("BANK",bank,sent)]:
                    if k == tag:
                        continue
                    for r in ev.bootstrap(name,base,own,mask,m,flags):
                        conf.append(dict(tag=tag, versus=k, **r))
            if tag == st.WATCH:
                print(name, tag, row)
    ev.save("transport_locked",counts)
    ev.save("transport_rows",results)
    ev.save("transport_intervals",conf)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
