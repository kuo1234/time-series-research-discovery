"""Precommitted calibration, response and development gate. No held-out optimization."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as pr
from predict import np, world, rules, OUT, METHODS, prev, GROUPS, RISK, pack, atomic

REF = "FILE.ALL.10"


def thresholds(cal):
    rows, _, values = cal
    cuts = {}
    for g, field in (("ALL", None), ("LEN", 2), ("NOISE", 3)):
        keys = np.array([0 if field is None else r[field] for r in rows])
        for key in np.unique(keys):
            q = np.sort(values[keys == key], axis=0)
            n = len(q)
            for level in RISK:
                # ceil((n+1)(1-alpha)), truncated only at the maximum, strict crossing.
                rank = min(n, ((n+1)*(1000-level)+999)//1000)
                cuts[g, int(key), level] = (q[rank-1], n, (n+1-rank)/(n+1))
    return cuts


def getcut(cuts, rows, geo, tag):
    method, group, val = tag.split(".")
    j = METHODS.index(method)
    if group == "FIX":
        return np.full(len(rows), 3.5)
    return np.array([cuts[group, (0 if group == "ALL" else x[2 if group == "LEN" else 3]),
                         int(val)][0][geo, j] for x in rows])


def responses(cuts, data, geo, tag):
    rows, pos, strength = data
    j = METHODS.index(tag.split(".")[0])
    cutoff = getcut(cuts, rows, geo, tag)
    passed = strength[:, geo, j] >= cutoff if ".FIX." in tag else strength[:, geo, j] > cutoff
    return np.where(passed, pos[:, geo, j], -1)


def identities(r, v, old):
    n, events = world.events(r, v)
    eligible = {e for e in events if all(e[0] >= b or e[1] <= a for a, b in world.BOX)}
    known = {e for e in eligible if any(e[0] <= c < e[1] for c in old)}
    return events, eligible-known


def dev_counts(data, positions):
    z = dict(sent=0, long=0, normal=0, normal5=0, clean=0)
    for x, c in zip(data[0], positions, strict=True):
        if c < 0:
            continue
        r, v, _, _, locks = x
        events, remaining = identities(r, v, locks[0][0])
        z["sent"] += 1
        z["clean"] += int(not events)
        z["long"] += int(any(a <= c < b and b-a >= 61 for a, b in remaining))
        z["normal"] += int(not any(a <= c < b for a, b in events))
        z["normal5"] += 5-sum(max(0, min(int(c)+3, b)-max(int(c)-2, a)) for a, b in events)
    return z


def select(work):
    cal = pr.load_panel(work, "cal")
    dev = pr.load_panel(work, "dev")
    cuts = thresholds(cal)
    cutoff_rows = [[*k, n, risk, values.tolist()] for k, (values, n, risk) in cuts.items()]
    atomic(OUT/"thresholds.json", pack(cutoff_rows)+b"\n")
    candidates = [REF]+[f"{name}.{g}.{q}" for name in METHODS[1:] for g in GROUPS for q in (1, 5, 10)]
    # Fix every action before using identities even on development.
    predictions = {k: responses(cuts, dev, 1, k) for k in candidates}
    summary = {k: prev.digest(v.tobytes()) for k, v in predictions.items()}
    atomic(OUT/"dev_actions.json", pack(summary)+b"\n")
    stats = {k: dev_counts(dev, v) for k, v in predictions.items()}
    base = stats[REF]
    def criterion(k):
        z = stats[k]
        acceptable = all(z[c] <= base[c] for c in ("normal", "normal5", "clean"))
        return (not acceptable, -z["long"], z["normal"], z["normal5"], k)
    winner = min(candidates[1:], key=criterion)
    record = dict(ref=REF, chosen=winner, dev_eligible=not criterion(winner)[0],
                  dev=stats, seals={k: prev.digest((OUT/(k+".json")).read_bytes())
                                    for k in ("cal", "dev", "thresholds", "dev_actions")})
    atomic(OUT/"choice.json", pack(record)+b"\n")
    print("control", base, "choice", winner, stats[winner], "eligible", record["dev_eligible"])


if __name__ == "__main__":
    select(Path(sys.argv[1]))
