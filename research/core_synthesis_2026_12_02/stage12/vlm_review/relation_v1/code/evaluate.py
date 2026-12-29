"""Score sealed REL1 predictions locally. Does not publish files or pick winners."""
import os
from pathlib import Path
import sys
from protocol import digest, load, predictions, require, write
from metrics import capacity, compare, events, protected_short, score


def relation_rows(plan, ids, votes):
    """Mechanism labels after sealing. Mixed grids remain explicitly ambiguous."""
    rows = []
    for rank, row in enumerate(plan["pool"]):
        i = row["i"]
        p = ids[plan["parents"][i][2]]
        for j, start in enumerate(row["starts"]):
            local = set(ids[start:start+5]) - {0}
            if not local:
                kind = "BG"
            elif not p:
                kind = "FIX"
            elif local == {p}:
                kind = "SAME"
            elif p in local:
                kind = "MIXED"
            else:
                kind = "NEW"
            readings = {}
            for a in ("true", "plain", "sham"):
                pair = votes[i][a]
                readings[a] = "SPLIT" if pair is None else pair[j]
            rows.append(dict(i=i, slot=j, fixed=rank < plan["k"], kind=kind,
                             multi=len(local) > 1, sham_ok=row["sham_ok"], readings=readings))
    return rows


def run(pred, pin, truth, truth_pin, out):
    import numpy as np
    data = load(pred, pin)["files"]
    labels = load(truth, truth_pin)
    require(data.keys() == labels.keys(), "truth roster")
    results = {}
    for k, row in data.items():
        plan = row["plan"]
        parents, pool, limit = plan["parents"], plan["pool"], plan["k"]
        arms = {a: {int(i): x for i, x in marks.items()} for a, marks in row["arms"].items()}
        votes = {int(i): v for i, v in row["votes"].items()}
        require(predictions(plan, votes) == arms, "changed readout")
        path = truth.parent/labels[k]["file"]
        require(digest(path) == labels[k]["sha256"], "label hash mismatch")
        y = np.load(path, allow_pickle=False)
        require(y.ndim == 1 and len(y) == plan["n"], "label dimensions")
        ids, lengths = events(y)
        scores = {}
        for a, marks in {"P0": {}, **arms}.items():
            c, hit, guard = score(ids, lengths, parents, marks)
            scores[a] = dict(summary=c, hits=sorted(hit), long_guard=sorted(guard))
        diffs = {}
        for a, b in [("HEIGHT_GRID", "true_score"), ("plain_score", "true_score"),
                     ("sham_score", "true_score"), ("HEIGHT_GRID", "MICRO"),
                     ("CENTER", "MICRO"), ("MICRO", "true_micro"),
                     ("true_micro", "V4"), ("HEIGHT_GRID", "V4"),
                     ("DIVERSE", "V4"), ("NEAR", "V4"), ("PREFIX", "REFUSE")]:
            diffs[b+"-vs-"+a] = compare(ids, lengths, parents, arms[a], arms[b])
        ceilings = {}
        for name, rows in (("fixed", pool[:limit]), ("reserve", pool)):
            windows = {r["i"]: r["starts"] for r in rows}
            upper, edges = capacity(ids, lengths, parents, windows, limit)
            ceilings[name] = dict(upper=upper, protected=protected_short(
                ids, lengths, parents, windows, arms["HEIGHT_GRID"]), edges={i: sorted(v) for i, v in edges.items()})
        results[k] = dict(scores=scores, contrasts=diffs, capacity=ceilings,
                          relations=relation_rows(plan, ids, votes),
                          lengths=dict(lengths), sham_all=all(r["sham_ok"] for r in pool[:limit]))
    print("PRIVATE SCORE SHA256", write(out, dict(prediction=pin, truth=truth_pin, files=results)))


if __name__ == "__main__":
    os.umask(0o077)
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]))
