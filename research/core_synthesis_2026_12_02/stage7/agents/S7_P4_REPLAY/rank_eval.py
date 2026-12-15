"""Run after rank_freeze.py. All comparisons share the same bootstrap draws."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from evaluate import arms, base, check, keys, labels, measure, width
from rank_freeze import verify, sha

SEED = 202712151230
FIELDS = ["recall","false_windows","normal_segments","gain","loss"]
PAIRS = ["C-A","D-B","B-A","D-C"]
INTERACTION = "(D-B)-(C-A)"


def bootstrap(groups):
    names, index, counts = np.unique(groups,return_inverse=True,return_counts=True)
    n = len(names)
    assert n==286
    w = np.eye(n)[index].T/counts[:,None]
    draws = np.random.default_rng(SEED).integers(n,size=(10000,n))
    boot = np.array([np.bincount(row,minlength=n) for row in draws])/n

    def estimate(x,fields=FIELDS):
        g = w@x
        limits = np.quantile(boot@g,[.025,.975],axis=0)
        return dict(zip(fields,np.vstack((g.mean(0),limits)).T.tolist()))
    return estimate


def values(row,arm):
    gain,loss,normal,false = row["outcomes"][arm][:4]
    hits = len(row["baseline"])+len(gain)-len(loss)
    return [hits,false,normal,len(gain),len(loss)]


def changes(rows,other):
    d = []
    for a,b in zip(rows,other):
        u,v = set(a["baseline"]),set(b["baseline"])
        d.append([len(u-v),len(v-u),int(u!=v),int(a["union"]!=b["union"])])
    return dict(zip(["gain","loss","different_hits","different_union"],np.sum(d,axis=0).tolist()))


def analyze(policy,fixed,data,events,estimate,store):
    ids = sorted(fixed)
    cells,matrices,allrows = {},{},{}
    for c,plans in data.items():
        rows = []
        for entry,s in zip(plans,ids):
            r = entry[policy]
            row = measure(r,events[s])
            row.update(k=len(r["h"]),union=width(r["h"]))
            assert all(x[4]+x[5]==row["union"] for x in row["outcomes"].values())
            rows.append(row)
            store.write((json.dumps([policy,c,s,row],separators=(",",":"))+"\n").encode())
        allrows[c] = rows
        denominators = np.array([[r["n"],r["k"],r["normal"],r["n"],r["n"]] for r in rows])
        raw = {a:np.array([values(r,a) for r in rows]) for a in arms}
        x = {a:100*m/denominators for a,m in raw.items()}
        matrices[c] = x
        stats = {a:dict(counts=dict(zip(FIELDS,raw[a].sum(0).tolist())),percent=estimate(x[a]))
                 for a in arms}
        paired = {}
        for a in arms[1:]:
            refs = ["H0"]
            if ".any." in a:
                refs.append(a.replace(".any.",".last."))
            if a.startswith("peak."):
                refs.append(a.replace("peak.","avg."))
            for ref in refs:
                paired[a+" - "+ref] = estimate(x[a]-x[ref])
        different = sum(e[policy]["swaps"][k+".raw16"]!=e[policy]["swaps"][k+".rank16"]
                        for k in keys for e in plans)
        cells[c] = dict(arms=stats,paired_pp=paired,union=sum(r["union"] for r in rows),
                        windows=sum(r["k"] for r in rows),raw_rank_different=different)
    across = {}
    for a in arms:
        vectors = {p:matrices[p[0]][a][:,:3]-matrices[p[2]][a][:,:3] for p in PAIRS}
        vectors[INTERACTION] = vectors["D-B"]-vectors["C-A"]
        across[a] = {p:estimate(v,FIELDS[:3]) for p,v in vectors.items()}
    diffs = {p:changes(allrows[p[0]],allrows[p[2]]) for p in PAIRS}
    same = [i for i,s in enumerate(ids) if fixed[s]["expert"]=="B0"]
    control = changes(*[[allrows[c][i] for i in same] for c in "BA"])
    control["different_windows"] = sum(set(data["A"][i][policy]["h"])!=set(data["B"][i][policy]["h"])
                                       for i in same)
    if policy=="tail":
        assert [control[k] for k in ("different_windows","different_hits","gain","loss")]==[33,10,44,42]
        assert cells["D"]["raw_rank_different"]==0
    else:
        path = base/"stage7/agents/S7_RUN/phase4_formal/s7_p4_oof_evaluation.json"
        ref = json.loads(path.read_text())["candidate_budget_p1"]["B0"]["per_series"]
        assert all(len(r["baseline"])/r["n"]==ref[s]["event_recall_p1"]
                   for s,r in zip(ids,allrows["A"]))
    return dict(cells=cells,across_pp=across,H0_changes=diffs,control91_B_A=control)


if __name__=="__main__":
    fixed,data,hashes = verify()
    gate,a7,a5 = check()
    events = labels(gate,a7,a5)
    ids = sorted(fixed)
    groups = {r["series"]:r["group"] for r in a7}
    assert all(groups[s]==fixed[s]["group"] for s in ids)
    estimate = bootstrap([groups[s] for s in ids])
    result = dict(seed=SEED,draws=10000,sha256=hashes,experts=Counter(v["expert"] for v in fixed.values()),
                  n=len(ids),groups=len({groups[s] for s in ids}),events=sum(len(events[s]) for s in ids))
    out = "rank_outcomes.jsonl.gz"
    with gzip.GzipFile(out,"wb",mtime=0) as f:
        for policy in ("tail","grid"):
            result[policy] = analyze(policy,fixed,data,events,estimate,f)
    result["sha256"][out] = sha(out)
    Path("RANK_2X2.json").write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")
