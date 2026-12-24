"""Open the truth of a sealed probe stage, write probes/<STAGE>_<TASK>.csv, and run the plan's probe_gate unchanged.

    $PY -B score_probes.py {PILOT,LOCK} [--tasks ...]
Also writes per-probe decisions, answer counts and, by whole base inside each family, 10,000 bootstrap draws.
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, probe_gate as PG
from decision import decide

SEED, DRAWS = 6233301, 10000


def load(p):
    return [json.loads(l) for l in open(p)]


def table(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True); cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def indicators(task, dec, stage):
    """Per base: {name: [hits, total]} for the same capabilities the gate counts, plus descriptive extras."""
    o = defaultdict(lambda: [0, 0])

    def c(name, ok):
        o[name][0] += int(bool(ok)); o[name][1] += 1
    act, why = lambda k: dec[k][1], lambda k: dec[k][0]
    if task == "L3":
        for i in range(5):
            c("exact", act(f"s{i}") == i); c(f"slot{i}", act(f"s{i}") == i); c("abstain_or_split", act(f"s{i}") is None)
            c("within1", act(f"s{i}") is not None and abs(act(f"s{i}") - i) <= 1); c("wrong_slot", act(f"s{i}") not in (None, i))
        for k in ("quiet", "outside", "wide"):
            c("negative_choice", act(k) is not None); c(k + "_choice", act(k) is not None)
    elif task == "G3":
        for g in PG.GAPS:
            ok = why(f"two{g}") == "TWO" and why(f"joined{g}") == "JOINED"
            c("gap_pair", ok); c(f"gap{g}_pair", ok); c("two_added", act(f"two{g}") == 1); c("sustained_add", act(f"joined{g}") == 1)
        c("wrong_add", act("wrong") == 1); c("quiet_add", act("quiet") == 1)
    else:
        for n, a, b in (("extra", "111", "100"), ("missing", "000", "011")):
            c(n, act(a) == -1 and act(b) == 1); c(n + "_odd_end", act(b) == 1); c(n + "_same_end", act(a) == -1)
        for k, p in (("110", "1Q"), ("010", "2Q")):
            c("conflict_action", act(k) != 0); c("conflict_relation", why(k) == p)
    return o


def boot(per, fams):
    names = sorted({n for v in per.values() for n in v}); r = np.random.Generator(np.random.PCG64(SEED)); idx = {}
    for f in fams:
        keys = sorted(k for k in per if k[0] == f); idx[f] = (keys, r.integers(0, len(keys), (DRAWS, len(keys))))
    out = {}
    for n in names:
        H, N = np.zeros(DRAWS), np.zeros(DRAWS); fam = {}
        for f, (keys, ix) in idx.items():
            h, t = (np.array([per[k][n][i] for k in keys], float) for i in (0, 1)); H += h[ix].sum(1); N += t[ix].sum(1); fam[f] = (h.sum(), t.sum())
        lo, hi = np.quantile(H / N, (.025, .975)); th, tt = (sum(v[i] for v in fam.values()) for i in (0, 1))
        drop = [(th - v[0]) / (tt - v[1]) for v in fam.values()] if len(fam) > 1 else [float("nan")]
        out[n] = dict(n=int(th), total=int(tt), rate=th / tt, lo=float(lo), hi=float(hi), drop_min=min(drop), drop_max=max(drop))
    return out


def score(root, stage, tasks):
    out, sm, pairs, ans = root / "public/probes", [], [], []
    truth = load(root / "private/truth" / stage / "design.jsonl")
    seal = json.loads((root / "private/queue" / stage / "SEAL.json").read_text()); assert seal["truth_sha256"] == C.sha_file(root / "private/truth" / stage / "design.jsonl")
    ad = root / "private/answers" / stage; dec = {}
    for t in tasks:
        C.check_seal(ad / f"{t}.SEAL.json", ad); by = defaultdict(dict)
        for r in load(ad / f"{t}.index.jsonl"):
            by[r["probe"]][r["view"]] = r
        rows, per = [], defaultdict(dict)
        for d in truth:
            if d["task"] != t: continue
            a, b = by[d["probe"]][1], by[d["probe"]][2]; assert a["order"] == b["order"] == d["order"]
            rows.append({**{k: d[k] for k in ("stage", "task", "family", "base", "case", "order")}, "first": a["code"], "second": b["code"]})
            x = decide(t, PG.decode_field(t, a["code"]), PG.decode_field(t, b["code"]), d["order"]); per[d["family"], d["base"]][d["case"]] = x
            pairs.append({**rows[-1], "polarity": d["polarity"], "width": d["width"] if t == "R3" else "", "relation": x[0], "action": "" if x[1] is None else x[1]})
        table(rows, out / f"{stage}_{t}.csv")
        with open(out / f"{stage}_{t}.csv", encoding="utf-8", newline="") as f:
            g = PG.evaluate(csv.DictReader(f), stage, t)
        C.atomic_bytes(out / f"{stage}_{t}.json", C.dump(g)); dec[t] = g["decision"]
        ind = {k: indicators(t, v, stage) for k, v in per.items()}
        sm += [dict(stage=stage, task=t, capability=n, **v) for n, v in boot(ind, sorted({k[0] for k in per})).items()]
        ans += [dict(stage=stage, task=t, case=c, view=v, answer=a, count=n) for (c, v, a), n in sorted(Counter((r["case"], v, r[k]) for r in rows for v, k in ((1, "first"), (2, "second"))).items())]
        print(g["decision"], t, json.dumps({k: f"{v['n']}/{v['total']}" + ("" if v["passed"] else " FAIL") for k, v in g["checks"].items()}))
    for n, x in (("summary", sm), ("pairs", pairs), ("answer_counts", ans)):
        table(x, out / f"{stage}_{n}.csv")
    C.atomic_bytes(out / f"{stage}_decision.json", C.dump(dict(utc=C.utc(), decisions=dec, answers={t: C.sha_file(ad / f"{t}.SEAL.json") for t in tasks}, queue=C.sha_file(root / "private/queue" / stage / "SEAL.json"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=("PILOT", "LOCK")); ap.add_argument("--tasks", default="L3,G3,R3"); a = ap.parse_args()
    score(C.WORK, a.stage, a.tasks.split(","))
