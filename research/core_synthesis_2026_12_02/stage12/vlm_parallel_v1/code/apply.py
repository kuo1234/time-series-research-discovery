"""vlm_parallel_v1 apply / replay (RUN.md sections 2-4, PROMPTS.md section 3), agent VP. CPU only.

    set -a; . $VWORK/env.sh; set +a
    CUDA_VISIBLE_DEVICES='' $PY -B apply.py {dev,confirm,U} [--answers PATH]

Inputs: sealed N0 (private/n0/<stage>), sealed queues (private/queue/<stage>), the primary decision
per (question_id, variant) from agent VM's answers_index.csv. Never reads labels or truth.
R: e in {-1,0,+1}; H_m = H + 0.5 * s * w * e once after smoothing (s = std(H, ddof=0) per file and
direction, w = min(1,(l+1)/8,(60-l)/8) inside the tile), thresholds and runs recomputed, peaks from
the original A. Methods N0 (lambda 0), R, R_down, R_up, R_vit, R_perm; synthetic R_near/R_far.
V: whole-segment veto on N0 Bi 0.1 (protected / unprotected) + equal-count ViT control.
P: anchor kept, <= 1 legal candidate added; controls P_all, P_same, P_count. H unchanged.
Writes private/pred/<stage>/<key>.npz (+ far/<key>.npz), action tables and SEAL.json (chmod 400).
"""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vp_common as C

WORK = C.WORK
TILE = C.TILE
LAM = 0.5
RAMP = 8
METHODS = ("N0", "R", "R_down", "R_up", "R_vit", "R_perm")
FAR_METHODS = ("R_near", "R_far")
P_METHODS = ("P", "P_all", "P_same", "P_count")
VALID = ("ok", "abstain_valid")
FAILED = ("invalid", "no_http", "timeout", "other")
R_ENUM = {"b1": ("match", "mismatch", "unsure"), "b2": ("match", "mismatch", "unsure"),
          "extra": ("yes", "no", "unsure")}


def ramp():
    l = np.arange(TILE, dtype=np.float64)
    return np.minimum(np.minimum(1.0, (l + 1) / RAMP), (TILE - l) / RAMP)


W_RAMP = ramp()


# ------------------------------------------------------------------ answers (contract: FORMATS.md [VM]/[VP])
def load_answers(path):
    """answers_index.csv -> {(question_id, variant): (status, parsed dict or None)}.
    Uses a `parsed` JSON column if present, else the per-field columns b1,b2,extra / choice,recovery."""
    out = {}
    if path is None or not Path(path).exists():
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["question_id"], r["variant"])
            if k in out:
                raise ValueError("duplicate primary decision " + str(k))
            st = r["status"]
            if st not in VALID + FAILED:
                raise ValueError(f"unknown status {st!r} for {k}")
            parsed = None
            if "parsed" in r and r["parsed"] not in ("", None):
                parsed = json.loads(r["parsed"])
            elif st in VALID:
                if r.get("task"):
                    is_r = r["task"] in ("R", "FR", "smokeR")
                else:
                    is_r = r["question_id"].startswith(("R/", "FR-"))
                fields = ("b1", "b2", "extra") if is_r else ("choice", "recovery")
                parsed = {x: r[x] for x in fields if r.get(x) not in (None, "")}
            out[k] = (st, parsed)
    return out


def r_decision(ans):
    """-> (status, e, fields). Only {match,match,no} -> -1, {mismatch,mismatch,yes} -> +1."""
    if ans is None:
        return "unsent", 0, None
    st, p = ans
    if st not in VALID:
        return st, 0, None
    if not isinstance(p, dict) or set(p) != set(R_ENUM) or any(p[k] not in v for k, v in R_ENUM.items()):
        return "invalid_schema", 0, None
    if (p["b1"], p["b2"], p["extra"]) == ("match", "match", "no"):
        return st, -1, p
    if (p["b1"], p["b2"], p["extra"]) == ("mismatch", "mismatch", "yes"):
        return st, 1, p
    return st, 0, p


def p_decision(ans, ids):
    """-> (status, chosen id or None, fields). Adds only if choice is a shown ID and recovery=yes."""
    if ans is None:
        return "unsent", None, None
    st, p = ans
    if st not in VALID:
        return st, None, None
    legal = set(ids) | {"none", "unsure"}
    if (not isinstance(p, dict) or set(p) != {"choice", "recovery"} or p["choice"] not in legal
            or p["recovery"] not in ("yes", "no", "unsure")):
        return "invalid_schema", None, None
    if p["choice"] in ids and p["recovery"] == "yes":
        return st, p["choice"], p
    return st, None, p


# ------------------------------------------------------------------ R curves
def bump(H, e_tiles, lam=LAM):
    """H_R = H + lam * s * w * e on tiles with e != 0; everything else copied bit for bit."""
    out = H.copy()
    s = float(np.std(H))
    if lam == 0 or s == 0:
        return out
    for j in np.flatnonzero(e_tiles):
        a, b = TILE * j, TILE * j + TILE
        assert b <= len(H)
        out[a:b] = H[a:b] + lam * s * W_RAMP * float(e_tiles[j])
    return out


def method_fields(nf, n0, e_tiles, m, lam=LAM):
    a = n0["a"]
    out = {"e__" + m: e_tiles.astype(np.int8)}
    for d in C.DIRECTIONS:
        H = bump(n0["H__" + d], e_tiles, lam)
        out[f"H__{m}__{d}"] = H
        out.update(C.alarm_fields(nf, H, a, f"{m}__{d}__"))
        for al in C.ALPHAS:
            s = C.ASTR[al]
            sg, pk = C.runs_at(H, a, n0[f"thr__{d}__{s}"])
            out[f"segq0__{m}__{d}__{s}"] = sg
            out[f"peakq0__{m}__{d}__{s}"] = pk
    return out


def flips(n0, fields, e_tiles, m, key):
    rows = []
    T = len(n0["a"])
    inside = np.zeros(T, bool)
    for j in np.flatnonzero(e_tiles):
        inside[TILE * j:TILE * j + TILE] = True
    for d in C.DIRECTIONS:
        for al in C.ALPHAS:
            s = C.ASTR[al]
            old = n0["H__" + d] > n0[f"thr__{d}__{s}"]
            new = fields[f"H__{m}__{d}"] > fields[f"thr__{m}__{d}__{s}"]
            oq = fields[f"H__{m}__{d}"] > n0[f"thr__{d}__{s}"]
            rows.append(dict(key=key, method=m, d=d, alpha=s, tiles_changed=int((e_tiles != 0).sum()),
                             thr_n0=repr(float(n0[f"thr__{d}__{s}"])), thr_new=repr(float(fields[f"thr__{m}__{d}__{s}"])),
                             on_in=int((new & ~old & inside).sum()), off_in=int((~new & old & inside).sum()),
                             on_out=int((new & ~old & ~inside).sum()), off_out=int((~new & old & ~inside).sum()),
                             oldq_on_in=int((oq & ~old & inside).sum()), oldq_off_in=int((~oq & old & inside).sum()),
                             oldq_on_out=int((oq & ~old & ~inside).sum()), oldq_off_out=int((~oq & old & ~inside).sum()),
                             nseg_n0=len(n0[f"seg__{d}__{s}"]), nseg_new=len(fields[f"seg__{m}__{d}__{s}"])))
    return rows


def r_vit(a, q):
    c = a[q["middle"][0]:q["middle"][1]].max()
    refs = [a[TILE * i:TILE * i + TILE].max() for i in q["ref_tiles"]]
    if all(c > r for r in refs):
        return 1
    if all(c < r for r in refs):
        return -1
    return 0


# ------------------------------------------------------------------ V
def veto(n0, e_R, reviewed):
    """Indices into N0 Bi 0.1 segments: protected / unprotected veto and the equal-count control."""
    T = len(n0["a"])
    neg = np.zeros(T, bool)
    rev = np.zeros(T, bool)
    for j in np.flatnonzero(e_R == -1):
        neg[TILE * j:TILE * j + TILE] = True
    for j in np.flatnonzero(reviewed):
        rev[TILE * j:TILE * j + TILE] = True
    H = n0["H__Bi"]
    prot = H > n0["thr__Bi__0.01"]
    rows, vp, vu, pop = [], [], [], []
    for k, (s, e) in enumerate(n0["seg__Bi__0.1"].tolist()):
        allneg, allrev, touch = bool(neg[s:e].all()), bool(rev[s:e].all()), bool(prot[s:e].any())
        if allneg:
            vu.append(k)
            if not touch:
                vp.append(k)
        if allrev and not touch:
            pop.append(k)
        rows.append(dict(alarm_id=k, start=s, end=e, all_negative=int(allneg), all_reviewed=int(allrev),
                         touches_bi001=int(touch), max_H=repr(float(H[s:e].max()))))
    assert set(vp) <= set(pop)
    ctrl = sorted(sorted(pop, key=lambda k: (float(H[rows[k]["start"]:rows[k]["end"]].max()), rows[k]["start"]))[:len(vp)])
    for r in rows:
        k = r["alarm_id"]
        r.update(veto_protected=int(k in vp), veto_unprotected=int(k in vu), veto_ctrl=int(k in ctrl), population=int(k in pop))
    return np.asarray(vp, np.int64), np.asarray(vu, np.int64), np.asarray(ctrl, np.int64), rows


# ------------------------------------------------------------------ P
def p_methods(n0, pq, answers):
    """Returns ({method: padd [nseg]}, rows). pq: this file's P questions (queue order)."""
    a = n0["a"]
    nseg = len(n0["seg__Bi__0.1"])
    add = {m: np.full(nseg, -1, np.int64) for m in P_METHODS}
    rows = []
    top = {}
    for q in pq:
        k = q["alarm_id"]
        assert [int(x) for x in q["seg"]] == n0["seg__Bi__0.1"][k].tolist() and q["anchor"] == n0["peak__Bi__0.1"][k]
        top[k] = min(q["cands"], key=lambda t: (-a[t], t))
        st, ch, p = p_decision(answers.get((q["question_id"], "main")), q["ids"])
        if ch is not None:
            t = q["id_map"][ch]
            assert t in q["cands"]
            add["P"][k] = t
        add["P_all"][k] = top[k]
        rows.append(dict(question_id=q["question_id"], key=q["key"], alarm_id=k, n_cands=len(q["cands"]),
                         status=st, choice=(p or {}).get("choice", ""), recovery=(p or {}).get("recovery", ""),
                         added=int(ch is not None)))
    n_add = int((add["P"] >= 0).sum())
    for k in np.flatnonzero(add["P"] >= 0):
        add["P_same"][k] = top[int(k)]
    order = sorted(top, key=lambda k: (-a[top[k]], k))[:n_add]
    for k in order:
        add["P_count"][k] = top[k]
    for r in rows:
        for m in P_METHODS:
            r["add_" + m] = int(add[m][r["alarm_id"]])
    return add, rows


def marked(n0, padd):
    pts = n0["peak__Bi__0.1"].tolist() + [int(t) for t in padd if t >= 0]
    assert len(set(pts)) == len(pts)
    return np.asarray(sorted(pts), np.int64)


# ------------------------------------------------------------------ per file
def apply_file(nf, key, n0, rq, pq, fq, answers, synthetic, tasks=("P", "R")):
    """Everything for one key. rq/pq/fq: this key's R, P, R_far queue records. Without R released only
    N0 (lambda 0) is written (no R methods, no V, no far); without P no P fields."""
    if ("R" not in tasks and (rq or fq)) or ("P" not in tasks and pq):
        raise ValueError("questions for an unreleased task")
    methods = METHODS if "R" in tasks else ("N0",)
    T = int(n0["T"])
    a = n0["a"]
    nt = math.ceil(T / TILE)
    e = {m: np.zeros(nt, np.int8) for m in METHODS + FAR_METHODS}
    reviewed = np.zeros(nt, bool)
    arows = []
    for q in rq:
        j = q["j"]
        st, ev, p = r_decision(answers.get((q["question_id"], "main")))
        e["R"][j] = ev
        reviewed[j] = st in VALID and p is not None
        e["R_vit"][j] = r_vit(a, q)
        arows.append(dict(question_id=q["question_id"], key=key, j=j, status=st,
                          b1=(p or {}).get("b1", ""), b2=(p or {}).get("b2", ""), extra=(p or {}).get("extra", ""),
                          e_R=ev, e_R_vit=int(e["R_vit"][j]), far=0, status_far="", e_R_far=""))
    e["R_down"] = np.where(e["R"] == -1, e["R"], 0).astype(np.int8)
    e["R_up"] = np.where(e["R"] == 1, e["R"], 0).astype(np.int8)
    js = sorted(q["j"] for q in rq)
    if js:
        vals = [e["R"][j] for j in js]
        for j, v in zip(js, np.roll(vals, 1)):
            e["R_perm"][j] = v
    perm_single = len(js) == 1
    byj = {r["j"]: r for r in arows}
    for q in fq:
        j = q["j"]
        st, ev, _ = r_decision(answers.get((q["question_id"], "far")))
        e["R_far"][j] = ev
        e["R_near"][j] = e["R"][j]
        byj[j].update(far=1, status_far=st, e_R_far=ev)
    for r in arows:
        r.update(e_R_down=int(e["R_down"][r["j"]]), e_R_up=int(e["R_up"][r["j"]]),
                 e_R_perm=int(e["R_perm"][r["j"]]), perm_single=int(perm_single))
    out = {"T": np.int64(T), "a": a, "tiles_sendable": np.asarray(js, np.int64),
           "perm_no_discrimination": np.bool_(perm_single), "reviewed": reviewed}
    frows = []
    for m in methods:
        f = method_fields(nf, n0, e[m], m, 0.0 if m == "N0" else LAM)
        out.update(f)
        if m != "N0":
            frows += flips(n0, f, e[m], m, key)
    for d in C.DIRECTIONS:                       # lambda 0 must reproduce N0 bit for bit
        assert np.array_equal(out[f"H__N0__{d}"], n0["H__" + d])
        for al in C.ALPHAS:
            s = C.ASTR[al]
            assert out[f"thr__N0__{d}__{s}"] == n0[f"thr__{d}__{s}"]
            assert np.array_equal(out[f"seg__N0__{d}__{s}"], n0[f"seg__{d}__{s}"])
            assert np.array_equal(out[f"peak__N0__{d}__{s}"], n0[f"peak__{d}__{s}"])
    far = None
    if synthetic and "R" in tasks:
        far = {"T": np.int64(T), "tiles_far": np.asarray(sorted(q["j"] for q in fq), np.int64)}
        for m in FAR_METHODS:
            f = method_fields(nf, n0, e[m], m)
            far.update(f)
            frows += flips(n0, f, e[m], m, key)
    vrows, prows = [], []
    if "R" in tasks:
        vp, vu, vc, vrows = veto(n0, e["R"], reviewed)
        out.update({"veto__protected": vp, "veto__unprotected": vu, "veto_ctrl": vc})
        for r in vrows:
            r["key"] = key
    else:
        for k in [k for k in out if k.startswith(("e__", "tiles_", "perm_", "reviewed"))]:
            del out[k]
    if "P" in tasks:
        padd, prows = p_methods(n0, pq, answers)
        for m in P_METHODS:
            out["padd__" + m] = padd[m]
            out["peaks__" + m] = marked(n0, padd[m])
    return out, far, dict(R=arows, P=prows, V=vrows, flips=frows)


def csv_bytes(rows, cols=None):
    buf = io.StringIO()
    cols = cols or (list(rows[0]) if rows else ["empty"])
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode()


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l]


R_COLS = ("question_id key j status b1 b2 extra e_R e_R_down e_R_up e_R_vit e_R_perm perm_single "
          "far status_far e_R_far").split()
P_COLS = ("question_id key alarm_id n_cands status choice recovery added " +
          " ".join("add_" + m for m in P_METHODS)).split()
V_COLS = ("key alarm_id start end all_negative all_reviewed touches_bi001 max_H population "
          "veto_protected veto_unprotected veto_ctrl").split()
F_COLS = ("key method d alpha tiles_changed thr_n0 thr_new on_in off_in on_out off_out "
          "oldq_on_in oldq_off_in oldq_on_out oldq_off_out nseg_n0 nseg_new").split()


def run_stage(stage, keys, n0dir, qdir, answers_path, outd, synthetic, tasks=("P", "R")):
    nf = C.load_nf()
    tasks = tuple(sorted(tasks))
    if (outd / "SEAL.json").exists():
        raise FileExistsError("predictions already sealed")
    n0seal = C.check_seal(n0dir / "SEAL.json", n0dir.parents[1])
    qseal = C.check_seal(qdir / "QUEUE_SEAL.json", qdir)
    if tuple(qseal.get("tasks", ())) != tasks:
        raise ValueError(f"queue was sealed for tasks {qseal.get('tasks')}, apply asked for {list(tasks)}")
    answers = load_answers(answers_path)
    R = read_jsonl(qdir / "R.jsonl") if "R" in tasks else []
    F = read_jsonl(qdir / "R_far.jsonl") if "R" in tasks else []
    P = read_jsonl(qdir / "P.jsonl") if "P" in tasks else []
    qids = {(q["question_id"], "main") for q in R + P} | {(q["question_id"], "far") for q in F}
    qset = {q["question_id"] for q in R + P}
    # any R/P row (every variant, incl. audits) must belong to a queued question of a released task
    stray = [k for k in answers if k[0].startswith(("R/", "P/")) and
             (k[0] not in qset or (k[1] in ("main", "far") and k not in qids))]
    stray += [k for k in answers if k[0].startswith(("R/", "P/")) and k[0].split("/")[1] not in keys]
    if stray:
        raise ValueError(f"answers for questions outside this queue: {stray[:5]}")
    by = {k: ([], [], []) for k in keys}
    for i, lst in enumerate((R, P, F)):
        for q in lst:
            if q["stage"] != stage:
                raise ValueError("queue stage mismatch")
            by[q["key"]][i].append(q)
    outd.mkdir(parents=True, exist_ok=True)
    if synthetic:
        (outd / "far").mkdir(exist_ok=True)
    files, tabs = {}, dict(R=[], P=[], V=[], flips=[])
    for key in keys:
        n0p = n0dir / (key + ".npz")
        n0 = C.load_npz(n0p)
        rq, pq, fq = by[key]
        if any(q["n0_sha256"] != C.sha_file(n0p) for q in rq + pq + fq):
            raise ValueError("queue built from another N0 file: " + key)
        out, far, t = apply_file(nf, key, n0, rq, pq, fq, answers, synthetic, tasks)
        C.atomic_npz(outd / (key + ".npz"), out)
        files[f"{key}.npz"] = C.sha_file(outd / (key + ".npz"))
        if far is not None:
            C.atomic_npz(outd / "far" / (key + ".npz"), far)
            files[f"far/{key}.npz"] = C.sha_file(outd / "far" / (key + ".npz"))
        for k in tabs:
            tabs[k] += t[k]
    tables = []
    if "R" in tasks:
        tables += [("actions_R.csv", tabs["R"], R_COLS), ("veto.csv", tabs["V"], V_COLS), ("flips.csv", tabs["flips"], F_COLS)]
    if "P" in tasks:
        tables.append(("actions_P.csv", tabs["P"], P_COLS))
    for name, rows, cols in tables:
        C.atomic_bytes(outd / name, csv_bytes(rows, cols))
        files[name] = C.sha_file(outd / name)

    def cnt(rows, col):
        out = {}
        for r in rows:
            out[str(r[col])] = out.get(str(r[col]), 0) + 1
        return dict(sorted(out.items()))
    counts = dict(keys=len(keys), R_questions=len(R), P_questions=len(P), R_far_questions=len(F),
                  R_status=cnt(tabs["R"], "status"), R_e=cnt(tabs["R"], "e_R"), R_vit_e=cnt(tabs["R"], "e_R_vit"),
                  R_far_status=cnt([r for r in tabs["R"] if r["far"]], "status_far"),
                  R_far_e=cnt([r for r in tabs["R"] if r["far"]], "e_R_far"),
                  perm_single_files=len({r["key"] for r in tabs["R"] if r["perm_single"]}),
                  P_status=cnt(tabs["P"], "status"), P_added=sum(r["added"] for r in tabs["P"]),
                  P_all_added=sum(r["add_P_all"] >= 0 for r in tabs["P"]),
                  V_segments=len(tabs["V"]), V_protected=sum(r["veto_protected"] for r in tabs["V"]),
                  V_unprotected=sum(r["veto_unprotected"] for r in tabs["V"]),
                  V_ctrl=sum(r["veto_ctrl"] for r in tabs["V"]), V_population=sum(r["population"] for r in tabs["V"]))
    s = dict(utc=C.utc(), stage=stage, plan="b88c0550", lam=LAM, ramp=RAMP, tasks=list(tasks),
             methods=list(METHODS if "R" in tasks else ("N0",)) + (list(P_METHODS) if "P" in tasks else []),
             code=C.code_sha(("vp_common.py", "apply.py")),
             n0_seal_sha256=C.sha_file(n0dir / "SEAL.json"), queue_seal_sha256=C.sha_file(qdir / "QUEUE_SEAL.json"),
             answers_index_sha256=C.sha_file(answers_path) if answers_path and Path(answers_path).exists() else None,
             counts=counts, files=dict(sorted(files.items())))
    for f in files:
        os.chmod(outd / f, 0o400)
    C.atomic_bytes(outd / "SEAL.json", C.dump(s))
    os.chmod(outd / "SEAL.json", 0o400)
    return s


def run(a):
    stage = a.stage
    import propose
    keys = propose.keys_for(stage)
    answers = Path(a.answers) if a.answers else WORK / "private" / "answers" / stage / "answers_index.csv"
    if not answers.exists():
        raise FileNotFoundError("answers_index.csv missing (every question would be unsent)")
    tasks = propose.parse_tasks(stage, a.tasks)
    s = run_stage(stage, keys, WORK / "private" / "n0" / stage, WORK / "private" / "queue" / stage, answers,
                  WORK / "private" / "pred" / stage, stage != "U", tasks)
    print(json.dumps(s["counts"], sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("dev", "confirm", "U"))
    ap.add_argument("--answers", default=None)
    ap.add_argument("--tasks", default=None, help="U only (required there): released tasks R, P or R,P")
    run(ap.parse_args())
