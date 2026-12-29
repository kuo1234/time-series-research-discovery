"""vlm_parallel_v1 proposals (RUN.md sections 2 and 4.1-4.2, SYNTH.md section 3 R_far), agent VP.

    set -a; . $VWORK/env.sh; set +a; $PY -B propose.py {dev,confirm,U}

Reads only the sealed N0 files (A, H, alarms), T, the anonymous key and the input digest of x.
Never reads labels, generator files, file or dataset names, model answers or CLIP results.
Writes the immutable queues private/queue/<stage>/{R,P,R_far}.jsonl, pool.csv and QUEUE_SEAL.json
(chmod 400) BEFORE any model call. Field definitions: FORMATS.md section [VP].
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
CTX = 60
N_TOP, N_HALF, R_MAX = 4, 2, 8
P_MAXDIST, P_MINDIST, P_MAXC, P_MAXSEG = 96, 2, 3, 4
FAR_MAX = 64
ZOOM = 16
PROMPT_VERSION = "vlm_parallel_v1/PROMPTS.md@b88c0550"
ALL_TASKS = ("P", "R")
POOL_COLS = ("task", "key", "unit", "start", "end", "complete", "rank", "in_pool", "selection",
             "sendable", "sent_planned", "reason", "n_primary", "n_spare", "far", "n_cands", "question_id")


# ------------------------------------------------------------------ R (RUN.md section 2)
def tiles(T):
    return [(j, TILE * j, min(T, TILE * j + TILE)) for j in range(math.ceil(T / TILE))]


def tile_rank(a, T):
    """All tiles ranked by max(A) descending, earlier tile first on ties."""
    mx = [float(a[s:e].max()) for _, s, e in tiles(T)]
    return sorted(range(len(mx)), key=lambda j: (-mx[j], j))


def select_tiles(key, a, T):
    """Top 4 complete tiles, then <=2 by SHA from each half (ceil) of the remaining complete tiles
    in ranking order. Returns [(j, selection, rank_position)]."""
    rank = tile_rank(a, T)
    pos = {j: r for r, j in enumerate(rank)}
    full = [j for j in rank if TILE * j + TILE <= T]
    top, rest = full[:N_TOP], full[N_TOP:]
    h = math.ceil(len(rest) / 2)
    out = [(j, "top", pos[j]) for j in top]
    for name, half in (("upper", rest[:h]), ("lower", rest[h:])):
        pick = sorted(half, key=lambda j: (C.sha_key(f"R|{key}|{j}|{C.SALT}"), j))[:N_HALF]
        out += [(j, name, pos[j]) for j in pick]
    assert len(out) <= R_MAX and len({j for j, _, _ in out}) == len(out)
    return out


def view(j):
    """180-point view of tile j: [60j-60, 60j+120) (may extend past the series; drawn as missing)."""
    return (TILE * j - CTX, TILE * j + TILE + CTX)


def overlap(u, v):
    return u[0] < v[1] and v[0] < u[1]


def references(j, T):
    """Reference pool: other complete tile-centred 180-point views of the same file, ordered by
    centre distance then earlier start; greedily take views not overlapping the target view and
    any view already taken: 2 primary, then 2 spare."""
    tv = view(j)
    cand = [i for i in range(math.ceil(T / TILE)) if i != j and view(i)[0] >= 0 and view(i)[1] <= T]
    cand.sort(key=lambda i: (abs(i - j), i))
    taken = []
    for i in cand:
        v = view(i)
        if not overlap(v, tv) and not any(overlap(v, view(t)) for t in taken):
            taken.append(i)
            if len(taken) == 4:
                break
    return taken[:2], taken[2:4]


def order_swap(key, j):
    return C.sha_first_byte(f"order|{key}|{j}|{C.SALT}") % 2 == 1


def display(key, j, refs):
    """B1, B2 in display order (odd first byte of SHA256(order|key|j|62101) swaps)."""
    a, b = refs
    return (b, a) if order_swap(key, j) else (a, b)


def r_questions(key, a, T, base):
    """Returns (questions, pool rows) for one file."""
    sel = {j: (name, r) for j, name, r in select_tiles(key, a, T)}
    rank = tile_rank(a, T)
    pos = {j: r for r, j in enumerate(rank)}
    qs, rows = [], []
    for j, s, e in tiles(T):
        complete = e - s == TILE
        row = dict(task="R", key=key, unit=j, start=s, end=e, complete=int(complete), rank=pos[j],
                   in_pool=int(j in sel), selection=sel.get(j, ("", 0))[0], sendable=0, sent_planned=0,
                   reason="", n_primary=0, n_spare=0, far=0, n_cands="", question_id="")
        if not complete:
            row["reason"] = "incomplete_tile"
        elif j not in sel:
            row["reason"] = "not_selected"
        else:
            prim, spare = references(j, T)
            row.update(n_primary=len(prim), n_spare=len(spare))
            if len(prim) < 2:
                row["reason"] = "no_refs"
            else:
                qid = f"R/{key}/{j}"
                row.update(sendable=1, sent_planned=1, reason="ok", question_id=qid)
                b1, b2 = display(key, j, prim)
                q = dict(base, question_id=qid, task="R", variant="main", key=key, j=j,
                         selection=sel[j][0], rank=pos[j], view=list(view(j)), middle=[s, e],
                         ref_tiles=prim, refs=[list(view(i)) for i in prim],
                         spare_tiles=spare, spares=[list(view(i)) for i in spare],
                         order_swap=order_swap(key, j), B1=list(view(b1)), B2=list(view(b2)),
                         B1_tile=b1, B2_tile=b2, far_eligible=len(spare) == 2)
                qs.append(q)
        rows.append(row)
    return qs, rows


def far_subset(rq):
    """SYNTH.md section 3: questions with two spare references, top <=64 by SHA256(far|qid|62101)."""
    el = [q for q in rq if q["far_eligible"]]
    el.sort(key=lambda q: (C.sha_key(f"far|{q['question_id']}|{C.SALT}"), q["question_id"]))
    out = []
    for q in el[:FAR_MAX]:
        b1, b2 = display(q["key"], q["j"], q["spare_tiles"])
        out.append(dict(q, variant="far", B1=list(view(b1)), B2=list(view(b2)), B1_tile=b1, B2_tile=b2))
    return out


# ------------------------------------------------------------------ P (RUN.md section 4.1-4.2)
def local_maxima(a, s, e):
    """Local maxima of a inside [s,e): plateaus keep their earliest point, neighbours outside the
    segment count as -inf."""
    seg = a[s:e]
    n = len(seg)
    out, t = [], 0
    while t < n:
        u = t
        while u + 1 < n and seg[u + 1] == seg[t]:
            u += 1
        left = seg[t - 1] if t > 0 else -np.inf
        right = seg[u + 1] if u + 1 < n else -np.inf
        if left < seg[t] and right < seg[t]:
            out.append(s + t)
        t = u + 1
    return out


def p_candidates(a, s, e, p):
    """Other local maxima by height desc / time asc, |t-p| <= 96, >= 2 from p and chosen, <= 3."""
    others = [t for t in local_maxima(a, s, e) if t != p and abs(t - p) <= P_MAXDIST]
    others.sort(key=lambda t: (-a[t], t))
    chosen = []
    for t in others:
        if all(abs(t - u) >= P_MINDIST for u in [p] + chosen):
            chosen.append(t)
            if len(chosen) == P_MAXC:
                break
    return chosen


def id_map(key, alarm_id, cands):
    order = sorted(cands, key=lambda t: (C.sha_key(f"id|{key}|{alarm_id}|{t}|{C.SALT}"), t))
    return {f"b{i + 1}": int(t) for i, t in enumerate(order)}


def p_questions(key, a, segs, peaks, base):
    info = []
    for k, ((s, e), p) in enumerate(zip(segs.tolist(), peaks.tolist())):
        assert s <= p < e and a[p] == a[s:e].max() and p == s + int(np.argmax(a[s:e]))
        info.append((k, s, e, p, p_candidates(a, s, e, p)))
    withc = [k for k, *_, c in info if c]
    chosen = sorted(withc, key=lambda k: (C.sha_key(f"P|{key}|{k}|{C.SALT}"), k))[:P_MAXSEG]
    qs, rows = [], []
    for k, s, e, p, c in info:
        row = dict(task="P", key=key, unit=k, start=s, end=e, complete=1, rank="", in_pool=int(k in chosen),
                   selection="sha" if k in chosen else "", sendable=0, sent_planned=0, reason="",
                   n_primary="", n_spare="", far=0, n_cands=len(c), question_id="")
        if not c:
            row["reason"] = "no_candidates"
        elif k not in chosen:
            row["reason"] = "not_selected"
        else:
            qid = f"P/{key}/{k}"
            row.update(sendable=1, sent_planned=1, reason="ok", question_id=qid)
            ids = id_map(key, k, c)
            shown = [p] + c
            q = dict(base, question_id=qid, task="P", variant="main", key=key, alarm_id=k, seg=[s, e],
                     anchor=p, cands=sorted(int(t) for t in c), id_map=ids, ids=sorted(ids),
                     overview_view=[s - CTX, e + CTX], close_view=[min(shown) - ZOOM, max(shown) + ZOOM + 1],
                     zooms={"A": [p - ZOOM, p + ZOOM + 1], **{i: [t - ZOOM, t + ZOOM + 1] for i, t in ids.items()}})
            qs.append(q)
        rows.append(row)
    return qs, rows


# ------------------------------------------------------------------ driver
def keys_for(stage):
    if stage == "U":
        with open(C.env("U_PREV") / "private" / "inputs.csv") as f:
            return [r["key"] for r in csv.DictReader(f)]
    return (WORK / "inputs" / "synth" / stage / "keys_T.txt").read_text().split()


def x_source(stage, key):
    if stage == "U":
        return "U_PREV~V1~sprivate/inputs/" + key + ".npy", C.env("U_PREV") / "private" / "inputs" / (key + ".npy")
    rel = f"inputs/synth/{stage}/T/{key}.npy"
    return rel, WORK / rel


def prompts_digest():
    d = HERE / "prompts"
    if not d.is_dir():
        return None
    files = sorted(p for p in d.rglob("*") if p.is_file())
    return C.sha(b"".join(p.relative_to(d).as_posix().encode() + b"\0" + C.sha_file(p).encode() for p in files)) if files else None


def parse_tasks(stage, arg):
    """Released tasks. U: --tasks is required (R, P or R,P: only tasks that passed their synthetic gate).
    dev/confirm: always both tasks; --tasks may be omitted or must name both."""
    if arg is None:
        if stage == "U":
            raise ValueError("stage U needs --tasks (released tasks only: R, P or R,P)")
        return ALL_TASKS
    t = tuple(sorted({x.strip() for x in arg.split(",") if x.strip()}))
    if not t or any(x not in ALL_TASKS for x in t):
        raise ValueError("--tasks must be R, P or R,P")
    if stage != "U" and t != ALL_TASKS:
        raise ValueError("--tasks may restrict tasks only for stage U")
    return t


def build(stage, keys, n0dir, x_of, outd, synthetic, tasks=ALL_TASKS):
    """Pure queue construction (also used by the tests on temporary stages). Unreleased tasks get
    no questions and no pool rows."""
    R, P, rows = [], [], []
    pdig = prompts_digest()
    for key in keys:
        n0p = n0dir / (key + ".npz")
        f = C.load_npz(n0p)
        a, T = f["a"], int(f["T"])
        rel, xp = x_of(key)
        x = np.load(xp, allow_pickle=False)
        if len(x) != T:
            raise ValueError("x length differs from N0 T: " + key)
        base = dict(stage=stage, prompt_version=PROMPT_VERSION, prompts_digest=pdig, T=T, x_source=rel,
                    input_sha256=C.sha(x.tobytes()), n0_sha256=C.sha_file(n0p))
        rq, rr = r_questions(key, a, T, base) if "R" in tasks else ([], [])
        pq, pr = p_questions(key, a, f["seg__Bi__0.1"], f["peak__Bi__0.1"], base) if "P" in tasks else ([], [])
        R += rq
        P += pq
        rows += rr + pr
    far = far_subset(R) if synthetic else []
    fq = {q["question_id"] for q in far}
    for r in rows:
        if r["task"] == "R" and r["question_id"] in fq:
            r["far"] = 1
    return R, P, far, rows


def jsonl(recs):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in recs).encode()


def pool_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=POOL_COLS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode()


def summary(R, P, far, rows, nkeys):
    def c(task, **kw):
        return sum(1 for r in rows if r["task"] == task and all(r[k] == v for k, v in kw.items()))
    return dict(keys=nkeys, R=len(R), P=len(P), R_far=len(far),
                R_tiles=c("R"), R_complete=c("R", complete=1), R_in_pool=c("R", in_pool=1),
                R_no_refs=c("R", reason="no_refs"), R_far_eligible=sum(q["far_eligible"] for q in R),
                R_sendable_share=(len(R) / c("R", in_pool=1)) if c("R", in_pool=1) else None,
                P_segments=c("P"), P_with_cands=c("P") - c("P", reason="no_candidates"),
                P_in_pool=c("P", in_pool=1),
                P_sendable_share_of_segments=(len(P) / c("P")) if c("P") else None,
                P_cands_hist={str(k): sum(1 for q in P if len(q["cands"]) == k) for k in (1, 2, 3)},
                files_without_R=nkeys - len({q["key"] for q in R}),
                files_without_P=nkeys - len({q["key"] for q in P}))


def write_queue(stage, outd, R, P, far, rows, extra, tasks=ALL_TASKS):
    """Writes only the released tasks' files (R: R.jsonl + R_far.jsonl, P: P.jsonl); an unreleased task
    has no queue file at all, so it cannot be rendered or asked. QUEUE_SEAL records `tasks`."""
    tasks = tuple(sorted(tasks))
    if ("R" not in tasks and (R or far)) or ("P" not in tasks and P):
        raise ValueError("questions for an unreleased task")
    outd.mkdir(parents=True, exist_ok=True)
    if (outd / "QUEUE_SEAL.json").exists():
        raise FileExistsError("queue already sealed")
    files = {}
    parts = []
    if "R" in tasks:
        parts += [("R.jsonl", jsonl(R)), ("R_far.jsonl", jsonl(far))]
    if "P" in tasks:
        parts.append(("P.jsonl", jsonl(P)))
    for name, data in parts + [("pool.csv", pool_csv(rows))]:
        C.atomic_bytes(outd / name, data)
        files[name] = C.sha_file(outd / name)
    s = dict(utc=C.utc(), stage=stage, plan="b88c0550", prompt_version=PROMPT_VERSION, tasks=list(tasks),
             code=C.code_sha(("vp_common.py", "propose.py")), files=files, counts=summary(R, P, far, rows, extra["keys"]),
             **{k: v for k, v in extra.items() if k != "keys"})
    for name in files:
        os.chmod(outd / name, 0o400)
    C.atomic_bytes(outd / "QUEUE_SEAL.json", C.dump(s))
    os.chmod(outd / "QUEUE_SEAL.json", 0o400)
    return s


def run(a):
    stage = a.stage
    n0dir = WORK / "private" / "n0" / stage
    seal = C.check_seal(n0dir / "SEAL.json", WORK / "private")
    keys = keys_for(stage)
    if sorted(f"n0/{stage}/{k}.npz" for k in keys) != sorted(f for f in seal["files"] if f.endswith(".npz")):
        raise ValueError("N0 seal does not cover exactly the stage keys")
    tasks = parse_tasks(stage, a.tasks)
    R, P, far, rows = build(stage, keys, n0dir, lambda k: x_source(stage, k),
                            WORK / "private" / "queue" / stage, stage != "U", tasks)
    s = write_queue(stage, WORK / "private" / "queue" / stage, R, P, far, rows,
                    dict(keys=len(keys), n0_seal_sha256=C.sha_file(n0dir / "SEAL.json")), tasks)
    print(json.dumps(s["counts"], sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("dev", "confirm", "U"))
    ap.add_argument("--tasks", default=None, help="U only (required there): released tasks R, P or R,P")
    run(ap.parse_args())
