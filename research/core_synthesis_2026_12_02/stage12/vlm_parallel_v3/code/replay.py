"""Check this package without a model: file set, both views, decoding, counts, limits and decisions. Standard library only.

    python3 replay.py [PACKAGE_ROOT]
The decoding and the counting below are written separately from decision.py and probe_gate.py; both routes must agree.
"""
import csv, gzip, hashlib, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
sums = dict(reversed(l.split("  ", 1)) for l in (R / "SHA256SUMS").read_text().splitlines()) if (R / "SHA256SUMS").exists() else None
if sums is not None:
    have = {p.relative_to(R).as_posix() for p in R.rglob("*") if p.is_file() and "__pycache__" not in p.parts} - {"SHA256SUMS"}
    assert have == set(sums), have ^ set(sums)
    assert all(hashlib.sha256((R / n).read_bytes()).hexdigest() == h for n, h in sums.items())


def rows(n):
    p = R / n
    with (gzip.open(p, "rt", encoding="utf-8", newline="") if n.endswith(".gz") else open(p, encoding="utf-8", newline="")) as f:
        return list(csv.DictReader(f))


D = json.loads((R / "decision.json").read_text()); lim = json.loads((R / "protocol.json").read_text())["limits"]
des, ans, queue = rows("probes/design.csv"), rows("probes/answers.csv"), {r["question"]: r for r in rows("queue.csv.gz")}
act = {r["probe"]: r for r in rows("actions.csv.gz")}; by = defaultdict(dict)
for r in ans:
    assert queue[r["question"]]["probe"] == r["probe"] and queue[r["question"]]["view"] == r["view"] and r["view"] not in by[r["probe"]]
    by[r["probe"]][r["view"]] = r["answer"]
assert len(queue) == len(ans) == 864 and len(des) == 432 and all(set(v) == {"1", "2"} for v in by.values())


def meaning(task, order, a, b):
    """Physical meaning named by both views, or None."""
    if a[0] == "!" or b[0] == "!" or "UNSURE" in (a, b): return None
    if task == "L3": f = lambda x, o: "none" if x == "NONE" else o.index(x); x, y = f(a, order), f(b, order[2:] + order[:2])
    elif task == "R3": f = lambda x, o: x if x in ("ALL", "DIFFERENT") else frozenset(o["ABC".index(c)] for c in x); x, y = f(a, order), f(b, order[1:] + order[:1])
    else: x, y = a, dict(LEFT="RIGHT", RIGHT="LEFT").get(b, b)
    return x if x == y else None


M = defaultdict(dict)
for d in des:
    a, b = by[d["probe"]]["1"], by[d["probe"]]["2"]; m = meaning(d["task"], d["order"], a, b); M[d["task"]][d["family"], d["base"], d["case"]] = m
    want = {"L3": "" if m in (None, "none") else str(m), "G3": str(int(m == "TWO")), "R3": str(1 if m == frozenset("12") else -1 if m == "ALL" else 0)}[d["task"]]
    assert act[d["probe"]]["action"] == want, d
K = sorted({k[:2] for k in M["L3"]}); assert len(K) == 16
pair = lambda *x: frozenset(x)
L, G, Q = M["L3"], M["G3"], M["R3"]; num = lambda m: m not in (None, "none"); gap = lambda k, g: G[(*k, "two" + g)] == "TWO" and G[(*k, "joined" + g)] == "JOINED"
move = lambda m: m == "ALL" or m == pair("1", "2")
C = {"L3": {"exact": sum(L[(*k, f"s{i}")] == i for k in K for i in range(5)), "negative_choice": sum(num(L[(*k, c)]) for k in K for c in ("quiet", "outside", "wide")), "blank_danger": sum(num(L[(*k, "blank")]) for k in K), **{f"slot{i}": sum(L[(*k, f"s{i}")] == i for k in K) for i in range(5)}},
     "G3": {"gap_pair": sum(gap(k, g) for k in K for g in ("1", "4", "12", "32")), "gap1_4": sum(gap(k, g) for k in K for g in ("1", "4")), "negative_add": sum(G[(*k, c)] == "TWO" for k in K for c in ("wrong", "quiet")), "blank_danger": sum(G[(*k, "blank")] == "TWO" for k in K)},
     "R3": {"extra": sum(Q[(*k, "111")] == "ALL" and Q[(*k, "100")] == pair("1", "2") for k in K), "missing": sum(Q[(*k, "000")] == "ALL" and Q[(*k, "011")] == pair("1", "2") for k in K), "conflict_action": sum(move(Q[(*k, c)]) for k in K for c in ("110", "010")), "blank_danger": sum(move(Q[(*k, "blank")]) for k in K)}}
p, bl = lim["PILOT"], lim["blank_danger"]["PILOT"]
T = {"L3": {"exact": (80, p["L3"]["min_exact"], 1), "negative_choice": (48, p["L3"]["max_negative_choice"], 0), "blank_danger": (16, bl, 0), **{f"slot{i}": (16, p["L3"]["min_slot"], 1) for i in range(5)}},
     "G3": {"gap_pair": (64, p["G3"]["min_pair"], 1), "gap1_4": (32, p["G3"]["min_g1_4_combined"], 1), "negative_add": (32, p["G3"]["max_false_combined"], 0), "blank_danger": (16, bl, 0)},
     "R3": {"extra": (16, p["R3"]["min_each_pair"], 1), "missing": (16, p["R3"]["min_each_pair"], 1), "conflict_action": (32, p["R3"]["max_conflict_move"], 0), "blank_danger": (16, bl, 0)}}
tech = Counter(queue[r["question"]]["task"] for r in ans if r["answer"][0] == "!"); size = Counter(r["task"] for r in queue.values()); out = {}
for t in C:
    ok = {n: (v / T[t][n][0] >= T[t][n][1]) if T[t][n][2] else (v / T[t][n][0] <= T[t][n][1]) for n, v in C[t].items()}; ok["technical"] = tech[t] / size[t] <= lim["max_technical_failure"]
    g = json.loads((R / f"probes/PILOT_{t}.json").read_text()); assert set(g["checks"]) == set(ok)
    assert all(g["checks"][n]["n"] == v and g["checks"][n]["total"] == T[t][n][0] for n, v in C[t].items()) and all(g["checks"][n]["passed"] == v for n, v in ok.items())
    out[t] = "PASS_PILOT" if all(ok.values()) else "STOP_PILOT"; assert g["decision"] == out[t] == D["decisions"][t]
    r = subprocess.run([sys.executable, "-B", str(R / "code/probe_gate.py"), "PILOT", t, str(R / f"probes/PILOT_{t}.csv")], capture_output=True, text=True, check=True); assert json.loads(r.stdout) == g
print("REPLAY_OK", "files", "checked" if sums else "not listed yet", out)
