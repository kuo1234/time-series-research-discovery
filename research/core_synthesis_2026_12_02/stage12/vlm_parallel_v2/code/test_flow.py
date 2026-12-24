"""Parser matrix, read-out rules, additions, and complete fake-server runs in a temporary directory. No real model."""
import itertools, json, os, shutil, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import vp_common as C, vlm2 as V, apply2 as P2, propose as pr, zoom as Z, questions as Q, ask2, ask_local as A, gen_synth as g, n0 as N

# ---- parser: every legal combination, and illegal text
def combos(t, ids=()):
    p = V.schema(t, ids)["properties"]; return [dict(zip(p, v)) for v in itertools.product(*[x["enum"] for x in p.values()])]
r2 = combos("R2"); hot = [o for o in r2 if V.action(o, "R2")]
assert len(r2) == 3 * 3 * 3 * 6 and len(hot) == 5 and sum(V.action(o, "R2") == -1 for o in hot) == 1
assert all(o["context"] == "agree" and o["b1"] == o["b2"] for o in hot) and not V.action(dict(context="agree", b1="match", b2="match", change="extra"), "R2")
assert sum(V.action(o, "G") for o in combos("G")) == 1 and sum(V.action(o, "R1") != 0 for o in combos("R1")) == 2
m = {"b1": 7, "b2": 9}; assert sorted(V.action(o, "L", m) for o in combos("L", ["b1", "b2"]) if V.action(o, "L", m) is not None) == [7, 9]
st = lambda o, t, ids=(): V.parse_text(json.dumps(o), t, ids)[1]
assert st(dict(choice="none", recovery="no"), "L", ["b1"]) == "ok" and st(dict(choice="none", recovery="yes"), "L", ["b1"]) == "contradiction" and st(dict(choice="unsure", recovery="unsure"), "L", ["b1"]) == "abstain"
assert st(dict(anchor="credible", gap="sustained", candidate="supported"), "G") == "contradiction" and st(dict(anchor="credible", gap="sustained", candidate="unsupported"), "G") == "ok"
good = json.dumps(dict(choice="b1", recovery="yes"))
for bad in ("", "x", good + " done", '{"choice":"b1","choice":"b1","recovery":"yes"}', '{"choice":"b2","recovery":"yes"}', '{"choice":"b1"}', good[:-3], '["b1"]', '{"choice":"b1","recovery":"yes","x":"y"}', '{"choice":1,"recovery":"yes"}'):
    assert V.parse_text(bad, "L", ["b1"])[1] == "invalid", bad
assert "b1, b2" in V.user_text("L", ["b1", "b2"]) and "{ids}" not in V.user_text("L", ["b1"])

# ---- R read-outs
nf = C.load_nf(); r = np.random.default_rng(3)
assert P2.pick(np.array([0, 0, 0, 0, 5, 0, 0, 0, 0, 9.]), [(3, 10)], [4], "Amax").tolist() == [9] and P2.pick(np.array([0, 0, 0, 0, 5, 0, 0, 0, 0, 9.]), [(3, 10)], [4], "Anchor").tolist() == [4]
b = np.zeros(20); b[[4, 12]] = 3; b[17] = 8; assert P2.pick(b, [(2, 16)], [4, 12], "Anchor").tolist() == [4] and P2.pick(b, [(2, 6), (8, 18)], [4], "Anchor").tolist() == [4, 17] and P2.pick(b, [(6, 11)], [4], "Anchor").tolist() == [6]
for T in (300, 1234):
    n0 = C.curves(nf, r.random(T) ** 6); nt = -(-T // 60); full = [j for j in range(nt) if j * 60 + 60 <= T]
    P2.readouts(nf, n0, np.zeros(nt, int), "x")
    for _ in range(30):
        e = np.zeros(nt, int); e[full] = r.integers(-1, 2, len(full)); o = P2.readouts(nf, n0, e, "x"); down = (e < 0).any() and not (e > 0).any()
        for d, s in itertools.product(C.DIRECTIONS, ("0.1", "0.01", "0.001")):
            q0, q2, qG = (float(o[f"thr__x__{d}__{q}__{s}"]) for q in P2.QS); assert qG == (max(q0, q2) if down else q2) and q0 == n0[f"thr__{d}__{s}"]
            if down:
                on = np.zeros(T, bool)
                for a0, b0 in o[f"seg__x__{d}__qG__{s}"]: on[a0:b0] = True
                assert not (on & ~(n0["H__" + d] > q0)).any()
            for q in P2.QS: assert all(a0 <= p < b0 for (a0, b0), p in zip(o[f"seg__x__{d}__{q}__{s}"], o[f"peak__x__{d}__{q}__Anchor__{s}"]))
const = C.curves(nf, np.ones(300)); assert all(len(const[f"seg__{d}__0.1"]) == 0 for d in C.DIRECTIONS); P2.readouts(nf, const, np.array([1, -1, 0, 0, 0]), "x")

# ---- additions
A0 = np.zeros(400); seg = [(10, 60), (80, 90), (100, 180), (200, 380)]; pk = [20, 85, 150, 300]
n0 = {"T": np.int64(400), "a": A0, "seg__Bi__0.1": np.array(seg), "peak__Bi__0.1": np.array(pk)}
def rec(i, top, sc, z30=None): return dict(alarm_id=i, how="top", in_v1_budget=0, seg=list(seg[i]), anchor=pk[i], I=[0, 0], Z60=dict(top=top, score=sc, best_any=pk[i] + 3, best_far=pk[i] + 4), Z30=dict(top=top[::-1], score=sc, **(z30 or {})), Z240=dict(top=[], score=[]), A=dict(top=[], score=[]))
rows = [rec(0, [30, 40], [.9, .2]), rec(1, [88], [.8]), rec(2, [110, 120], [.95, .1], dict(best_any=111, best_far=111)), rec(3, [], [])]
o, tab = P2.p_file(n0, rows, {0: 1, 1: 0, 2: 0}, {0: 40}); add = lambda m: {i: int(t) for i, t in enumerate(o["padd__" + m]) if t >= 0}
assert add("G") == {0: 30} and add("GL") == {0: 40} and add("Z_count") == {2: 110} and add("Z_one") == {2: 110} and add("Z_all") == {0: 30, 1: 88, 2: 110} and add("A_all") == {}
assert add("Z_strata") == {0: 30} and add("Z30_same") == {0: 30} and add("Z60_dense_same") == {0: 24} and add("Z30_all") == {0: 40, 1: 88, 2: 120}
assert tab[0]["L_changed"] == 1 and tab[0]["fallback"]["Z30_same"] == 1 and not any(x["exchangeable"] for x in tab) and o["peaks__One_Z30"].tolist() == [20, 85, 111, 300] and o["peaks__One_Z60"].tolist() == [23, 88, 153, 303]
o, _ = P2.p_file(n0, rows, {0: 1, 1: 0, 2: 0}, {0: None}); assert (o["padd__GL"] == o["padd__G"]).all()
o, _ = P2.p_file(n0, rows, {0: 0, 1: 0, 2: 0}, {}); assert (o["padd__G"] < 0).all() and (o["padd__Z_count"] < 0).all()

# ---- complete fake runs
SEEN, MODE = [], dict(m="ok")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/tokenize"): return self.send(200, dict(count=10))
        SEEN.append(b); n = len(SEEN); p = b["response_format"]["json_schema"]["schema"]["properties"]; x = V.sha(b["messages"][1]["content"][0]["image_url"]["url"] + b["messages"][1]["content"][1]["text"])
        o = {k: v["enum"][int(x[4 * i:4 * i + 4], 16) % len(v["enum"])] for i, (k, v) in enumerate(p.items())}
        if "anchor" in o and int(x[:2], 16) < 160: o = dict(anchor="credible", gap="returned", candidate="supported")
        t = json.dumps(o)
        if MODE["m"] == "mixed":
            if n % 11 == 0: self.connection.close(); return
            if n % 13 == 0: return self.send(500, dict(e=1))
            if n % 7 == 0: t = t[:-4]
        self.send(200, dict(model=A.MODEL, choices=[dict(message=dict(content=t), finish_reason="stop")], usage=dict(prompt_tokens=1356, completion_tokens=9)))
    def send(self, c, o):
        d = json.dumps(o).encode(); self.send_response(c); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
srv = ThreadingHTTPServer((A.LOOPBACK, 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://{A.LOOPBACK}:{srv.server_port}/v1"
tmp = Path(tempfile.mkdtemp()); assert not str(tmp).startswith(str(C.WORK)); real = C.WORK
for mod in (pr, C): mod.WORK = tmp
D = g.build("dev", 990003, 1); D["split"] = "dev"; g.write(D, tmp); keys = pr.keys_for("dev"); nd = tmp / "private/n0/dev"; nd.mkdir(parents=True)
for k in keys:
    x = np.load(tmp / f"inputs/synth/dev/T/{k}.npy"); a = np.abs(np.r_[0, np.diff(x)]) + .02 * r.random(len(x)); C.atomic_npz(nd / f"{k}.npz", C.curves(nf, a))
C.atomic_bytes(nd / "SEAL.json", C.dump(dict(files={f"n0/dev/{k}.npz": C.sha_file(nd / f"{k}.npz") for k in keys})))
Z.plan("dev", tmp); zd = tmp / "private/zoom/dev"; zd.mkdir(parents=True); by = {}
for s in Z.jsonl(tmp / "private/pseg/dev/segments.jsonl"): by.setdefault(s["key"], {}).update({f"W{w}__{s['alarm_id']}": r.random(s["I"][1] - s["I"][0]) for w in Z.WS})
for k, v in by.items(): C.atomic_npz(zd / f"{k}.npz", v)
Z.seal(zd, [f"{k}.npz" for k in by]); Z.cands("dev", tmp)
Q.main("R", "dev", tmp, 4); Q.main("P", "dev", tmp, 4)
q = Q.queue_of(tmp, "dev", "R"); im = {(x["task"], x["question_id"]): x["image_sha256"] for x in q}; assert all(im["R2", k] == v for (t, k), v in im.items() if t == "R1")
for x in q + Q.queue_of(tmp, "dev", "P"): assert not {"variant_label", "family", "score", "expected", "kind"} & set(x)
fl = {x["key"]: x for x in Q.queue_of(tmp, "dev", "P") if x["task"] == "FL"}; ans = {x["key"]: x for x in D["FL"]}
for a0, b0 in itertools.combinations(fl, 2):
    if ans[a0]["group"] == ans[b0]["group"] and ans[a0]["cands"] == ans[b0]["cands"]: assert fl[a0]["id_map"] == fl[b0]["id_map"]
try: ask2.run("R", "dev", tmp, 8, url); raise SystemExit("sent without GPU_OK")
except SystemExit as e: assert "GPU_OK" in str(e)
ask2.run("R", "dev", tmp, 8, url, True); n = len(SEEN); ask2.run("R", "dev", tmp, 8, url, True); assert len(SEEN) == n == len(q)
MODE["m"] = "mixed"; ask2.run("P", "dev", tmp, 8, url, True); MODE["m"] = "ok"
rec = Z.jsonl(tmp / "private/answers/dev/P.jsonl"); ix = Q.index_of(tmp, "dev", "P"); assert {x["status"] for x in ix} >= {"invalid", "other"} and any(x["attempts"] == 2 for x in ix)
assert all(x["action"] == 0 for x in ix if x["task"] == "G" and x["status"] in V.TECH) and len(rec) == sum(x["attempts"] for x in ix)
Q.main("L", "dev", tmp, 4); lq = Q.queue_of(tmp, "dev", "L"); assert lq and {x["question_id"] for x in lq} == {x["question_id"] for x in ix if x["task"] == "G" and x["action"] == 1 and len(x["cands"]) > 1}
ask2.run("L", "dev", tmp, 8, url, True); Q.main("audit", "dev", tmp, 4); ask2.run("audit", "dev", tmp, 8, url, True)
au = Q.index_of(tmp, "dev", "audit"); assert {(x["task"], x["variant"]) for x in au} == {(t, v) for t, w in (("R2", "swap"), ("G", "mirror"), ("L", "cycle")) for v in ("repeat", w)}
main_ = {(x["task"], x["question_id"]): x for b in ("R", "P", "L") for x in Q.index_of(tmp, "dev", b)}
assert all(x["action"] == main_[x["task"], x["question_id"]]["action"] for x in au if x["variant"] == "repeat" and main_[x["task"], x["question_id"]]["status"] not in V.TECH)
Q.main("smoke", "dev", tmp, 4); ask2.run("smoke", "dev", tmp, 8, url, True)
P2.main("R", "dev", tmp); P2.main("P", "dev", tmp)
z = C.load_npz(tmp / f"private/pred_r/dev/{keys[0]}.npz"); assert {k.split("__")[1] for k in z if k.startswith("H__")} == {*P2.R_METHODS, "R1"}
if os.environ.get("KEEP_TREE"): shutil.copytree(tmp, os.environ["KEEP_TREE"])
# resumption: a damaged run continues with the unanswered questions only; other prompts are refused
d = tmp / "private/answers/dev"; full = (d / "R.jsonl").read_text().splitlines()
for f in ("R.SEAL.json", "R.jsonl", "R.index.jsonl"): os.chmod(d / f, 0o600); (d / f).unlink()
(d / "R.jsonl").write_text("\n".join(full[:20]) + "\n"); n = len(SEEN); ask2.run("R", "dev", tmp, 8, url, True); assert len(SEEN) - n == len(q) - 20
for f in ("R.SEAL.json", "R.index.jsonl"): os.chmod(d / f, 0o600); (d / f).unlink()
V.PROMPT_VERSION += "x"
try: ask2.run("R", "dev", tmp, 8, url, True); raise SystemExit("mixed settings accepted")
except SystemExit as e: assert "other settings" in str(e)
C.WORK = real; subprocess_ok = True
for p in tmp.rglob("*"): os.chmod(p, 0o700)
shutil.rmtree(tmp); srv.shutdown(); print("flow tests PASS", len(SEEN), "fake requests")
