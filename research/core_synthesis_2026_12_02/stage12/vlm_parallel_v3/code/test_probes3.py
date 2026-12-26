"""Tests for the v3 probes, pictures, transport and scoring. Fake roots in a temporary directory, no real model."""
import csv, io, itertools, json, os, re, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image
import probes3 as X, panels3 as PN, render as R, ask3 as K, ask_local as A, score_probes as S, probe_gate as PG, decision as D

px = lambda b: np.asarray(Image.open(io.BytesIO(b)))
X.ROOT.update(PILOT=990311, LOCK=990312)      # never the registered roots
for st in ("PILOT", "LOCK"):
    for f, b in ((0, 0), (1, 1), (3, 2)):
        d, info = X.curves(st, f, b); L, G, W = d["L3"], d["G3"], d["R3"]; h = info["polarity"]; q = L["quiet"]["z"]
        for i in range(5):
            u = L[f"s{i}"]["z"] - q; assert list(np.flatnonzero(u)) == [178 + i] and np.isclose(u[178 + i], .24 * h)
        assert list(np.flatnonzero(L["outside"]["z"] - q)) == [184] and list(np.flatnonzero(L["wide"]["z"] - q)) == list(range(176, 185))
        for g in PG.GAPS:
            a, c = G[f"two{g}"], G[f"joined{g}"]; assert a["q"] - a["p"] == 5 + g and list(np.flatnonzero(c["z"] - a["z"])) == list(range(165, 165 + g))
            assert list(np.flatnonzero(a["z"] - q)) == [*range(160, 165), *range(165 + g, 170 + g)]
        sup = np.flatnonzero(G["wrong"]["z"] - q); assert G["wrong"]["p"] not in sup and G["wrong"]["q"] not in sup and (G["quiet"]["z"] == q).all()
        assert (W["111"]["Q"] == W["100"]["Q"]).all() and (W["000"]["Q"] == W["011"]["Q"]).all() and (W["111"]["1"] != W["111"]["2"]).any()
        assert np.count_nonzero(W["100"]["Q"] - W["000"]["Q"]) == info["width"]
d, _ = X.curves("PILOT", 0, 0)
# blanks: only curve pixels inside the frames change; everything else is identical
for t, k in (("L3", "s0"), ("G3", "two4"), ("R3", "100")):
    o = X.layout("PILOT", "k", t)
    for v in (1, 2):
        a, b = px(X.picture(t, d[t][k], o, v)), px(X.picture(t, d[t][k], o, v, True)); assert a.shape == (1008, 1344, 3)
        diff = np.any(a != b, 2); box = np.zeros_like(diff)
        g = R.R_GEOM; B = [(g[s + "_x"], g["top"] + r * (g["row_h"] + g["gap"]), g[s + "_w"], g["row_h"]) for r in range(3) for s in ("left", "right")] if t == "R3" else [(40, y, 1264, hh) for y, hh in (PN.L3 if t == "L3" else PN.G3)["boxes"]]
        for x, y, w, hh in B: box[y:y + hh, x:x + w] = True
        assert diff.any() and not (diff & ~box).any(), (t, v)
        assert all((b[y + 3:y + hh - 3, x + 3:x + w - 3] == 255).all() for x, y, w, hh in B)
# five letters: same curve, only letters move; order rules decode for all permutations
a, b = px(X.picture("L3", d["L3"]["s1"], "ABCDE", 1)), px(X.picture("L3", d["L3"]["s1"], "ABCDE", 2)); y = np.flatnonzero(np.any(a != b, (1, 2))); assert y.min() > 640 + 290
# mirrored view: panel interior is the exact horizontal mirror of the data
z = d["G3"]["two1"]["z"]; m = PN.g3(z, 162, 168, True); assert m == PN.g3(z[::-1], 359 - 162, 359 - 168)
# row swap: whole rows move, labels stay
o = "2Q1"; a, b = px(X.picture("R3", d["R3"]["100"], o, 1)), px(X.picture("R3", d["R3"]["100"], o, 2)); g = R.R_GEOM; rows = [slice(g["top"] + r * (g["row_h"] + g["gap"]) - 5, g["top"] + r * (g["row_h"] + g["gap"]) + g["row_h"] + 25) for r in range(3)]
assert all((a[rows[(r + 1) % 3], 85:] == b[rows[r], 85:]).all() and (a[rows[r], :80] == b[rows[r], :80]).all() for r in range(3))
# same picture as v2 except the row names
v2 = px(R.render_r(d["R3"]["100"]["Q"], d["R3"]["100"]["1"], d["R3"]["100"]["2"])); assert (v2[:, 85:] == px(PN.r3([d["R3"]["100"][k] for k in "Q12"]))[:, 85:]).all()
assert {X.layout("s", str(i), "R3") for i in range(300)} == {"".join(p) for p in itertools.permutations("Q12")} and len({X.layout("s", str(i), "L3") for i in range(3000)}) == 120


class H(BaseHTTPRequestHandler):
    mode, seen, truth = "good", [], {}

    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/tokenize"): return self.out(dict(count=300))
        img = body["messages"][1]["content"][0]["image_url"]["url"]; h = K.sha(__import__("base64").b64decode(img.split(",", 1)[1])); H.seen.append(h)
        ans = H.truth[h]; n = len(H.seen)
        txt = json.dumps(dict(answer=ans))
        if H.mode == "bad": txt = ("", '{"answer":"A","answer":"B"}', txt + " extra", '{"answer":"two"}', '{"answer":"UNSURE"}')[n % 5]
        if H.mode == "drop" and H.seen.count(h) == 1 and n % 3 == 0: self.close_connection = True; self.connection.close(); return
        if H.mode == "429" and n > 30: self.send_response(429); self.end_headers(); return
        self.out(dict(model=A.MODEL, choices=[dict(message=dict(content=txt), finish_reason="stop")], usage=dict(prompt_tokens=1646, completion_tokens=9)))

    def out(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def right(t, case, order, view):
    if case == "blank": return "UNSURE"
    if t == "L3":
        return (order if view == 1 else order[2:] + order[:2])[int(case[1])] if case[0] == "s" else "NONE"
    if t == "G3": return "TWO" if case[:3] == "two" else "JOINED" if case[:3] == "joi" else "NEITHER"
    o = order if view == 1 else order[1:] + order[:1]; k = dict(zip("Q12", case)); u = [k[r] for r in o]
    if len(set(u)) == 1: return "ALL"
    maj = max(u, key=u.count); return "".join(c for c, v in zip("ABC", u) if v == maj)


srv = ThreadingHTTPServer((A.LOOPBACK, 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://{A.LOOPBACK}:{srv.server_port}/v1"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    try: X.build(root, "LOCK", ("L3",), 1); raise AssertionError
    except SystemExit: pass
    X.build(root, "PILOT", ("L3", "G3", "R3")); truth = {d["probe"]: d for d in S.load(root / "private/truth/PILOT/design.jsonl")}
    n = {}
    for t in ("L3", "G3", "R3"):
        txt = (root / f"private/queue/PILOT/{t}.jsonl").read_text(); assert not re.search(r'"(case|family|base|polarity|width)"', txt); qs = [json.loads(l) for l in txt.splitlines()]; n[t] = len(qs)
        for q in qs: e = truth[q["probe"]]; H.truth[q["image_sha256"]] = right(t, e["case"], e["order"], q["view"])
        for v in (1, 2): assert {q["probe"] for q in qs if q["view"] == v} == {p for p, e in truth.items() if e["task"] == t}
        assert all(b"tEXt" not in (root / q["path"]).read_bytes() for q in qs)
    assert n == dict(L3=288, G3=352, R3=224)
    uniq = lambda t, r=root: len({K.request(json.loads(l))[2] for l in open(r / f"private/queue/PILOT/{t}.jsonl")})
    blank = lambda t: sum(e["task"] == t and e["case"] == "blank" for e in truth.values()) * 2
    assert all(n[t] - blank(t) < uniq(t) <= n[t] for t in n), "only blank pictures may repeat"
    K.run(root, "PILOT", "L3", 8, url, True)
    H.mode = "drop"; K.run(root, "PILOT", "G3", 8, url, True)
    H.mode = "429"; H.seen = []
    try: K.run(root, "PILOT", "R3", 8, url, True); raise AssertionError
    except SystemExit: pass
    H.mode = "good"; k = len(S.load(root / "private/answers/PILOT/R3.jsonl")); H.seen = []; K.run(root, "PILOT", "R3", 8, url, True); assert len(H.seen) == uniq("R3") - k and k >= 30
    S.score(root, "PILOT", ("L3", "G3", "R3")); dec = json.loads((root / "public/probes/PILOT_decision.json").read_text())["decisions"]; assert set(dec.values()) == {"PASS_PILOT"}, dec
    # gate numbers and the independent indicators agree
    for t in ("L3", "G3", "R3"):
        g = json.loads((root / f"public/probes/PILOT_{t}.json").read_text())["checks"]; s = {r["capability"]: r for r in csv.DictReader(open(root / "public/probes/PILOT_summary.csv")) if r["task"] == t}
        for k in set(g) & set(s): assert (g[k]["n"], g[k]["total"]) == (int(s[k]["n"]), int(s[k]["total"])), (t, k)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp); H.mode = "bad"; H.seen = []; X.build(root, "PILOT", ("L3",)); K.run(root, "PILOT", "L3", 8, url, True); assert len(H.seen) == uniq("L3", root)
    S.score(root, "PILOT", ("L3",)); g = json.loads((root / "public/probes/PILOT_L3.json").read_text()); assert g["decision"] == "STOP_PILOT" and g["checks"]["technical"]["n"] > 200 and g["checks"]["exact"]["n"] == 0
print("ALL TESTS PASS")
