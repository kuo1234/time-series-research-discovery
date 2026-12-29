"""Freeze, confirmation gate and the single U350 reading.

    final5.py freeze VARIANT UP DOWN     write public/freeze.json (before the new split exists)
    final5.py new                        score the fresh split, write public/gate.json
    final5.py u                          only after a PASS: score U350 once, write public/u.json and tables
"""
import json, sys
from collections import defaultdict
import numpy as np, pandas as pd
import arms5 as A, baseline3 as B3, ro5, versus as VS, vp_common as C

PUB = C.WORK / "public"; ARMS = ("BASE", "PERM", "SCORE", "NUM", "UP", "DOWN")
FILES = ("ro5.py", "arms5.py", "final5.py", "fixed5.py", "new_split.py", "versus.py", "baseline3.py", "gen_synth.py", "n0.py", "propose.py", "vp_common.py")
RULES = dict(
    primary="unsmoothed VUS-PR, equal weight per file, VLM minus BASE",
    gate=["fixed RO CHECK passes all v4 limits, pictures with a missing trace refused by the program",
          "technical failures <= 1% of requests",
          "VLM-BASE, VLM-PERM and VLM-SCORE: 95% interval over bases above 0 and mean above 0 after leaving out any family",
          "share of sent event cells that are lowered <= 5%"],
    attribution="VLM-NUM: interval above 0 supports that the model adds to the aligned references, otherwise the gain is credited to the references",
    u="read once after the gate. STABLE_GAIN needs interval over sources above 0 and every leave-one-source-out mean above 0, for U350 and U279 separately. No retuning afterwards")


def cfg():
    return json.loads((PUB / "freeze.json").read_text())


def verify():
    f = cfg()
    for n, h in f["code"].items():
        assert C.sha_file(C.HERE / n) == h, "changed after freeze: " + n
    return f["variant"], f["up"], f["down"]


def technical(st, var):
    r = [json.loads(l) for l in open(ro5.place(st, var) / "answers.jsonl")]
    return dict(requests=len(r), failed=sum(x["answer"][0] == "!" for x in r), second_attempts=sum(x["attempts"] > 1 for x in r))


def freeze(var, up, down):
    assert not (PUB / "freeze.json").exists() and not (C.WORK / "inputs/synth/confirm").exists() and not (C.WORK / "private/q/u").exists()
    p = json.loads((C.env("V4PLAN") / "protocol.json").read_text()); PUB.mkdir(exist_ok=True)
    C.atomic_bytes(PUB / "freeze.json", C.dump(dict(utc=C.utc(), variant=var, up=up, down=down, cells=ro5.CELLS, floor=ro5.FLOOR, model=p["model"], system=p["system"], prompt=p["prompts"]["odd"], rules=RULES,
                   code={n: C.sha_file(C.HERE / n) for n in FILES}, v4={n: C.sha_file(C.env("V4PLAN") / n) for n in ("batch.py", "suite.py", "pictures.py", "protocol.json")}, v3={n: C.sha_file(C.env("V3CODE") / n) for n in ("render.py", "panels3.py")})))
    print("FROZEN", C.sha_file(PUB / "freeze.json"))


def boot_bases(d, fam, base, seed=6235103, n=10000):
    """Bases resampled within family; series without events are undefined and left out."""
    g = pd.DataFrame(dict(d=100 * d, f=fam, b=base, n=1)).dropna().groupby(["f", "b"]).sum(); r = np.random.Generator(np.random.PCG64(seed)); num, den = np.zeros(n), np.zeros(n); tot = {}
    for f, x in g.groupby(level=0):
        ix = r.integers(0, len(x), (n, len(x))); num += x.d.to_numpy()[ix].sum(1); den += x.n.to_numpy()[ix].sum(1); tot[f] = (x.d.sum(), x.n.sum())
    a, c = map(sum, zip(*tot.values())); lo, hi = np.quantile(num / den, [.025, .975]); drop = {f: (a - u) / (c - v) for f, (u, v) in tot.items()}
    return dict(delta=a / c, lo=lo, hi=hi, drop_min=min(drop.values()), files=int(c))


def new():
    var, up, down = verify(); w, conf = A.run("new", var, up, down); m = pd.read_csv(C.WORK / "private/synth/confirm/manifest.csv").set_index("key").loc[w.index]
    P = {a: boot_bases(w.VLM - w[a], m.family.to_numpy(), m.base.to_numpy()) for a in ARMS}; t, fx = technical("new", var), json.loads((PUB / "fixed.json").read_text())
    ev = {v: conf.get(("event", v), 0) for v in (-1, 0, 1)}
    cond = dict(fixed=fx["passed"], technical=t["failed"] <= .01 * t["requests"], false_lowering=ev[-1] <= .05 * sum(ev.values()), **{"above_" + a: P[a]["lo"] > 0 and P[a]["drop_min"] > 0 for a in ("BASE", "PERM", "SCORE")})
    r = dict(utc=C.utc(), state="PASS" if all(cond.values()) else "STOP_NEW", conditions=cond, means=w.mean().to_dict(), paired=P, cells={f"{a}|{b}": n for (a, b), n in conf.items()}, technical=t, model_adds=bool(P["NUM"]["lo"] > 0 and P["NUM"]["drop_min"] > 0))
    w.assign(family=m.family, base=m.base, variant=m.variant).to_csv(PUB / "new_files.csv", index=False); C.atomic_bytes(PUB / "gate.json", C.dump(json.loads(json.dumps(r, default=float)))); print(json.dumps(r, indent=1, default=float))


def risk(key, e, up, down):
    f = C.load_npz(B3.M2 / "private" / f"{key}.npz"); H = f["M2_NONE"]; y = np.load(B3.U / "private/truth" / f"{key}.npy").astype(int); d = np.flatnonzero(np.diff(np.r_[0, y, 0])); ev = list(zip(d[::2].tolist(), d[1::2].tolist()))
    G = A.change(H, e, up, down)
    return {n: B3.count(B3.p0(X, X), ev, len(y)) for n, X in (("BASE", H), ("VLM", G))}


def u():
    var, up, down = verify(); assert json.loads((PUB / "gate.json").read_text())["state"] == "PASS"
    w, conf = A.run("u", var, up, down); h = pd.read_csv(B3.M2 / "out/historical.csv").set_index("key").loc[w.index]; assert np.abs(w.BASE - h.M2).max() < 1e-9
    P = {}; ok = {"U350": h.overlap >= 0, "U279": h.overlap == 0}
    for s, k in ok.items():
        for a in ARMS: P[f"{s} VLM-{a}"] = VS.boot((w.VLM - w[a])[k], h.source[k])
        P[f"{s} NUM-BASE"] = VS.boot((w.NUM - w.BASE)[k], h.source[k])
    f = h.index.map(VS.names()); rows = []
    for m, b in VS.board().items():
        v = pd.Series(f.map(b), index=h.index)
        if v.notna().all():
            for s, k in ok.items(): rows.append(dict(scope=s, method=m, theirs=v[k].mean(), M2=w.BASE[k].mean(), VLM=w.VLM[k].mean(), **VS.boot((w.VLM - v)[k], h.source[k])))
    pd.DataFrame(rows).sort_values(["scope", "theirs"], ascending=[False, False]).to_csv(PUB / "u_board.csv", index=False)
    act = ro5.actions("u", var); tot = defaultdict(lambda: defaultdict(int))
    for k in w.index:
        for n, c in risk(k, {c: e for c, _, e, *_ in act[k]}, up, down).items():
            for s in ok:
                if ok[s][k]:
                    for q, v in c.items(): tot[f"{s} {n}"][q] += v
    st = lambda r: "STABLE_GAIN" if r["lo"] > 0 and r["drop_min"] > 0 else "NOT_STABLE"
    r = dict(utc=C.utc(), states={s: st(P[f"{s} VLM-BASE"]) for s in ok}, means={s: w[k].mean().to_dict() for s, k in ok.items()}, paired=P, cells={f"{a}|{b}": n for (a, b), n in conf.items()}, technical=technical("u", var), alarms_at_0_1=tot,
             files_changed=int((w.VLM != w.BASE).sum()), up=int((w.VLM > w.BASE + 1e-9).sum()), down=int((w.VLM < w.BASE - 1e-9).sum()))
    s = w.assign(source=h.source, overlap=h.overlap); s.groupby("source")[["BASE", "VLM", "NUM", "PERM"]].mean().assign(files=s.groupby("source").size()).to_csv(PUB / "u_sources.csv")
    C.atomic_bytes(PUB / "u.json", C.dump(json.loads(json.dumps(r, default=float)))); print(json.dumps({k: r[k] for k in ("states", "means", "paired", "cells", "technical")}, indent=1, default=float))


if __name__ == "__main__":
    freeze(sys.argv[2], float(sys.argv[3]), float(sys.argv[4])) if sys.argv[1] == "freeze" else dict(new=new, u=u)[sys.argv[1]]()
