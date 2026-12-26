"""Frozen ADD1 vs HEIGHT confirmation on new synthetic panels, M2 only.

    confirm.py freeze SPEC      hash code, models, prompts and rules; must precede any panel input
    confirm.py generate         inputs and separate truth of every panel
    confirm.py encode M2_ROOT   frozen M2 scores, Bi .1 boxes and P0
    confirm.py send             V0 questions; one seal per panel
    confirm.py score            opens truth only when every panel is sealed
Every step resumes from finished files and first verifies the freeze.
"""
import csv
from collections import Counter, defaultdict
import fcntl
import hashlib
import importlib.metadata as meta
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SMOOTH, ALPHA = ("NONE", "Bi", "CAP240"), ("0.1", "0.01", "0.001")
ARMS = ("KEEP", "M4", "ADD1", "HEIGHT")
SAFE = ("LOCK", "LONG_HIT", "LONG_COVER", "EXTRA")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def code_hashes():
    work = Path(os.environ["VWORK"])
    out = {}
    for name, d in (("local2", HERE), ("legacy_p1", work/"p1"), ("legacy_code", work/"code")):
        for p in sorted([*d.glob("*.py"), *d.glob("*.sh")]):
            out[f"{name}/{p.name}"] = digest(p)
    return out


def freeze(spec):
    import dev_views as D
    assert not Path("freeze.json").exists() and not any(Path(p).exists() for p in read(spec)["panels"])
    D.setup("M2")
    cfg = D.F.K.B4.CFG
    m2 = Path(os.environ["M2_ROOT"])
    clip = [digest(p) for p in Path(os.environ["CLIP_SNAPSHOT"]).glob("*.safetensors")]
    assert len(clip) == 1
    D.U.save(Path("freeze.json"), **read(spec), files_sha256=code_hashes(), caps=D.F.CAP,
             prompts_sha256=hashlib.sha256(json.dumps(cfg["prompts"], sort_keys=True).encode()).hexdigest(),
             model=cfg["model"], m2_manifest_sha256=digest(m2/"SEAL.sha256"), clip_sha256=clip[0],
             packages={k: meta.version(k) for k in ("numpy", "scipy", "pandas", "torch", "open_clip_torch", "matplotlib")})
    print("FROZEN", digest("freeze.json"))


def frozen():
    spec = read("freeze.json")
    assert digest("freeze.json") == os.environ["FREEZE_SHA256"]
    assert spec["files_sha256"] == code_hashes()
    return spec


# ---------------------------------------------------------------- inputs
def generate(spec):
    import synth1 as S
    G = S.G
    todo = [p for p in spec["panels"] if not (Path(p)/"inputs.json").exists()]
    if not todo:
        return
    assert todo == list(spec["panels"]) and not any(Path(p).exists() for p in todo)
    old = list((S.W/"inputs/synth").glob("*/T/*.npy"))
    assert len(old) >= 1568
    past = {G.digest(x, n) for p in old for x in [np.load(p)] for n in (None, 6)}
    for stage in list(S.BATCH):
        for f in range(4):
            for b in range(S.BATCH[stage][1]):
                for n in (20, 60):
                    u, noise, *_ = S.mother(stage, f, b, n)
                    past.update(G.digest(u["mother"]+noise, k) for k in (None, 6))
    for d in os.environ["PRIOR"].split(":"):
        for name in ("bases", "roster"):
            with (Path(d)/"truth"/(name+".csv")).open() as inp:
                for r in csv.DictReader(inp):
                    past.update((r["exact"], r["rounded"]))
    seen, bases = set(), set()                  # an untouched variant may equal its own mother
    for panel, c in spec["panels"].items():
        S.BATCH[c["kind"]] = (c["root"], c["groups"], "confirm")
        out = Path(panel)
        (out/"inputs").mkdir(parents=True)
        (out/"truth").mkdir()
        rows, events = [], []
        rng = G.rng(c["root"], 255, 255, 255, 2)
        for f in range(4):
            for b in range(c["groups"]):
                data, _, mothers = S.series(c["kind"], f, b)
                assert sorted(data) == sorted(spec["variants"])
                for i, n in enumerate((20, 60)):
                    u, noise, *_ = S.mother(c["kind"], f, b, n)
                    m = u["mother"]+noise
                    h = {G.digest(m), G.digest(m, 6)}
                    assert mothers[i] in h and not h & (past | bases)
                    bases |= h
                for v, (x, ev) in data.items():
                    key = "d2-"+rng.bytes(8).hex()
                    h = {G.digest(x), G.digest(x, 6)}
                    assert np.isfinite(x).all() and len(x) >= 480 and not h & (past | seen)
                    seen |= h
                    y = np.zeros(len(x), bool)
                    for a, z, kind in ev:
                        assert 0 <= a < z <= len(x)
                        y[a:z] = True
                        events.append(dict(key=key, start=int(a), end=int(z), kind=kind))
                    assert [tuple(r) for r in G.runs(y)] == [(a, z) for a, z, _ in ev]
                    np.save(out/"inputs"/(key+".npy"), x)
                    rows.append(dict(key=key, family=f, base=b, variant=v, T=len(x),
                                     mother=mothers[int(v.startswith("D"))]))
        assert len(rows) == len({r["key"] for r in rows}) == 56*c["groups"]
        for name, t in (("roster", rows), ("events", events)):
            with (out/"truth"/(name+".csv")).open("x") as fh:
                w = csv.DictWriter(fh, list(t[0]))
                w.writeheader()
                w.writerows(t)
        hashes = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
        tmp = out/"inputs.tmp"
        tmp.write_text(json.dumps(dict(root=c["root"], files=len(rows), hashes=hashes), sort_keys=True))
        tmp.rename(out/"inputs.json")
        print("GENERATED", panel, len(rows), "series", digest(out/"inputs.json"), flush=True)


def encode(spec, root):
    import score_u as U
    todo = [p for p in spec["panels"] if not (Path(p)/"M2/seal.json").exists()]
    if not todo:
        return
    import dev_scores as E
    import torch
    assert digest(root/"SEAL.sha256") == spec["m2_manifest_sha256"]
    E.guard()
    with torch.inference_mode():
        project = E.m2(root)
        for panel in todo:
            seal = read(Path(panel)/"inputs.json")
            out = Path(panel)/"M2"
            out.mkdir(exist_ok=True)
            hashes = {}
            for name in sorted(k for k in seal["hashes"] if k.startswith("inputs/")):
                path = Path(panel)/name
                assert digest(path) == seal["hashes"][name]
                result = out/(path.stem+".npz")
                if not result.exists():
                    E.guard()
                    x = np.load(path)
                    d = project(x)
                    assert d.shape == x.shape and np.isfinite(d).all()
                    b = U.readout(U.smooth(d, "Bi"), d, (), "Bi", {})["0.1"]
                    tmp = result.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez(f, d=d, P0=np.asarray(b, dtype="<i8").reshape(-1, 3))
                    tmp.rename(result)
                hashes[path.stem] = digest(result)
            assert len(hashes) == seal["files"]
            U.save(out/"seal.json", inputs=digest(Path(panel)/"inputs.json"), files=hashes)
            print("ENCODED", panel, len(hashes), digest(out/"seal.json"), flush=True)


# ---------------------------------------------------------------- questions
def attach(panel):
    import dev_views as D
    base = Path(panel).resolve()

    def series(st):
        assert st == "M2"
        seal, inputs = read(base/"M2/seal.json"), read(base/"inputs.json")
        assert seal["inputs"] == digest(base/"inputs.json") and len(seal["files"]) == inputs["files"]
        src = []
        for key, h in sorted(seal["files"].items()):
            x, y = base/"inputs"/(key+".npy"), base/"M2"/(key+".npz")
            assert digest(x) == inputs["hashes"]["inputs/"+x.name] and digest(y) == h
            src.append((key, x, y, "d", "P0"))
        return src
    D.DATA, D.F.ROOT, D.series = base, base/"v0", series
    D.setup("M2")
    return D


def send(spec):
    from dev_audit import check_receipts
    for panel in spec["panels"]:
        assert not Path("opened.json").exists()
        D = attach(panel)
        root = D.F.ROOT/"M2"
        assert D.F.CAP == spec["caps"]
        if (root/"seal.json").exists():
            continue
        counts = Counter()
        for stage in D.U.STAGES:
            counts.update(D.send("M2", stage))
            rows = D.F.K.lines(root/stage/"answers.jsonl")
            check_receipts(D.F.K.answers(root/stage), rows, {})
        D.seal("M2", counts)
        print("SEALED", panel, sum(counts.values()), max(counts.values()), digest(root/"seal.json"), flush=True)


# ---------------------------------------------------------------- truth
def interval(diff, total, spec):
    """diff, total: [families, groups]. Whole mother groups are resampled inside each family."""
    s = spec["statistics"]
    nf, nb = diff.shape
    pick = np.random.Generator(np.random.PCG64(s["seed"])).integers(0, nb, (s["draws"], nf, nb))
    fam = np.arange(nf)[None, :, None]
    draws = diff[fam, pick].sum((1, 2))/total[fam, pick].sum((1, 2))
    point = diff.sum()/total.sum()
    loo_group = ((diff.sum()-diff)/(total.sum()-total)).min() if diff.size > 1 else np.nan
    loo_family = ((diff.sum()-diff.sum(1))/(total.sum()-total.sum(1))).min()
    lo, hi = np.percentile(draws, s["percentiles"])
    return dict(net=int(diff.sum()), N=int(total.sum()), diff=float(point), lo=float(lo), hi=float(hi),
                leave_group=float(loo_group), leave_family=float(loo_family),
                stable=bool(min(point, lo, loo_group, loo_family) > 0))


def decide(checks, spec):
    assert set(checks) == set(spec["required_primary_checks"])
    if not all(checks[k] for k in SAFE):
        return "STOP_UNSAFE"
    if not checks["MATCHED_SLOTS_PRESENT"]:
        return "INSUFFICIENT"
    return "SYNTH_ADD1_PASS" if all(checks.values()) else "NO_GAIN"


def panel_scores(panel, spec):
    from score import Scorer
    D = attach(panel)
    U, base = D.U, Path(panel)
    for k, h in read(base/"inputs.json")["hashes"].items():
        assert digest(base/k) == h
    with (base/"truth/roster.csv").open() as f:
        roster = {r["key"]: r for r in csv.DictReader(f)}
    truth = defaultdict(list)
    with (base/"truth/events.csv").open() as f:
        for r in csv.DictReader(f):
            truth[r["key"]].append((int(r["start"]), int(r["end"]), r["kind"]))
    records = {r["key"]: r["readouts"] for r in D.F.K.lines(D.F.ROOT/"M2/predictions.jsonl")}
    assert set(records) == set(roster)
    checks = dict.fromkeys(SAFE, True)
    rows, events = [], []
    for src in D.series("M2"):
        key = src[0]
        with np.load(src[2]) as z:
            d, p0 = z["d"], z["P0"].tolist()
        meta_ = {k: roster[key][k] for k in ("key", "family", "base", "variant")}
        y = np.zeros(int(roster[key]["T"]), int)
        for a, b, _ in truth[key]:
            y[a:b] = 1
        assert len(d) == len(y)
        sc = Scorer(key, y)
        for sm in SMOOTH:
            for alpha, bs in U.readout(U.smooth(d, sm), d, (), sm, {}).items():
                group = records[key][sm+"_"+alpha]
                boxes = [[int(v) for v in b] for b in bs]
                checks["LOCK"] &= [g[0] for g in group] == boxes and (sm != "Bi" or alpha != "0.1" or boxes == p0)
                checks["LONG_COVER"] &= [g[0] for g in group] == boxes
                checks["EXTRA"] &= all(len(a) == len(h) <= 1 and all(l <= x < r and x != p for x in a+h)
                                       for (l, r, p), _, a, h in group)
                old = [b[2] for b in boxes]
                hit = {}
                for arm in ARMS:
                    pts = [g[1] for g in group] if arm == "M4" else old
                    extra = [x for g in group for x in g[2 if arm == "ADD1" else 3]] if arm in ("ADD1", "HEIGHT") else []
                    s = sc.stats(old, pts, extra)
                    if arm in ("ADD1", "HEIGHT"):
                        checks["LONG_HIT"] &= not (s["long_lost"] or s["parent_long_lost"] or s["short_lost"])
                    rows.append(dict(meta_, smooth=sm, alpha=alpha, arm=arm, **s))
                    hit[arm] = sc.hits(pts+extra)
                if alpha == "0.1" and sm != "NONE":
                    for i, (a, b, kind) in enumerate(truth[key]):
                        events.append(dict(meta_, smooth=sm, event=i, length=b-a, kind=kind,
                                           covered=int(any(l < b and a < r for l, r, _ in boxes)),
                                           **{arm: int(i in hit[arm]) for arm in ARMS}))
    return checks, rows, events


def score(spec):
    import pandas as pd
    import score_u as U
    seals = {}
    for panel in spec["panels"]:
        root = Path(panel)/"v0/M2"
        s = read(root/"seal.json")
        assert s["n"] == read(Path(panel)/"inputs.json")["files"] and s["caps"] == spec["caps"]
        assert all(digest(root/k) == h for k, h in s["files"].items())
        seals[panel] = digest(root/"seal.json")
    if not Path("opened.json").exists():
        U.save(Path("opened.json"), seals=seals)
    assert read("opened.json")["seals"] == seals
    checks = dict.fromkeys(spec["required_primary_checks"], True)
    contrasts, totals = {}, []
    out = Path("results")
    out.mkdir()
    for panel in spec["panels"]:
        safe, rows, events = panel_scores(panel, spec)
        for k, v in safe.items():
            checks[k] &= bool(v)
        t = pd.DataFrame(rows)
        t.to_csv(out/f"{panel}_files.csv.gz", index=False)
        pd.DataFrame(events).to_csv(out/f"{panel}_events.csv.gz", index=False)
        num = [c for c in t.columns if c not in ("key", "family", "base", "variant", "smooth", "alpha", "arm")]
        agg = t.groupby(["smooth", "alpha", "arm"])[num].sum()
        totals.append(agg.assign(panel=panel).reset_index())
        for sm in ("Bi", "CAP240"):
            cut = t[(t.smooth == sm) & (t.alpha == "0.1")]

            def grid(arm, col):
                g = cut[cut.arm == arm].groupby(["family", "base"])[col].sum().unstack("base")
                return g.to_numpy(float)
            for a, b, col, den in (("ADD1", "HEIGHT", "short_P", "short_N"), ("ADD1", "HEIGHT", "single_P", "single_N"),
                                   ("ADD1", "HEIGHT", "two60_P", "two60_N"), ("ADD1", "HEIGHT", "long_P", "long_N"),
                                   ("ADD1", "HEIGHT", "both", "pair_N"), ("HEIGHT", "ADD1", "extra_normal", "n_extra"),
                                   ("ADD1", "KEEP", "short_P", "short_N"), ("M4", "KEEP", "short_P", "short_N")):
                contrasts[f"{panel}/{sm}/{a}-{b}/{col}"] = interval(grid(a, col)-grid(b, col), grid("ADD1", den), spec)
            A, H = agg.loc[(sm, "0.1", "ADD1")], agg.loc[(sm, "0.1", "HEIGHT")]
            main = contrasts[f"{panel}/{sm}/ADD1-HEIGHT/short_P"]
            checks["MATCHED_SLOTS_PRESENT"] &= bool(A.n_extra == H.n_extra > 0)
            if sm == "Bi":
                checks[panel+"_BI_STABLE"] = main["stable"]
            else:
                checks["CAP240_NONNEGATIVE"] &= main["diff"] >= 0
            checks["SINGLE_NONDECREASE"] &= bool(A.single_N > 0 and A.single_P >= H.single_P)
            checks["SHORT_2_60_NONDECREASE"] &= bool(A.two60_N > 0 and A.two60_P >= H.two60_P)
            checks["NORMAL_EXTRA_NONINCREASE"] &= bool(A.extra_normal <= H.extra_normal)
            for arm in ARMS:
                r = agg.loc[(sm, "0.1", arm)]
                print(panel, sm, arm, *(f"{k}={int(r[k])}" for k in ("n_main", "n_extra", "short_N", "short_P", "single_P",
                      "two60_P", "long_N", "long_P", "long_lost", "extra_normal", "pair_N", "both")))
            print(panel, sm, "ADD1-HEIGHT", {k: round(v, 5) if type(v) is float else v for k, v in main.items()}, flush=True)
    pd.concat(totals).to_csv(out/"totals.csv", index=False)
    decision = decide(checks, spec)
    U.save(out/"decision.json", decision=decision, checks=checks, contrasts=contrasts, seals=seals,
           freeze=digest("freeze.json"), files={p.name: digest(p) for p in sorted(out.glob("*.csv*"))})
    print("DECISION", decision, checks)


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19
    lock = Path("confirm.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    task = sys.argv[1]
    if task == "freeze":
        freeze(sys.argv[2])
    elif task == "encode":
        encode(frozen(), Path(os.environ["M2_ROOT"]))
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        dict(generate=generate, send=send, score=score, verify=lambda s: print("VERIFIED"))[task](frozen())
