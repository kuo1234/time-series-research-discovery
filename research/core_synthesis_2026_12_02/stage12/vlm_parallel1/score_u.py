"""Single U350 run. Prediction and scoring are separate processes; see run_u.sh."""
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from TSB_AD.evaluation.basic_metrics import basic_metricor

import judge as J
import versus

F, sha = J.F, J.ro5.sha
W = J.K.C.WORK
PUB = W / "public/p1"
OUT = PUB / "u"
PRIVATE = F.ROOT / "u"
BASE = Path.home() / "m2_n0_cpu_v1/out"
SMOOTH = ("NONE", "Bi", "CAP240")
STAGES = ("q1", "retry", "center", "first", "micro")


def passed(stage, doc):
    keys = set(doc["deciding"])
    expected = set(J.SAFETY) if stage == "p1shift" else set(doc["conditions"])
    return (doc["set"] == stage and doc["passed"] is True and len(doc["conditions"]) == 16
            and keys == expected and all(doc["conditions"][k]["passed"] is True for k in keys))


def predict(key, d, p, cells):
    inside = np.zeros(len(d), bool)
    for a, b, _ in p:
        inside[a:b] = True
    signs = {}
    for t in cells:
        w, j = t["W"], t["j"]
        t["inside"] = bool(inside[w*j:w*(j+1)].any())
        signs[w, j] = t["sgn"] = F.sign(t)
    loc = J.positions(d, cells, "micro_first")
    out = dict(FULL=J.C1.curve(d, signs), loc=np.array(loc, dtype=int))
    asked = [t for t in cells if t["views"]]
    zero = dict.fromkeys(signs, 0)

    def control(value):
        return J.C1.curve(d, zero | J.quota(asked, value, signs, d))

    out["NUM"] = control(lambda t: t["num"])
    out["SCORE"] = control(lambda t: t["top"])
    for rep in range(20):
        seed = [4218402, int(sha(key)[:16], 16) % 2**63, rep]
        rng = np.random.Generator(np.random.PCG64(seed))
        order = {(t["W"], t["j"]): v for t, v in zip(asked, rng.random(len(asked)))}
        out[f"PERM{rep}"] = control(lambda t: order[t["W"], t["j"]])
    return out


def runs(mask):
    ends = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return list(zip(ends[::2].tolist(), ends[1::2].tolist()))


def boxes(mask, raw, loc=()):
    result = []
    for a, b in runs(mask):
        p = next((int(q) for q in loc if a <= q < b), None)
        result.append((a, b, a + int(np.argmax(raw[a:b])) if p is None else p))
    return result


def smooth(d, direction):
    if direction == "NONE":
        return d
    if direction == "Bi" or len(d) // 100 <= 240:
        return J.D1.bi(d)
    def ew(x):
        return pd.Series(x).ewm(span=240, adjust=True).mean().to_numpy()
    return (ew(d) + ew(d[::-1])[::-1]) / 2


def readout(h, raw, loc, direction, budgets):
    # For FULL use the original curve to locate a peak inside each new box.
    mu, sd = h.mean(), h.std()
    result = {str(a): boxes(h > mu + J.D1.NormalDist().inv_cdf(1-a)*sd, raw, loc)
              for a in J.ALPHA}
    if budgets and direction != "NONE":
        rank = np.argsort(-h, kind="stable")
        for name, k in budgets.items():
            mask = np.zeros(len(h), bool)
            mask[rank[:k]] = True
            result[name] = boxes(mask, raw, loc)
    return result


def count(y, b, extra=(), high=()):
    """Ordered half-open intervals. Return counts and event flags in event order."""
    ev = runs(y)
    mask = np.zeros(len(y), bool)
    peaks = np.zeros(len(y), bool)
    for a, z, p in b:
        mask[a:z] = peaks[p] = True
    multi, height = peaks.copy(), peaks.copy()
    multi[list(extra)] = height[list(high)] = True
    c = Counter(T=len(y), normal=int((y == 0).sum()), boxes=len(b), events=len(ev),
                points=int(mask.sum()), outside=int(mask[y == 0].sum()),
                FP=sum(not y[a:z].any() for a, z, _ in b), normal_peaks=int(peaks[y == 0].sum()),
                multi_count=int(multi.sum()), height_count=int(height.sum()))
    i = last = 0
    flags = []
    for n, (a, z) in enumerate(ev):
        while i < len(b) and b[i][1] <= a:
            i += 1
        j = i
        while j < len(b) and b[j][0] < z:
            j += 1
        if max(i, last) < j:
            last = max(i, last) + 1
            c["match"] += 1
        covered = i < j
        hit, more, hp = [bool(v[a:z].any()) for v in (peaks, multi, height)]
        c.update(TP=j-i, FN=int(not covered), multi_P=int(more), height_P=int(hp))
        c["long_split"] += int(z-a > 60 and j-i > 1)
        width = "short" if z-a <= 60 else "long"
        for group in ([width, "single"] if z-a == 1 else [width]):
            c[group+"_N"] += 1
            c[group+"_C"] += int(covered)
            c[group+"_P"] += int(hit)
        if n and z-a <= 60 and ev[n-1][1]-ev[n-1][0] <= 60 and a-ev[n-1][1] < 240:
            c["pair_N"] += 1
            c["pair_P"] += int(hit and flags[-1][1])
        flags.append((covered, hit, more))
    c["all_miss"] = int(bool(ev) and c["FN"] == len(ev))
    for k in "TP match FN short_N short_C short_P long_N long_C long_P single_N single_P pair_N pair_P multi_P height_P long_split".split():
        c.setdefault(k, 0)
    return c, flags


def volume(y, h, w):
    """TSB-AD opt, 250 thresholds. Bucket each point by its first positive threshold.

    True events always contribute their full size to N_labels. The extension outside
    them contributes only at predicted points. Count a range from its first hit.
    """
    scorer = basic_metricor()
    seq = scorer.range_convers_new(y)
    thresholds = np.sort(-h)[np.linspace(0, len(h)-1, 250).astype(int)]
    first = np.searchsorted(thresholds, -h, side="left")
    def cumulative(index, weight=None):
        return np.bincount(index, weights=weight, minlength=250).cumsum()
    predicted = cumulative(first)
    actual = cumulative(first[y == 1])
    roc = pr = 0.
    for window in range(w+1):
        extended = scorer.sequencing(y, seq, window)
        ranges = scorer.new_sequence(y, seq, window)
        hits = np.array([first[a:b+1].min() for a, b in ranges])
        tp = cumulative(first, extended)
        positive = y.sum() + (tp - actual) / 2
        tpr = np.minimum(tp / positive, 1) * (cumulative(hits) / len(hits))
        fpr = (predicted - tp) / (len(y) - positive)
        height = np.r_[0., tpr, 1.]
        roc += np.diff(np.r_[0., fpr, 1.]) @ ((height[1:] + height[:-1]) / 2)
        pr += np.diff(height[:-1]) @ (tp / predicted)
    return roc / (w+1), pr / (w+1)


def digest(path):
    return sha(path.read_bytes())


def save(path, **data):
    with path.open("x") as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), **data), f,
                  allow_nan=False, sort_keys=True, indent=1)


def check_inputs(src):
    roster = pd.read_csv(BASE / "roster.csv").set_index("key")
    sealed = json.loads((BASE / "pred_seal.json").read_text())["files"]
    assert len(src) == len(sealed) == len(roster) == 350
    assert {s[0] for s in src} == set(sealed) == set(roster.index)
    for key, xp, sp, field, parent in src:
        assert (field, parent) == ("M2_NONE", "M2_Bi_0.10")
        assert digest(sp) == sealed[key], key
        x = np.load(xp).astype("<f8")
        assert sha(x.tobytes()) == roster.at[key, "input_sha256"], key
        with np.load(sp) as f:
            assert x.shape == (roster.at[key, "T"],)
            assert not J.C1.check_input(x, f[field], f[parent])
            for arm in ("M2", "N0"):
                raw = f[arm+"_NONE"]
                assert np.isfinite(raw).all()
                for name in SMOOTH:
                    h = smooth(raw, name)
                    assert np.array_equal(h, f[arm+"_"+name])
                    for a, b in readout(h, raw, (), name, {}).items():
                        assert [list(t) for t in b] == f[f"{arm}_{name}_{a}0"].tolist()
    return sealed


def gates():
    hashes = {}
    for stage in ("fixcheck", "p1check", "p1shift"):
        path = PUB / f"{stage}_gate.json"
        if not path.is_file() or not passed(stage, json.loads(path.read_text())):
            raise SystemExit("STOP: missing or failed " + stage)
        hashes[stage] = digest(path)
    return hashes


def begin():
    receipt = gates()
    assert not PRIVATE.exists() and not OUT.exists()
    src = F.series("u")
    sealed = check_inputs(src)
    PRIVATE.mkdir()
    OUT.mkdir()
    save(OUT / "input_seal.json", gates=receipt, files=sealed, roster=digest(BASE / "roster.csv"))
    print("BASELINES OK: 350 inputs, 2100 curves and 6300 P0 comparisons")


def seal():
    inputs = json.loads((OUT / "input_seal.json").read_text())
    assert gates() == inputs["gates"] and check_inputs(F.series("u")) == inputs["files"]
    by, used, receipts = defaultdict(list), Counter(), {}
    for stage in STAGES:
        folder = PRIVATE / stage
        questions, answers = F.load("u", stage)
        bodies = {v["body"] for q in questions for v in q["views"]}
        assert bodies == set(answers)
        for q in questions:
            used[q["key"]] += len(q["views"])
        receipts[stage] = dict(requests=len(bodies), queue=digest(folder / "queue.jsonl"),
                               answers=digest(folder / "answers.jsonl") if bodies else None,
                               errors=sum(str(v).startswith("!") for v in answers.values()))
    assert max(used.values()) <= F.VIEWS and set(used) <= set(inputs["files"])
    for t in F.route("u").values():
        by[t["key"]].append(t)
    pred, curves = {}, {}
    for src in F.series("u"):
        key = src[0]
        _, d, p = J.K.load(src)
        arrays = predict(key, d, p, by[key])
        path = PRIVATE / f"{key}.npz"
        np.savez(path, **arrays)
        pred[key] = digest(path)
        curves[key] = {k: sha(v.tobytes()) for k, v in arrays.items()}
    save(OUT / "pred_seal.json", files=pred, curves=curves, receipts=receipts, views=used,
         inputs=digest(OUT / "input_seal.json"))
    print("SEALED", len(pred), "files", sum(used.values()), "views")


def ranking(y, h, window, official=False):
    assert np.isfinite(h).all() and h.shape == y.shape
    q = (h-h.min()) / np.ptp(h) if np.ptp(h) else np.zeros_like(h)
    roc, pr = volume(y, q, window)
    metrics = {"VUS-ROC": roc, "VUS-PR": pr, "AUC-PR": average_precision_score(y, q),
               "AUC-ROC": roc_auc_score(y, q)}
    if official:
        ref = J.M.get_metrics(q, y, slidingWindow=window, pred=None, version="opt", thre=250)
        for k, v in metrics.items():
            assert abs(ref[k]-v) <= 1e-9, k
        metrics = ref
    return dict(metrics, vus=metrics["VUS-PR"], ap=metrics["AUC-PR"], constant=int(np.ptp(h) == 0))


def extras(d, b, loc):
    more, height = [], []
    for a, z, peak in b:
        points = {q for q in loc if a <= q < z and q != peak}
        if points:
            candidates = (q for q in J.K.pr.local_maxima(d, a, z) if q != peak)
            height.extend(sorted(candidates, key=lambda q: (-d[q], q))[:len(points)])
            more.extend(points)
    return more, height


def evaluate(y, window, curves, loc, native=True):
    files, alarms, transitions = [], [], []
    original = curves["M2"]
    for name in SMOOTH:
        budgets, memo = {}, {}
        if name != "NONE":
            for arm in ("N0", "M2"):
                h = smooth(curves[arm], name)
                budgets["K_"+arm] = int((h > h.mean()+J.D1.Z*h.std()).sum())
        for arm, d in curves.items():
            h = smooth(d, name)
            hh = sha(h.tobytes())
            if hh not in memo:
                memo[hh] = ranking(y, h, window, native and arm in ("M2", "N0", "FULL"))
            meta = dict(arm=arm, smooth=name)
            files.append(dict(meta, **memo[hh], curve_sha256=hh, w=window))
            full = arm == "FULL"
            raw, locations = (original, loc) if full else (d, ())
            readings = readout(h, raw, locations, name, budgets)
            for alpha, b in readings.items():
                more, high = extras(raw, b, locations)
                row, flags = count(y, b, more, high)
                alarms.append(dict(meta, alpha=alpha, **row, box_sha256=sha(np.asarray(b, "<i8").tobytes())))
                if alpha == "0.1" and arm in ("M2", "N0", "FULL") and name != "NONE":
                    for i, (c, p, m) in enumerate(flags):
                        transitions.append(dict(meta, event=i, C=c, P=p, Pmulti=m))
    return files, alarms, transitions


def score_one(job):
    src, checksum, base, info = job
    key, xp, sp, *_ = src
    path = PRIVATE / f"{key}.npz"
    assert digest(path) == checksum and digest(sp) == base
    x = np.load(xp)
    window = int(J.M.find_length_rank(x.reshape(-1, 1), rank=1))
    assert window == info["w"] and sha(x.astype("<f8").tobytes()) == info["input_sha256"]
    y = np.load(versus.U / f"private/truth/{key}.npy")
    assert y.shape == x.shape and set(np.unique(y)) == {0, 1}
    assert sha(y.astype("int8").tobytes()) == info["label_sha256"]
    with np.load(sp) as z, np.load(path) as a:
        curves = {k: z[k+"_NONE"] for k in ("M2", "N0")}
        curves.update({k: a[k] for k in a.files if k != "loc"})
        tables = evaluate(y.astype(int), window, curves, a["loc"])
    for rows in tables:
        for r in rows:
            r.update(key=key, source=info["source"], u279=not info["overlap"])
    for r in tables[2]:
        r["event"] = sha(f'{key}|event|{r["event"]}')[:16]
    for table, rows in zip(("files", "alarms", "transitions"), tables):
        pd.DataFrame(rows).to_csv(PRIVATE / f"{key}.{table}.csv.gz", index=False)
    print("SCORED", key, flush=True)
    return key


def verify_baselines(files, alarms):
    keys = ["key", "arm", "smooth"]
    def subset(t):
        return t[t.arm.isin(["M2", "N0"]) & t.smooth.isin(SMOOTH)]
    ref = pd.read_csv(BASE / "direct_per_file.csv", float_precision="round_trip").rename(columns={"method": "arm"})
    ref = subset(ref).set_index(keys)
    got = subset(files).set_index(keys)
    assert len(got) == len(ref) == 2100 and ref.status.eq("OK").all()
    np.testing.assert_allclose(got.vus, ref.loc[got.index, "vus"], atol=1e-9, rtol=0)
    keys.append("alpha")
    fields = ["TP", "FP", "FN", "match", "boxes", "outside"]
    ref = pd.read_csv(BASE / "alarms.csv.gz", dtype={"alpha": str}).rename(
        columns={"method": "arm", "tp11": "match", "alerts": "boxes"})
    ref = subset(ref[(ref.merged == 0) & (ref.rule == "fixed")]).set_index(keys)
    got = subset(alarms[alarms.alpha.isin(list(map(str, J.ALPHA)))]).set_index(keys)
    assert len(got) == len(ref) == 6300
    np.testing.assert_array_equal(got[fields], ref.loc[got.index, fields])


def score():
    receipt = gates()
    pred = json.loads((OUT / "pred_seal.json").read_text())
    info = json.loads((OUT / "input_seal.json").read_text())
    assert receipt == info["gates"] and pred["inputs"] == digest(OUT / "input_seal.json")
    assert digest(BASE / "roster.csv") == info["roster"]
    roster = pd.read_csv(BASE / "roster.csv").set_index("key")
    assert set(pred["files"]) == set(roster.index) == set(info["files"]) and len(roster) == 350
    assert roster.source.nunique() == 23 and (roster.overlap == 0).sum() == 279
    src = sorted(F.series("u"), key=lambda s: -roster.at[s[0], "T"])
    jobs = [(s, pred["files"][s[0]], info["files"][s[0]], roster.loc[s[0]].to_dict()) for s in src]
    for s, checksum, _, _ in jobs:
        assert digest(PRIVATE / f"{s[0]}.npz") == checksum
    save(OUT / "truth_opened.json", predictions=digest(OUT / "pred_seal.json"))
    with ProcessPoolExecutor(10) as pool:
        assert set(pool.map(score_one, jobs)) == set(roster.index)
    for table in ("files", "alarms", "transitions"):
        frames = [pd.read_csv(PRIVATE / f"{key}.{table}.csv.gz", dtype={"alpha": str, "event": str},
                              float_precision="round_trip") for key in roster.index]
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"{table}.csv.gz", index=False)
    files = pd.read_csv(OUT / "files.csv.gz", float_precision="round_trip")
    alarms = pd.read_csv(OUT / "alarms.csv.gz", dtype={"alpha": str})
    verify_baselines(files, alarms)
    assert len(files) == 350*25*3 and len(alarms) == 350*25*13
    save(OUT / "score_seal.json", predictions=digest(OUT / "pred_seal.json"),
         files={p.name: digest(p) for p in OUT.glob("*.csv.gz")}, baseline_vus=2100, baseline_counts=6300)
    print("SCORE SEALED")


if __name__ == "__main__":
    assert __debug__
    {"begin": begin, "seal": seal, "score": score}[sys.argv[1]]()
