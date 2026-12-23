"""Check the sealed inputs of the later stages against the published numbers, from raw scores only (CPU, no model).

    $PY -B baseline3.py        writes public/baseline.csv and private/inputs/baseline_files.jsonl
Smoothing, threshold, runs and peaks are rebuilt here with plain loops and compared with the stored arrays.
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C
import render as R

ROOT, V2, U, M2 = C.WORK, C.env("V2WORK"), C.env("U_PREV"), Path.home() / "m2_n0_cpu_v1"


def smooth(d, direction):
    s = max(1, len(d) // 100); s = min(s, 240) if direction == "CAP240" else s
    e = lambda x: pd.Series(x).ewm(span=s, adjust=True).mean().to_numpy()
    return (e(d) + e(d[::-1])[::-1]) / 2


def p0(H, d, alpha=.1):
    m = H > H.mean() + ndtri(1 - alpha) * H.std(ddof=0); out, a = [], None
    for t in range(len(m) + 1):
        on = t < len(m) and m[t]
        if on and a is None: a = t
        if not on and a is not None: out.append((a, t, a + int(np.argmax(d[a:t])))); a = None
    return out


def count(segs, ev, T):
    lab = np.zeros(T, bool)
    for a, b in ev: lab[a:b] = True
    al = np.zeros(T, bool)
    for a, b, _ in segs: al[a:b] = True
    peaks = {p for *_, p in segs}; o = Counter(segments=len(segs), outside=int((al & ~lab).sum()), FP=sum(not lab[a:b].any() for a, b, _ in segs))
    for a, b in ev:
        n = "one" if b - a == 1 else "two60" if b - a <= 60 else "long"; c, p = bool(al[a:b].any()), any(a <= x < b for x in peaks)
        o.update({"FN": not c, n + "_N": 1, n + "_C": c, n + "_P": p, "short_C": c and n != "long", "short_P": p and n != "long"})
    return {k: int(v) for k, v in o.items()}


def hist(key):
    f = C.load_npz(V2 / "private/n0/confirm" / f"{key}.npz"); H = smooth(f["a"], "Bi"); s = p0(H, f["a"])
    ok = np.array_equal(H, f["H__Bi"]) and [x[:2] for x in s] == [tuple(x) for x in f["seg__Bi__0.1"].tolist()] and [x[2] for x in s] == f["peak__Bi__0.1"].tolist()
    x = np.load(V2 / "inputs/synth/confirm/T" / f"{key}.npy")
    return dict(stage="HIST512", key=key, T=len(x), direction="Bi", method="N0", equal=int(ok and len(x) == len(H)), input_sha256=C.sha(x.tobytes()), d_sha256=C.sha(f["a"].astype("<f8").tobytes()), H_sha256=C.sha(H.astype("<f8").tobytes()), group="synthetic", **count(s, EV.get(key, []), len(H)))


def u(a):
    key, ds, old71 = a; f = C.load_npz(M2 / "private" / f"{key}.npz"); y = C.load_npz(U / "private/bundles/U350" / f"{key}.npz")["y"]; x = np.load(U / "private/inputs" / f"{key}.npy")
    e = np.flatnonzero(np.diff(np.r_[0, y, 0])); ev = list(zip(e[::2].tolist(), e[1::2].tolist())); out = []
    for m in ("N0", "M2"):
        for d in ("Bi", "CAP240"):
            H = smooth(f[m + "_NONE"], d); s = p0(H, f[m + "_NONE"]); old = np.asarray(f[f"{m}_{d}_0.10"]).tolist()
            out.append(dict(stage="U350", key=key, T=len(x), direction=d, method=m, equal=int(np.array_equal(H, f[f"{m}_{d}"]) and [list(v) for v in s] == old and len(x) == len(H) == len(y) and np.isfinite(R.normalize(x)).all()),
                            input_sha256=C.sha(x.astype("<f8").tobytes()), d_sha256=C.sha(f[m + "_NONE"].astype("<f8").tobytes()), H_sha256=C.sha(H.astype("<f8").tobytes()), group=ds, overlap=old71, **count(s, ev, len(y))))
    return out


EV = defaultdict(list)
for r in csv.DictReader(open(V2 / "private/synth/confirm/events_T.csv")):
    EV[r["key"]].append((int(r["start"]), int(r["end"])))
WANT = {("HIST512", "Bi", "N0"): dict(FP=4307, outside=202181, FN=372, short_P=505), ("U279", "Bi", "M2"): dict(segments=1690, short_C=1851, short_P=242, FP=844, outside=1472665, FN=13297),
        ("U350", "Bi", "N0"): dict(FP=1551, outside=1394394, short_P=135, one_P=11), ("U350", "Bi", "M2"): dict(FP=960, outside=1488905, short_P=265, one_P=17), ("U279", "Bi", "N0"): dict(FP=1339, outside=1376000, short_P=124, one_P=10),
        ("U350", "CAP240", "N0"): dict(FP=5382, outside=1200709, short_P=174), ("U350", "CAP240", "M2"): dict(FP=2484, outside=1297345, short_P=352), ("U279", "CAP240", "M2"): dict(FP=2368, outside=1281105, short_P=329), ("U279", "CAP240", "N0"): dict(FP=5170, outside=1182315, short_P=163)}


def main():
    keys = sorted(p.stem for p in (V2 / "private/n0/confirm").glob("T-*.npz")); assert len(keys) == 512
    OLD = {r["key"]: int(r["overlap"]) for r in csv.DictReader(open(M2 / "out/historical.csv"))}
    ros = [(r["key"], r["dataset"], OLD[r["key"]]) for r in csv.DictReader(open(U / "private/roster_private.csv"))]; assert len(ros) == 350 and len({d for _, d, _ in ros}) == 23 and sum(o for *_, o in ros) == 71
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(hist, keys, chunksize=8)) + [r for x in ex.map(u, ros) for r in x]
    C.atomic_bytes(ROOT / "private/inputs/baseline_files.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())
    tot = defaultdict(Counter)
    for r in rows:
        for st in [r["stage"]] + (["U279"] if r["stage"] == "U350" and not r["overlap"] else []):
            tot[st, r["direction"], r["method"]].update({k: v for k, v in r.items() if isinstance(v, int) and k not in ("T", "overlap")} | dict(files=1))
    s = pd.read_csv(V2 / "private/eval/confirm/series.csv.gz"); s = s[(s.metric == "VUS-PR") & (s.direction == "Bi") & (s.method == "N0")].value.dropna()
    h = pd.read_csv(M2 / "out/historical.csv"); base = {"HIST512 N0 Bi": (len(s), s.mean(), .554327), "U350 M2 d": (len(h), h.M2.mean(), .677520), "U350 N0 d": (len(h), h.N0.mean(), .519128)}
    out = [dict(stage=k[0], direction=k[1], method=k[2], item=n, value=v, published=WANT.get(k, {}).get(n, ""), match="" if n not in WANT.get(k, {}) else int(v == WANT[k][n])) for k, c in sorted(tot.items()) for n, v in sorted(c.items())]
    out += [dict(stage=k.split()[0], direction=k.split()[2], method=k.split()[1], item="VUS-PR over %d files" % n, value=round(v, 9), published=w, match=int(round(v, 6) == w)) for k, (n, v, w) in base.items()]
    pd.DataFrame(out).to_csv(ROOT / "public/baseline.csv", index=False)
    bad = [r for r in out if r["match"] == 0]; ne = sum(not r["equal"] for r in rows)
    print("BASELINE", "OK" if not bad and not ne else "MISMATCH", "stored arrays differ:", ne, "checks:", sum(r["match"] == 1 for r in out), bad[:6])


if __name__ == "__main__":
    main()
