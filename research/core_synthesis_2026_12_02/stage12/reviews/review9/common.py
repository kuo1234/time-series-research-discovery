"""Offline review of public Stage 12 DEV scores. Raw x is used only for hashing."""

import argparse
import csv
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.signal import detrend

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "S12_R"
SEED = 202712161000
SUMS = [
    "86cc2bb4dd266b915603405e1ded54bee3986517fe5dde3bbe542d152951ab7d",
    "23e9cb74e05a9a64467c09188f7f8a9f79f94ff67079e48f223bcc171e0a68c4",
    "0073e9b572fe4c93d4eb781534046cd2d8178d996497e4e430fec3d6557f568f",
]
KEYS = {"B": "L12_B0", "O": "L12_OM-PERM", "L": "L6_B0", "W": "L6_OM-PERM"}


def sha(x):
    if isinstance(x, Path):
        x = x.read_bytes()
    if isinstance(x, np.ndarray):
        x = np.ascontiguousarray(x).tobytes()
    return hashlib.sha256(x).hexdigest()


def read(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def index(p):
    rows = read(p)
    m = {r["id"]: r for r in rows}
    assert len(rows) == len(m)
    return m


def js(p):
    return json.loads(p.read_text())


def run(fn, file, files=True):
    p = argparse.ArgumentParser()
    if files:
        for m in ("v1", "owner_v2", "v3_G120"):
            p.add_argument(m, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    with redirect_stdout(io.StringIO()) as log:
        if files:
            args = (a.v1, a.owner_v2, a.v3_G120)
            for root, h in zip(args, SUMS, strict=True):
                assert sha(root / "SHA256SUMS") == h
            fn(*args)
        else:
            fn()
    if a.check:
        assert log.getvalue() == Path(file).with_suffix(".txt").read_text(), file
        print(Path(file).name, "reproduced")
    else:
        print(log.getvalue(), end="")


def ref(x, c):
    f = x[:c].astype(float)
    return f[np.isfinite(f)]


def z(x, c):
    a, b, d = np.quantile(ref(x, c), [0.25, 0.5, 0.75])
    assert d > a
    return (x.astype(float) - b) / (d - a)


def win(x, s):
    return np.lib.stride_tricks.sliding_window_view(x, 240)[s]


def means(x, s):
    return win(x, s).mean(1, dtype=float)


def order(x):
    return np.argsort(-x, kind="stable")


def choose(a, k, gap=2, b=None, q=2):
    # gap in grid cells. Exhaust each stream's ordering independently.
    blocked = np.zeros(len(a), bool)
    it = [iter(a), iter(a if b is None else b)]
    out = []
    for j in range(1, k + 1):
        second = int(j * q // 4 > (j - 1) * q // 4) if b is not None else 0
        i = int(next(t for t in it[second] if not blocked[t]))
        blocked[max(i - gap + 1, 0) : i + gap] = True
        out.append(i)
    return np.array(out)


def mask(ev, s):
    left = np.searchsorted(ev[:, 1], s, side="right")
    right = np.searchsorted(ev[:, 0], s + 240, side="left")
    m = np.zeros(len(ev), bool)
    for a, b in zip(left, right, strict=True):
        m[a:b] = True
    return m, int((right == left).sum()), int((right - left).sum() - m.sum())


def area(s):
    d = np.diff(np.sort(s))
    return int(240 + np.minimum(d, 240).sum()), 1 + int((d > 240).sum())


def runs(x):
    return int(x[0]) + int(np.count_nonzero(x[1:] & ~x[:-1]))


def union(s, n):
    m = np.zeros(n, bool)
    for i in s:
        m[i : i + 240] = True
    return m


def groups(a, g):
    return np.stack([a[g == t].mean(0) for t in np.unique(g)])


def boot(a):
    ix = np.random.default_rng(SEED).integers(len(a), size=(10000, len(a)))
    freq = np.stack([np.bincount(r, minlength=len(a)) for r in ix])
    return (freq @ a) / len(a)


def intervals(x):
    avg = x.mean(0)
    b = boot(x)
    sd = b.std(0)
    q = np.quantile(np.max(abs(b - avg) / np.maximum(sd, 1e-10), axis=1), 0.95)
    return np.column_stack(
        [avg, *np.quantile(b, [0.025, 0.975], axis=0), avg - q * sd, avg + q * sd]
    )


def ap(x, y):
    ix = order(x)
    end = np.r_[np.flatnonzero(np.diff(x[ix])), len(ix) - 1]
    tp = y[ix].cumsum()[end]
    return float(np.diff(np.r_[0, tp]) @ (tp / (end + 1)) / tp[-1])


def fine(p, t, record, meta, side):
    # Rebuild G120 support, cut-specific usable_ref, and official mean SHA chain.
    c = t.c
    n = t.n
    j = js(p.with_suffix(".json"))
    with np.load(p, allow_pickle=False) as f:
        local = f["points"]
        inside = json.loads(f["meta_json"].item())
        assert f["coverage"].shape == (n,) and f["coverage"].all()
    assert local.shape == (n,) and local.dtype == np.float32
    assert all(j[k] == x for k, x in inside.items())
    assert j["id"] == t.sid == record["id"] and j["train_end"] == c and j["T"] == n
    assert (
        j["system"] == "G120"
        and j["W"] == 120
        and j["dtype"] == "float32"
        and j["coverage_test"] == 1
    )
    assert (
        j["encoder"]
        == "ViT-B-16-plus-240 laion400m_e31 sha 8fb26589, upstream 0be0fc5, layer12 P, FP32, batch 32"
    )
    assert j["weights_sha256"] == side["run_identity"]["weights_sha256"]
    assert j["input_sha256"] == record["z"] and j["x_sha256"] == t.sha
    assert j["code_sha"] == record["code_sha"] == meta["code"]
    assert (
        sha(p) == j["npz_sha256"]
        and sha(local) == j["points_sha256"] == record["local_points_sha"]
    )
    assert sha(t.x["B"].astype(float)) == record["base_points_sha"]
    on = np.arange(0, n - 119, 30)
    all_s = np.union1d(on, [n - 120])
    assert sha(all_s) == j["starts_sha256"] and len(on) == j["n_on"]
    assert (
        len(all_s) == j["n_views"] == j["n_starts"]
        and len(all_s) - len(on) == j["n_extra"]
    )
    refs = on if len(on) <= 1500 else on[np.linspace(0, len(on) - 1, 1500, dtype=int)]
    test = all_s[all_s + 120 > c]
    count = (
        np.searchsorted(refs, test - 120, side="right")
        + len(refs)
        - np.searchsorted(refs, test + 120)
    )
    assert np.count_nonzero(count < 3) == j["legal_test_lt3"] == 0
    assert j["usable_ref"] == 1 and np.isfinite(local[c:]).any()
    t.host = j["host"]
    if t.host == "lab2":
        assert meta["z"][t.sid] == {"T": n, "x": t.sha, "cut": c, "z": record["z"]}
    t.gviews = len(all_s)
    t.x["G"] = local
    t.z["G"] = z(local, c)
    signal = np.where(np.isfinite(t.z["G"]), 0.5 * t.z["B"] + 0.5 * t.z["G"], t.z["B"])
    assert (
        sha(signal) == record["signal_sha"]
        and sha(np.isfinite(signal)) == record["finite_sha"]
    )
    assert (
        signal.dtype.str == record["dtype"]
        and json.dumps(signal.shape) == record["shape"]
    )
    assert (
        record["missing"] == record["fallback"] == 0
        and record["finite_mask"] == "all"
        and not record["fallback_reason"]
    )
    t.g = signal
    t.fine = record


class Item:
    pass


def cases(v1, v2, v3, verify=False):
    rows = index(v2 / "index.csv")
    st = index(v1 / "series_index.csv")
    data = js(v3 / "primary.json")["rows"]
    primary = {d["id"]: d for d in data}
    meta = {
        "code": sha(json.dumps(js(v3 / "code.json"), sort_keys=True).encode()),
        "z": js(v3 / "lab2_z.json"),
    }
    assert len(data) == len(primary) == 450 and set(st) == set(rows) and len(st) == 559
    for sid, r in sorted(rows.items()):
        t = Item()
        t.sid = sid
        t.group = r["group"]
        t.family = sid.split("::")[1].split("_")[1]
        t.stratum = r["stratum"]
        t.pool = st[sid]["pool"]
        t.sha = r["input_sha"]
        t.c = c = int(r["train_end"])
        t.n = n = int(r["T"])
        assert (
            t.sha == st[sid]["input_sha256"]
            and r["group"] == st[sid]["group"]
            and t.pool == "E" + r["E"]
        )
        key = sha(sid.encode())[:24]
        name = key + ".npz"
        assert st[sid]["file"] == "series/" + name
        p = (v1 / "e0_scores" if t.pool == "E0" else v2 / "e1") / name
        q = v1 / "series" / name
        with np.load(q, allow_pickle=False) as f:
            t.y = y = f["label"].ravel().astype(bool)
            if verify:
                raw = f["x"].ravel().astype(float)
                assert (
                    sha(q) == st[sid]["file_sha256"]
                    and sha(raw) == t.sha
                    and f["id"].item() == sid
                )
                assert len(y) == len(raw) == n and np.array_equal(y, f["label"].ravel())
                if t.pool == "E0":
                    u = detrend(raw)
                    t.z_match = (
                        sha(
                            (u - u.min()) / np.ptp(u) if np.ptp(u) else np.zeros_like(u)
                        )
                        == primary[sid]["z"]
                    )
        side = js(p.with_suffix(".json"))
        assert (
            side["id"] == sid
            and side["T"] == n
            and side["train_end"] == c
            and side["x_sha256"] == t.sha
        )
        assert side["scores_npz_sha256"] == r["point_sha"] == sha(p)
        with np.load(p, allow_pickle=False) as f:
            t.x = {m: f[k] for m, k in KEYS.items()}
            assert f["id"].item() == sid and all(
                a.dtype == np.float32
                and a.shape == (n,)
                and sha(a) == side["score_sha256"][KEYS[m]]
                for m, a in t.x.items()
            )
        t.z = {m: z(a, c) for m, a in t.x.items()}
        t.ev = (
            np.flatnonzero(np.diff(np.r_[0, y[c:], 0].astype(int))).reshape(-1, 2) + c
        )
        t.s = s = np.arange(c, n // 60 * 60 - 239, 60)
        t.k = (len(s) + 99) // 100
        assert len(s) == int(r["candidates"])
        t.host = "none"
        if t.pool == "E0":
            fine(v3 / "points" / key / "G120.npz", t, primary[sid], meta, side)
        t.v = {m: means(a if m == "B" else t.z[m], s) for m, a in t.x.items()}
        assert all(np.isfinite(a).all() for a in t.v.values())
        t.ranks = {m: order(a) for m, a in t.v.items()}
        t.base = s[choose(t.ranks["B"], t.k)]
        t.u, t.r = area(t.base)
        yield t
