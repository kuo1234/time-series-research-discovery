"""PERIOD10 owner-side workflow. No dependency on GPU libraries. See PLAN.md."""

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import wfdb

from lab import FROZEN, N, keys, require, sha, starts

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
METHOD = HERE.parent / "review9" / "harmonic.py"
FINGERPRINT = "fc286e32ee60a7b81d5bf88f7ee8037e3a3fc6cf7215f7edda1e0feab414d178"
require(sha(METHOD) == FINGERPRINT, "wrong harmonic.py")
sys.path.insert(0, str(METHOD.parent))
import harmonic

URL = "https://physionet.org/files/ludb/1.0.1/"
SUMS = "cccef1f3529519db8f26a333c97a6872a7d0e3e5c64a1448b76b161fd87fb75f"
ROSTER = "2a6ec024c409dfabe22b684e7e8f78011099f9e552c253c27de9cbec25630a5c"
CREDIT = "Kalyakulina et al. LUDB v1.0.1, PhysioNet, https://doi.org/10.13026/eegm-h675 (ODC-By 1.0). Derived data."
BLIND = "period10-blind.zip"
RESULT = "period10-result.zip"
ARMS = ("harmonic", "first.dip", "left28")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def fetch(folder, name, expected):
    path = folder / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL + name, headers={"User-Agent": "PERIOD10/1.0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
        require(digest(data) == expected, "download hash mismatch")
        path.write_bytes(data)
        time.sleep(0.2)
    require(sha(path) == expected, "cached file hash mismatch")
    return path


def catalog(folder):
    raw = fetch(folder, "SHA256SUMS.txt", SUMS)
    hashes = {f: h for h, f in (line.split() for line in raw.read_text().splitlines())}
    roster = fetch(folder, "RECORDS", ROSTER).read_text().splitlines()
    require(roster == [f"data/{i}" for i in range(1, N + 1)], "LUDB roster")
    for stem in roster:
        for ext in (".dat", ".hea", ".ii"):
            require(
                re.fullmatch("[0-9a-f]{64}", hashes[stem + ext]), "missing checksum"
            )
    return roster, hashes


def signal(stem):
    rec = wfdb.rdrecord(str(stem), physical=True)
    require(
        rec.fs == 500 and rec.sig_len == 5000 and rec.n_sig == 12,
        "unexpected WFDB header",
    )
    leads = [name.strip().lower() for name in rec.sig_name]
    require(leads.count("ii") == 1, "lead II required")
    # The header also carries clinical comments. Forward only the requested channel.
    x = np.ascontiguousarray(rec.p_signal[:, leads.index("ii")], dtype="<f8")
    v = x[100:4900].copy()
    require(
        v.shape == (4800,) and np.isfinite(v).all() and np.ptp(v) > 0, "invalid lead"
    )
    return x, v


def dev_hashes():
    seen = set()
    for f, cols in [
        ("groups_v1.csv", ["raw_sha256"]),
        ("dev_series_v1.csv", ["sha256", "z_sha256"]),
    ]:
        with (STAGE.parent / "stage4/data_manifests" / f).open() as src:
            for r in csv.DictReader(src):
                seen.update(r[c] for c in cols)
    with (STAGE / "S12_R/R01/index.csv").open() as src:
        seen.update(r["input_sha"] for r in csv.DictReader(src))
    return seen


def prepare(work):
    vault = work / "private"
    vault.mkdir(parents=True, exist_ok=True)
    require(
        not any((work / f).exists() for f in (BLIND, RESULT, "lab.json", "curves.npz")),
        "use a fresh workspace",
    )
    require(not list(vault.rglob("*.ii")), "unexpected annotation")
    keyfile = vault / "secret"
    if not keyfile.exists():
        keyfile.write_bytes(secrets.token_bytes(32))
    key = keyfile.read_bytes()
    require(len(key) == 32, "invalid private key")
    roster, hashes = catalog(vault)
    seen = dev_hashes()
    arrays = {}
    for stem in roster:
        for ext in (".hea", ".dat"):
            fetch(vault, stem + ext, hashes[stem + ext])
        full, x = signal(vault / stem)
        for vec in (full, x):
            h = digest(vec.tobytes())
            require(
                h not in seen, "duplicate input or DEV overlap, investigate privately"
            )
            seen.add(h)
        arrays[hmac.digest(key, stem.encode(), "sha256").hex()] = x
    require(len(arrays) == N, "roster")
    np.savez_compressed(work / "inputs.npz", **{k: arrays[k] for k in sorted(arrays)})
    print(
        "Anonymous inputs only. Keep local and lab copies private.",
        sha(work / "inputs.npz"),
    )


def control(x, first):
    # Same two controls as PERIOD9. Lag 28 is a left neighbour only.
    guesses = []
    for y in x:
        if first and min(y[1:]) >= 0:
            return 0
        cutoff = 0.25 if first else max(y[1:]) - 0.05
        j = next(
            (
                i
                for i in range(1, 144)
                if y[i] >= cutoff
                and y[i] >= y[i - 1]
                and (i == 143 or y[i] >= y[i + 1])
            ),
            None,
        )
        if j is None or y[j] < 0.25:
            return 0
        guesses.append(28 + 4 * j)
    p = guesses[0]
    return p if max(abs(j - p) for j in guesses) <= max(8, 0.1 * p) else 0


def predict(k, x):
    require(
        x.shape == (3, 144) and np.isfinite(x).all() and np.abs(x).max() <= 1.0001,
        "invalid curves",
    )
    x = x.astype(float)
    return {
        "key": k,
        "harmonic": harmonic.estimate(x) or 0,
        "first.dip": control(x, True),
        "left28": control(x, False),
    }


def manifest():
    return {
        "credit": CREDIT,
        "catalog": SUMS,
        "records": ROSTER,
        "method": FINGERPRINT,
        "protocol": sha(__file__),
        "lab": sha(HERE / "lab.py"),
        "plan": sha(HERE / "PLAN.md"),
        "numpy": np.__version__,
        "wfdb": wfdb.__version__,
    }


def predictions(curves, meta):
    require(
        meta["encoder"] == FROZEN and meta["lab"] == sha(HERE / "lab.py"),
        "encoder or adapter mismatch",
    )
    require(meta["sentinel"] == [36, 80, 40], "smoke test")
    require(meta["starts"] == starts().tolist() and meta["views"] == N * 77, "schedule")
    require(
        meta["lag"] == list(range(28, 601, 4))
        and meta["parts"] == ["full", "left", "right"],
        "curve geometry",
    )
    require(meta["curves"] == digest(curves), "curve digest")
    with np.load(io.BytesIO(curves), allow_pickle=False) as f:
        return [predict(k, f[k]) for k in keys(f)]


def archive(path, files):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as out:
        for name, data in files.items():
            out.writestr(name, data)
        out.writestr(
            "SHA256SUMS", "".join(f"{digest(v)}  {k}\n" for k, v in files.items())
        )
    print(path.name, sha(path))


def unpack(path, names):
    with zipfile.ZipFile(path) as src:
        require(
            sorted(src.namelist()) == sorted([*names, "SHA256SUMS"]), "archive members"
        )
        require(
            sum(i.file_size for i in src.infolist()) < 10_000_000, "archive too large"
        )
        files = {name: src.read(name) for name in names}
        require(
            src.read("SHA256SUMS").decode()
            == "".join(f"{digest(v)}  {k}\n" for k, v in files.items()),
            "archive checksum",
        )
    return files


def lock(work):
    raw = (work / "curves.npz").read_bytes()
    info = (work / "lab.json").read_bytes()
    meta = json.loads(info)
    require(sha(work / "inputs.npz") == meta["inputs"], "GPU input binding")
    rows = predictions(raw, meta)
    with np.load(work / "inputs.npz", allow_pickle=False) as data:
        require(keys(data) == [r["key"] for r in rows], "wrong roster")
    archive(
        work / BLIND,
        {
            "manifest.json": dump(manifest()),
            "lab.json": info,
            "curves.npz": raw,
            "predictions.csv": table(rows),
        },
    )


def replay(work, expected):
    require(sha(work / BLIND) == expected, "wrong published blind SHA")
    bundle = unpack(
        work / BLIND, ["manifest.json", "lab.json", "curves.npz", "predictions.csv"]
    )
    require(
        bundle["manifest.json"] == dump(manifest()), "check version and frozen files"
    )
    meta = json.loads(bundle["lab.json"])
    pred = predictions(bundle["curves.npz"], meta)
    require(bundle["predictions.csv"] == table(pred), "prediction mismatch")
    return meta, pred


def rr(stem):
    ann = wfdb.rdann(str(stem), "ii")
    require(
        set(ann.symbol) <= {"(", ")", "N", "p", "t"},
        "unexpected annotation vocabulary, stop before interpretation",
    )
    qrs = np.array(
        [
            int(i) - 100
            for i, c in zip(ann.sample, ann.symbol, strict=True)
            if c == "N" and 100 <= i < 4900
        ],
        int,
    )
    require((np.diff(qrs) > 0).all(), "unordered or duplicate QRS")
    return np.diff(qrs).tolist()


def reference(gaps):
    if len(gaps) < 5:
        return "too_few", None
    g = np.asarray(gaps, dtype=float)
    require((g > 0).all() and g.sum() < 4800, "invalid RR")
    m = float(np.median(g))
    if not 32 <= m <= 600:
        return "outside", m
    # No interval trimming. Both inequalities are inclusive.
    if np.median(np.abs(g - m)) * 20 > m or np.max(np.abs(g - m)) * 100 > 15 * m:
        return "variable", m
    return "stable", m


def wilson(k, n):
    z = 1.959963984540054
    mid = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return [float(max(0, mid - half)), float(min(1, mid + half))]


def score(pred, refs):
    require(
        [r["key"] for r in pred] == sorted(refs) and len(refs) == N,
        "prediction/reference keys",
    )
    groups = {name: [] for name in ("stable", "variable", "outside", "too_few")}
    for row in pred:
        key = row["key"]
        group, period = reference(refs[key])
        groups[group].append((period, [row[name] for name in ARMS] + [400]))
    report = {}
    for name, items in groups.items():
        n = len(items)
        report[name] = {"n": n}
        if not n:
            continue
        z = np.array([a for p, a in items])
        positive = z > 0
        p = np.array([np.nan if x is None else x for x, a in items])[:, None]
        hit = positive & (10 * abs(z - p) <= p)
        for j, arm in enumerate([*ARMS, "fixed400"]):
            k = int(hit[:, j].sum())
            d = {
                "answered": int(positive[:, j].sum()),
                "abstain": int((~positive[:, j]).sum()),
            }
            if name != "too_few":
                d.update(
                    hit=k,
                    hit95=wilson(k, n),
                    hit_rate=k / n,
                    conditional_rate=k / d["answered"] if d["answered"] else None,
                    hit5=int((20 * abs(z[:, j] - p[:, 0]) <= p[:, 0]).sum()),
                    hit2=int((50 * abs(z[:, j] - p[:, 0]) <= p[:, 0]).sum()),
                    half=int((10 * abs(2 * z[:, j] - p[:, 0]) <= p[:, 0]).sum()),
                    double=int((10 * abs(z[:, j] - 2 * p[:, 0]) <= 2 * p[:, 0]).sum()),
                )
            report[name][arm] = d
        if name != "stable":
            continue
        diff = hit[:, [0]].astype(float) - hit[:, 1:]
        rng = np.random.default_rng(1002017)
        resampled = diff[rng.integers(n, size=(10000, n))].mean(1)
        report[name]["paired"] = {
            arm: {
                "delta_pp": 100 * float(col.mean()),
                "gain": int((col > 0).sum()),
                "loss": int((col < 0).sum()),
                "ci95_pp": (
                    100 * np.quantile(resampled[:, j], [0.025, 0.975])
                ).tolist(),
            }
            for j, (arm, col) in enumerate(
                zip(["first.dip", "left28", "fixed400"], diff.T, strict=True)
            )
        }
        # Conditional null preserves both the empirical distribution and abstentions.
        rng = np.random.default_rng(1002018)
        k = int(hit[:, 0].sum())
        null = [
            int((10 * abs(rng.permutation(z[:, 0]) - p[:, 0]) <= p[:, 0]).sum())
            for _ in range(10000)
        ]
        report[name]["permutation_p"] = (1 + sum(v >= k for v in null)) / 10001
    a = report["stable"]
    n = a["n"]
    if n < 100:
        verdict = "insufficient"
    elif 5 * a["harmonic"]["hit"] >= 4 * n and a["permutation_p"] <= 0.05:
        verdict = "domain_signal"
    else:
        verdict = "not_supported"
    report["all_200"] = {
        "stable_fraction": n / N,
        "stable_and_hit_over_all": a.get("harmonic", {}).get("hit", 0) / N,
        "answered": sum(
            v.get("harmonic", {}).get("answered", 0) for v in report.values()
        ),
    }
    report.update(verdict=verdict, credit=CREDIT)
    return report


def reveal(work, expected):
    meta, pred = replay(work, expected)
    vault = work / "private"
    require(sha(work / "inputs.npz") == meta["inputs"], "input changed after lock")
    secret = (vault / "secret").read_bytes()
    roster, hashes = catalog(vault)
    mapping = {hmac.digest(secret, s.encode(), "sha256").hex(): s for s in roster}
    require(sorted(mapping) == [r["key"] for r in pred], "key mismatch")
    # Check the complete mapping BEFORE requesting any annotations.
    with np.load(work / "inputs.npz", allow_pickle=False) as data:
        for k, stem in mapping.items():
            for ext in (".dat", ".hea"):
                require(
                    sha(vault / (stem + ext)) == hashes[stem + ext], "signal changed"
                )
            require(
                np.array_equal(data[k], signal(vault / stem)[1]),
                "broken key/input link",
            )
    refs = {}
    for k, stem in mapping.items():
        fetch(vault, stem + ".ii", hashes[stem + ".ii"])
        refs[k] = rr(vault / stem)
    require(any(refs.values()), "no valid QRS, investigate annotation convention")
    archive(
        work / RESULT,
        {
            "blind.sha256": (expected + "\n").encode(),
            "rr.json": dump(refs),
            "summary.json": dump(score(pred, refs)),
        },
    )


def check(work, expected):
    _, pred = replay(work, expected)
    result = unpack(work / RESULT, ["blind.sha256", "rr.json", "summary.json"])
    require(result["blind.sha256"] == (expected + "\n").encode(), "wrong parent")
    summary = score(pred, json.loads(result["rr.json"]))
    require(dump(summary) == result["summary.json"], "summary mismatch")
    print("Reproduced", summary["verdict"], "stable n", summary["stable"]["n"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "lock", "replay", "reveal", "check"]
    )
    parser.add_argument("work", type=Path)
    parser.add_argument("--blind-sha")
    args = parser.parse_args()
    require(__debug__, "do not use -O")
    if args.action in {"prepare", "lock"}:
        {"prepare": prepare, "lock": lock}[args.action](args.work)
    else:
        require(
            re.fullmatch("[0-9a-f]{64}", args.blind_sha or ""),
            "provide the previously recorded --blind-sha",
        )
        {"replay": replay, "reveal": reveal, "check": check}[args.action](
            args.work, args.blind_sha
        )
        if args.action == "replay":
            print("All blind predictions reproduced, no labels read.")
