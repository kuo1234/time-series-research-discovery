"""PR #123 review of 99489d7. CPU only. No model or raw labels are opened.
Usage from stage12 (Python >=3.11, NumPy, pandas, optional zstd):
  python3 reviews/pr123_review4.py [--release /path/to/s12_period_point_scores.tar.zst]
  python3 reviews/pr123_review4.py --check-store /path/to/S7/scores
  python3 reviews/pr123_review4.py --check-scores /path/to/out/full/scores
The last two forms check local B0 or saved L12_B0 only. Neither certifies other arms
or replace the runner's per-input and run-identity checks.
"""

import argparse
import gzip
import hashlib
import io
import itertools
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "S12_PREFIX"
F = ROOT / "S12_FUSE"
V = F / "V"
E = F / "E"
A = ROOT / "S12_X/CALIBRATION"
INDEX = Path(__file__).with_name("pr123_v_fix240.csv")
RELEASE = "497a577105b91cb3eaceb43eba05e2f354629e118b930553fac8cdb07af7cca8"
INDEX_SHA = "91b5a5a961f1721e086ff3b9461d2cf14ad25c23a436317ff21e3d07abd84fce"
METRICS = ["VUS-PR", "AUC-PR", "recall"]


def read(path, **kw):
    return pd.read_csv(path, float_precision="round_trip", **kw)


def sha(s):
    return hashlib.sha256(s).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(s):
    return sha(s.encode())[:24]


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def cohort():
    meta = (
        read(F / "L/series.csv", usecols=["id", "group", "E"])
        .drop_duplicates()
        .set_index("id", verify_integrity=True)
    )
    per = read(
        ROOT / "S12_PERIOD/series.csv", usecols=["id", "group_id", "T", "train_end", "stratum", "half"]
    ).set_index("id", verify_integrity=True)
    assert per.index.symmetric_difference(meta.index).empty and len(meta) == 559
    df = per.join(meta)
    assert (df.group_id == df.group).all() and df.groupby("group").E.nunique().max() == 1
    for name, expected in [
        ("cost_metadata.csv", "30899f3f53e79608176188ec1d7efc4fec43f2d2358cddaaff5f186a47c2563e"),
        ("evaluation_metadata.csv", "63d6aaca1fb4752844c8297a2befbfec74ca5e3cc383259f0da58b38e2a2fa77"),
    ]:
        check(digest(V / name) == expected, name)
        frozen = read(V / name).set_index("id", verify_integrity=True)
        pd.testing.assert_frame_equal(
            frozen.sort_index(), df.loc[df.E == 0, frozen.columns].sort_index()
        )
    return df


def v_cost(df):
    rows = df[df.E == 0].copy()
    assert len(rows) == 450 and rows.group.nunique() == 217
    trial = V / "out/retry2/cost-output-retry2"
    man = json.loads((trial / "manifest.json").read_text())
    assert man["labels_loaded"] is False and man["gpu_memory_fraction"] == 0.25
    for k, path in [
        ("timings", trial / "timings.csv"),
        ("samples", trial / "samples.csv"),
        ("cost_trial_code", V / "cost_trial.py"),
        ("cost_metadata", V / "cost_metadata.csv"),
    ]:
        assert digest(path) == man[k + "_sha256"]
    t = read(trial / "timings.csv").set_index("series_id")
    longest = rows.reset_index().sort_values(["T", "id"], ascending=[False, True]).id.head(5).tolist()
    assert longest == man["sample_ids"] == t.index.tolist() == read(trial / "samples.csv").id.tolist()
    assert (t.l12_b0_max_abs_diff_vs_s7 == 0).all()
    n = (rows["T"] - 240) // 60 + 1
    count = (rows["T"] // 60 * 60 - rows.train_end - 240) // 60 + 1
    old = (rows["T"] - rows.train_end - 240) // 60 + 1
    k = (count + 99) // 100
    print(
        "V candidate windows, K, T-only differences, K differences",
        count.sum(),
        k.sum(),
        sum(old != count),
        sum((old + 99) // 100 != k),
    )
    for sid in k.index[(old + 99) // 100 != k]:
        print("  tail", sid, old[sid], count[sid], k[sid])
    assert (n.loc[t.index].to_numpy() == t.n_views).all() and (t.n_references == 1500).all()
    pair = t.filter(like="score_").sum(axis=1)
    fixed = t.encode_seconds + t.pcw_l6_seconds + t.pcw_l12_seconds
    all_s = t.elapsed_seconds.sum()
    lin = n.sum() * fixed.sum() / t.n_views.sum() / 3600
    quad = (n * n).sum() * pair.sum() / (t.n_views**2).sum() / 3600
    capped = (n * n.clip(upper=1500)).sum() * pair.sum() / (t.n_views * t.n_references).sum() / 3600
    print(
        "Pilot elapsed total, B0 share, L6 PCW+OM share, unique raw hashes",
        round(all_s, 2),
        round((t.score_l12_b0_seconds + t.score_l6_b0_seconds).sum() / all_s, 5),
        round((t.pcw_l6_seconds + t.score_l6_omperm_seconds).sum() / all_s, 5),
        t.x_sha256.nunique(),
    )
    print(
        "Cost sensitivities (not ETAs): views, n<=1500, linear h, total n^2 h, total n*min(n,1500) h",
        n.sum(),
        sum(n <= 1500),
        *[round(z, 3) for z in (lin, lin + quad, lin + capped)],
    )
    return t


def read_index():
    check(digest(INDEX) == INDEX_SHA, "FIX240 index checksum")
    ref = read(INDEX).set_index("id", verify_integrity=True)
    check(len(ref) == 450 and ref.key.is_unique, "FIX240 index count")
    return ref


def verify_store(folder):
    refs = read_index()
    for sid, r in refs.iterrows():
        check(key(sid) == r.key, sid)
        b = np.load(folder / r.key / "B0.npy", allow_pickle=False)
        check(
            b.shape == (r["T"],) and b.dtype.str == "<f4" and sha(b.tobytes()) == r.values_sha256, sid
        )
    print("PASS: all 450 local S7 B0 arrays match release FIX240 byte for byte")


def verify_full_scores(folder):
    refs = read_index()
    for sid, r in refs.iterrows():
        with np.load(folder / (r.key + ".npz"), allow_pickle=False) as f:
            check(str(f["id"].item()) == sid and key(sid) == r.key, sid)
            b = f["L12_B0"]
            check(
                b.shape == (r["T"],) and b.dtype.str == "<f4" and sha(b.tobytes()) == r.values_sha256,
                sid,
            )
    print("PASS: all 450 saved L12_B0 arrays match release FIX240 byte for byte")


def release_index(archive, df, t, samples):
    check(digest(archive) == RELEASE, "release checksum")
    names = {key(s): s for s in df.index}
    assert len(names) == 559
    records = {}
    example = {}
    with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for m in tar:
                name = Path(m.name)
                if name.name != "FIX240.npy":
                    continue
                sid = names[name.parent.name]
                if df.at[sid, "E"] != 0 and sid not in samples:
                    continue
                buf = tar.extractfile(m).read()
                values = np.load(io.BytesIO(buf), allow_pickle=False)
                length = int(df.at[sid, "T"])
                check(
                    values.dtype.str == "<f4"
                    and values.shape == (length,)
                    and np.isfinite(values).all(),
                    sid,
                )
                if df.at[sid, "E"] == 0:
                    check(sid not in records, sid)
                    records[sid] = dict(
                        id=sid,
                        key=key(sid),
                        T=length,
                        train_end=int(df.at[sid, "train_end"]),
                        dtype=values.dtype.str,
                        npy_sha256=sha(buf),
                        values_sha256=sha(values.tobytes()),
                    )
                else:
                    # Only previously disclosed Part E cases, never E0.
                    r = samples[sid]
                    assert r.cut == df.at[sid, "train_end"]
                    pre = np.quantile(values[: r.cut].astype(float), 0.99)
                    test = np.quantile(values[r.cut :].astype(float), 0.99)
                    z = values[r.lo : r.hi].astype(float)
                    pos = np.arange(r.lo, r.hi)
                    normal = (pos < r.a) | (pos >= r.b)

                    def burden(tau):
                        fp = normal & (z > tau)
                        return int(fp.sum()), int((fp & ~np.r_[False, fp[:-1]]).sum())

                    assert burden(pre) == (r.fp, r.segments)
                    example[sid.split("::")[1][:3]] = (*burden(pre), *burden(test))
        proc.stdout.read()
    check(proc.returncode == 0 and len(records) == 450, "incomplete release")
    for sid, r in t.iterrows():
        check(records[sid]["values_sha256"] == r.l12_b0_sha256, sid)
    data = (
        pd.DataFrame([records[s] for s in sorted(records)])
        .to_csv(index=False, lineterminator="\n")
        .encode()
    )
    check(sha(data) == INDEX_SHA and data == INDEX.read_bytes(), "release index byte mismatch")
    print("FIX240 450 arrays rebuilt; all 5 COST raw-value SHA match release", sha(data))
    assert len(example) == 11
    print(
        "E1 B0 only, fixed Part E region. FP points/runs: prefix vs test p99",
        np.sum(list(example.values()), axis=0).tolist(),
    )
    print("E1 per case", dict(sorted(example.items())))


def prefix_review(df):
    """Rebuild published tables only. No label files or remote scoring."""
    for line in (P / "outputs.sha256").read_text().splitlines():
        expected, name = line.split()
        assert digest(P / name) == expected
    q = read(P / "series.csv").set_index("id", verify_integrity=True)
    d = json.loads((P / "results.json").read_text())
    arms = json.loads((P / "arms.json").read_text())
    audit = json.loads((P / "calibration.json").read_text())
    assert d["calibration"] == audit and d["check"] == json.loads((P / "check.json").read_text())
    assert d["check"]["pass"] and not d["check"]["original_rule_pass"]
    assert set(arms) == set(q.index) == set(df.index)
    for name in ["T", "train_end", "group_id", "half", "stratum"]:
        assert (df.loc[q.index, name] == q[name]).all()
    usable = q[q.status == "ok"]
    assert len(usable) == 489 and usable.group_id.nunique() == 166
    assert (q.status == "insufficient").sum() == 70
    assert q.groupby("group_id").half.nunique().max() == 1
    constants = {i for i, r in audit["constant_prefix"].items() if "scores" in r}
    targets = set(audit["targets"])
    assert len(targets) == 4 and len(constants) == 2 and not constants & targets
    assert all(df.at[s, "E"] == 0 for s in constants | targets)
    for s, r in audit["targets"].items():
        assert r["max_abs"] == 0 and r["cut"] == df.at[s, "train_end"]
        for m in METRICS:
            assert np.isclose(r["new"][m], arms[s]["F1L"][m], rtol=0, atol=1e-12)
    print(
        "PREFIX E0 calibration IDs, mask and constant",
        sorted(s.split("::")[1][:3] for s in targets),
        sorted(s.split("::")[1][:3] for s in constants),
    )
    for sid in constants:
        arms[sid].update(audit["constant_prefix"][sid]["scores"])
    cells = ["".join(s) for s in itertools.product("fp", repeat=3)]
    for name in cells + ["F1", "F1L", "F2", "F2-PREF", "L"]:
        for m in METRICS:
            assert np.allclose(
                usable[name + "_" + m], [arms[i][name][m] for i in usable.index], rtol=0, atol=1e-12
            )

    # Each combination of group count and seed uses the identical sample indices.
    # Repeated samples are represented as integer weights for independent evaluation.
    def verify(data, records, kind):
        masks = {}
        cols = {}

        def get(label, m):
            def val(arm):
                return data[arm + "_" + m]

            if label.startswith("level "):
                return val(label.split()[1])
            if label.startswith(("main ", "interaction ")):
                factors = label.split()[1].split("×")
                signs = {
                    c: np.prod([1 if c["NCR".index(f)] == "p" else -1 for f in factors]) for c in cells
                }
                return sum(signs[c] * val(c) for c in cells) / (2 ** (3 - len(factors)))
            if label.startswith("path "):
                left, right = label.split()[-1].split("→")
                return val(right) - val(left)
            right, left = label.removeprefix("gap ").split(" − ")
            return val(right) - val(left)

        if kind == "controls":
            for col in records:
                cols[col] = data[col]
        else:
            for label in records:
                for m in METRICS:
                    cols[(label, m)] = get(label, m)
        table = pd.DataFrame(cols, index=data.index)
        grouped = table.groupby(data.group_id, sort=True).mean()
        for col in table:
            valid = grouped[col].dropna()
            n = len(valid)
            exp = records[col] if kind == "controls" else records[col[0]][col[1]]
            assert (exp["groups"], exp["n"]) == (n, table[col].notna().sum())
            if not n:
                assert exp["estimate"] is None
                continue
            masks.setdefault(tuple(valid.index), []).append((col, exp))
        for idx, items in masks.items():
            n = len(idx)
            draws = np.random.default_rng(202712162000).integers(n, size=(10000, n))
            counts = np.zeros((10000, n), dtype=np.int32)
            np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
            values = grouped.loc[list(idx), [c for c, _ in items]].to_numpy()
            boot = (counts @ values) / n
            computed = np.vstack([values.mean(0), np.quantile(boot, [0.025, 0.975], axis=0)])
            target = np.array([[r[k] for k in ("estimate", "lo", "hi")] for _, r in items]).T
            assert np.allclose(computed, target, rtol=0, atol=1e-12), (
                kind,
                np.max(abs(computed - target)),
            )
        return len(cols)

    assert (d["replicates"], d["seed"]) == (10000, 202712162000)
    for kind in ["comparisons", "p2_groups", "controls"]:
        total = 0
        for scope, records in d[kind].items():
            sub = usable
            if kind == "p2_groups":
                sub = sub[sub.p2_group == scope]
            elif scope == "const_prefix":
                sub = sub[sub.const_prefix == True]
            elif scope != "all":
                for part in scope.split("/"):
                    sub = sub[sub["half" if part in ("dev", "validation") else "stratum"] == part]
            total += verify(sub, records, kind)
        print("PREFIX published estimates/n/groups/CI reproduced", kind, total)
    for label in ["F1 − ppp", "F1 − fff"]:
        for metric in METRICS:
            e = d["comparisons"]["all"][label][metric]
            print(label, metric, *[round(e[k], 7) for k in ("estimate", "lo", "hi")])
    print("F1 share of ppp-to-fff gap (VUS, AP, recall)")
    for m in METRICS:
        res = d["comparisons"]["all"]
        print(m, round(-res["F1 − ppp"][m]["estimate"] / res["gap ppp − fff"][m]["estimate"], 6))
    for metric, col in [("ppp", "FIX240-PREF_VUS-PR"), ("fff", "FIX240_VUS-PR")]:
        old = read(ROOT / "S12_PERIOD/series.csv", usecols=["id", col]).set_index("id")
        delta = (usable[metric + "_VUS-PR"] - old.loc[usable.index, col]).abs()
        assert (delta > 1e-9).sum() == d["check"][metric]["over_tol"]
        assert abs(delta.max() - d["check"][metric]["max"]) < 1e-12
        print("Corner", metric, len(delta), sum(delta > 1e-9), delta.max())
    # Complete prefix windows on a zero-based 240/60 grid.
    avail = ((df.train_end - 240) // 60 + 1).clip(lower=0)
    assert ((avail.loc[q.index] >= 6) == (q.status == "ok")).all()
    assert (avail.loc[usable.index] == usable["first"]).all()
    e1 = df[df.E == 1]
    n = avail.loc[e1.index]
    print("E1 n/groups, strata", len(e1), e1.group.nunique(), e1.stratum.value_counts().to_dict())
    print(
        "E1 complete prefix windows per donor group", n.groupby(e1.group).sum().sort_values().to_list()
    )
    for k in [3, 6, 16, 64, 256, 1500]:
        print(
            "E1 prefix budget: K, self eligible series/groups before legality",
            k,
            int((n >= k).sum()),
            e1[n >= k].group.nunique(),
        )
    excluded = e1[n < 6]
    print(
        "E1 insufficient IDs at first PREFIX query",
        sorted(s.split("::")[1][:3] for s in excluded.index),
    )


def rank(m, first):
    seen = np.zeros(len(m), dtype=bool)
    k = (len(m) + 99) // 100
    choices = []
    for i in np.argsort(-m, kind="stable"):
        if not seen[i]:
            choices.append(first + 60 * i)
            seen[max(i - 1, 0) : i + 2] = True
            if len(choices) == k:
                return np.array(choices)
    raise ValueError("incomplete window budget")


def part_e(df):
    meta = json.loads((E / "archive.json").read_text())
    assert digest(E / "means.f64.gz") == meta["means_sha256"]
    raw = gzip.decompress((E / "means.f64.gz").read_bytes())
    e = read(E / "events.csv", dtype={"id": str}).set_index(
        ["id", "region", "system"], verify_integrity=True
    )
    prefix = read(E / "prefix.csv", dtype={"id": str}).set_index(
        ["id", "region", "branch"], verify_integrity=True
    )
    offset = points = 0
    means = {}
    for item in meta["records"]:
        idx = tuple(item[n] for n in ("id", "region", "system"))
        assert idx not in means
        r = e.loc[idx]
        start = r.cut + ((r.lo - r.cut + 59) // 60) * 60
        n = (r.hi - start - 240) // 60 + 1
        assert (start, n, offset, points) == tuple(
            item[s] for s in ("first", "n", "offset", "points_offset")
        )
        assert item["step"] == 60 and item["width"] == 240 and n == r.N and (n + 99) // 100 == r.K
        chunk = raw[offset : offset + 8 * n]
        offset += 8 * n
        points += 8 * r["T"]
        assert sha(chunk) == item["sha256"]
        m = np.frombuffer(chunk, dtype="<f8")
        means[idx] = m
        sel = rank(m, start)
        assert " ".join(map(str, sel)) == r.selected
        hits = (sel < r.b) & (sel + 240 > r.a)
        assert int(hits.any()) == r.hit and (~hits).sum() == r.normal_windows
    assert offset == len(raw) and len(e) == len(means) == 567
    print("E verified columns: all selected starts, budget, hits, normal windows", len(e), offset // 8)
    for anchor in ["sh", "a0"]:
        q = prefix.loc["806", "C", anchor]
        assert (
            q.reason == "constant"
            and q.distinct == 1
            and q.prefix_n == 234
            and q.fallback_points == 702
        )
        for mode in ["mean", "max"]:
            r = e.loc["806", "C", mode + "+" + anchor]
            b = e.loc["806", "C", "B0"]
            assert (r.hit, r.selected, r.fp, r.segments) == (b.hit, b.selected, b.fp, b.segments)
    for region in ["C", "C_unit", "C_partial"]:
        for sys in ["mean+sh", "max+sh"]:
            s = e.xs((region, sys), level=(1, 2))
            print(region, sys, "hit/fp", s.hit.sum(), int(s.fp.sum()))
    cal = read(A / "out/results.csv", dtype={"id": str}).set_index(["id", "arm"], verify_integrity=True)
    weights = read(A / "out/weights.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    manifest = json.loads((A / "out/manifest.json").read_text())
    assert digest(A / "run.py") == manifest["code_sha256"]
    assert digest(E / "archive.json") == manifest["archive_json_sha256"]
    assert digest(E / "events.csv") == manifest["events_csv_sha256"]
    assert meta["points_sha256"] == manifest["points_sha256_expected_and_verified"]
    for name, h in manifest["output_sha256"].items():
        assert digest(A / "out" / name) == h
    assert len(cal) == 77 and len(weights) == 11
    sids = read(ROOT / "S12_X/A/series.csv", usecols=["id"]).id
    samples = {
        s: e.loc[(s.split("::")[1][:3], "main", "B0")] for s in sids if s.split("::")[1][:3] != "134"
    }

    assert len(samples) == 11 and all(df.at[s, "E"] == 1 for s in samples)
    aliases = {s.split("::")[1][:3]: df.at[s, "group"] for s in samples}
    assert set(aliases) == set(weights.index)
    for i, j in itertools.combinations(weights.index, 2):
        assert (weights.at[i, "group"] == weights.at[j, "group"]) == (aliases[i] == aliases[j])
    for i, w in weights.iterrows():
        r = e.loc[i, "main", "B0"]
        weight = 0.5 * w.r_W6 / (w.r_W6 + w.r_B0)
        assert abs(w.w_W6_ZR - weight) < 1e-12 and w.w_W6_RR == w.w_W6_ZR
        z = {}
        for code in ["B0", "W6"]:
            pr = prefix.loc[i, "main", code]
            z[code] = (means[i, "main", code] - pr["median"]) / pr.scale
        for code in ("B0", "Z50", "ZR", "RR", "Z25", "Z75", "R50"):
            u = cal.loc[i, code]
            selected = np.fromstring(u.selected, sep=" ", dtype=int)
            assert len(selected) == r.K == u.K and u.N == r.N and all(np.diff(np.sort(selected)) >= 120)
            assert (
                (selected >= r.cut).all()
                and (selected + 240 <= r.hi).all()
                and ((selected - r.cut) % 60 == 0).all()
            )
            hit = (selected < r.b) & (selected + 240 > r.a)
            assert int(hit.any()) == u.hit and (~hit).sum() == u.normal_windows
            if code in ["B0", "Z50"]:
                orig = e.loc[i, "main", "B0" if code == "B0" else "mean+W6"]
                assert (orig.selected, orig.hit, orig.fp, orig.segments) == (
                    u.selected,
                    u.hit,
                    u.fp_points,
                    u.fp_segments,
                )
                assert max(abs(orig.AP - u.AP), abs(orig.VUS - u.VUS_PR)) < 1e-12
            if code.startswith("Z"):
                w6 = {"Z50": 0.5, "Z25": 0.75, "Z75": 0.25, "ZR": weight}[code]
                est = (1 - w6) * z["B0"] + w6 * z["W6"]
                assert np.array_equal(rank(est, r.cut), selected), (i, code)
        triple = (
            4 * (means[i, "main", "F-IND"] + means[i, "main", "F-PERM"]) - 5 * means[i, "main", "F"]
        ) / 3
        assert np.max(abs(triple - means[i, "main", "F-IND-PERM"])) < 1e-9
    summary = read(A / "out/summary.csv").set_index("arm")
    for name, r in summary.iterrows():
        part = cal.xs(name, level=1)
        grouped = part.groupby("group")[["hit", "AP", "VUS_PR"]].mean().mean()
        assert np.allclose(
            grouped,
            [r.group_equal_hit_rate, r.group_equal_AP, r.group_equal_VUS_PR],
            atol=1e-12,
            rtol=0,
        )
        assert (
            part.hit.sum(),
            part.normal_windows.sum(),
            part.fp_points.sum(),
            part.fp_segments.sum(),
        ) == (r.series_hit, r.normal_windows, r.fp_points, r.fp_segments)
    sel = cal.selected.unstack()
    print(
        "E calibration: 77 recorded selections, 44 Z rankings independently rebuilt; ZR vs Z75 identical lists",
        sum(sel.ZR == sel.Z75),
    )
    for arm in ["W6", "mean+W6", "F", "F-IND-PERM"]:
        q = e.xs(("main", arm), level=(1, 2)).drop("134")
        print(arm, sorted(q.index[q.hit == 1]), int(q.fp.sum()), int(q.segments.sum()))
    for name in ["Z25", "Z50", "R50"]:
        q = cal.xs(name, level=1)
        print(name, sorted(q.index[q.hit == 1]))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--release", type=Path)
    opt.add_argument("--check-scores", type=Path)
    opt.add_argument("--check-store", type=Path)
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit")
    if opts.check_store is not None:
        verify_store(opts.check_store)
        return
    if opts.check_scores is not None:
        verify_full_scores(opts.check_scores)
        return
    df = cohort()
    t = v_cost(df)
    ref = read_index()
    assert set(ref.index) == set(df[df.E == 0].index)
    assert (ref.loc[t.index, "values_sha256"] == t.l12_b0_sha256).all()
    prefix_review(df)
    samples = part_e(df)
    if opts.release is not None:
        release_index(opts.release, df, t, samples)


if __name__ == "__main__":
    main()
