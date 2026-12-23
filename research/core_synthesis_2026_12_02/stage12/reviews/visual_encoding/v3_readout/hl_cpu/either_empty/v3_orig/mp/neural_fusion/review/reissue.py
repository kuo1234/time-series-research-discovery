"""Lab-only CPU reissue from nf_v1_results.zip. Never trains or runs inference."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ZIP_SHA = "6a39fee8cd92c28c20838b350f5d5a8b35b47d5dfea9adac277d1a9bfe7de639"
STATS_SHA = "e6e424b4acff62d433e4cb35890aec16b66d183a52f4c14e224cc255de1f33aa"
BATCHES = ("S10", "S11", "S12", "CLOSE3", "Q4")
TABLES = ("per_series", "events", "location_by_mask", "capacity", "normal_overlap")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(src, root):
    check(digest(src) == ZIP_SHA, "expected the original 9423e4f results ZIP")
    driver = root / "driver"
    driver.mkdir()
    with ZipFile(src) as z:
        def copy(member, target):
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(z.read(member))

        for name in ("nf.py", "nf_stats.py", "legacy.py"):
            copy("code/driver/" + name, driver / name)
        copy("protocol.json", root / "protocol.json")
        for b, table in itertools.product(BATCHES, TABLES):
            name = table + ".csv.gz"
            copy(f"{b}/tables/{name}", root / "scored" / b / name)
        for n in z.namelist():
            if n.startswith("summary/") and n.endswith(".csv"):
                copy(n, root / "original" / Path(n).name)
    path = driver / "nf_stats.py"
    check(digest(path) == STATS_SHA, "unexpected statistics driver")
    code = path.read_text()
    # Each entry in out has shape [draw, alpha, count] when resampling.
    before = "return np.stack(out, -4 if weights is not None else 0)"
    after = "return np.stack(out, axis=1 if weights is not None else 0)"
    line = '        out["pair_lo"], out["pair_hi"] = q95(da.mean(-1))'
    guard = '''        if da.shape != (DRAWS, len(sc.groups)):
            raise ValueError(f"unexpected paired array {da.shape}")
        out["pair_lo"], out["pair_hi"] = q95(da.mean(axis=1))'''
    check(code.count(before) == code.count(line) == 1, "patch site changed")
    code = code.replace(before, after).replace(line, guard)
    compile(code, "nf_stats.py", "exec")
    path.write_text(code)
    return driver


def fixture(driver):
    """Two groups, three paired draws. Compare to literal per-draw sampling."""
    sys.path.insert(0, str(driver))
    import numpy as np
    import nf_stats as stats

    check(Path(stats.__file__).resolve() == driver / "nf_stats.py", "unexpected module")
    sc = stats.Scope.__new__(stats.Scope)
    sc.groups, sc.alphas = ["a", "b"], list(stats.nf.ALPHAS)
    sc.unit_group = np.array([0, 0, 1, 1])
    # Two units from each background per draw, including repeated units.
    indices = [[0, 0, 2, 3], [0, 1, 2, 2], [1, 1, 3, 3]]
    weights = np.array([np.bincount(x, minlength=4) for x in indices])
    counts = np.array([[[3, 1, 0], [0, 0, 3], [0, 0, 3]],
                       [[0, 1, 3], [3, 0, 0], [1, 0, 2]],
                       [[1, 2, 2], [1, 0, 2], [0, 0, 3]],
                       [[2, 1, 1], [0, 1, 3], [3, 0, 0]]])
    expected = np.array([[counts[row[:2]].sum(0), counts[row[2:]].sum(0)] for row in indices])
    np.testing.assert_array_equal(sc.group_sums(counts, weights), expected)
    ref = counts[:, ::-1, :].copy()
    ref[:, :, 1] += 1
    arms = {"a": counts, "b": ref, "c": ref[::-1], "d": counts[::-1]}
    sc.counts = lambda key: arms[key]
    sc.pair_weights = lambda: weights

    def literal(key, row, alpha):
        def one(pair):
            scores = []
            for a in range(3):
                tp, fp, fn = arms[key][pair, a].sum(0)
                scores.append(2 * tp / (2 * tp + fp + fn))
            return max(scores) if alpha is None else scores[sc.alphas.index(alpha)]
        return (one(row[:2]) + one(row[2:])) / 2

    old = stats.DRAWS
    try:
        stats.DRAWS = len(indices)
        for alpha, interaction in itertools.product([None] + sc.alphas, [None, (("c",), ("d",))]):
            result = stats.contrast(sc, ("a",), ("b",), alpha, interaction=interaction)
            deltas = []
            for row in indices:
                a, b, c, d = (literal(key, row, alpha) for key in "abcd")
                deltas.append(a - b - (c - d if interaction else 0))
            np.testing.assert_allclose([result["pair_lo"], result["pair_hi"]],
                                       np.quantile(deltas, [0.025, 0.975]), atol=1e-12, rtol=0)
    finally:
        stats.DRAWS = old
    check(old == 10000 and stats.PAIR_SEED == 4219401, "unexpected bootstrap configuration")
    return stats


def verify_tables(old, new):
    # Keep all original denominators, estimates, group intervals and raw tables.
    permitted = {
        "contrasts": {"pair_lo", "pair_hi", "pair_lo_pp", "pair_hi_pp"},
        "paired_controls": {"pair_lo", "pair_hi", "pair_lo_pp", "pair_hi_pp"},
        "seed_stability": {"S_pair_lo_pp", "passes"},
        "seed_stability_summary": {"primary_pass", "direction_consistent", "stable_all_five"},
        "decisions": {"numeric_status", "claim_status", "gap"},
    }
    names = {p.name for p in old.glob("*.csv")}
    check(names == {p.name for p in new.glob("*.csv")}, "summary inventory changed")
    for n in sorted(names):
        base = Path(n).stem
        if base == "failures":
            continue  # filtered from the revised decisions
        if base not in permitted:
            check(digest(old / n) == digest(new / n), f"unexpected change to {n}")
            continue
        with (old / n).open() as f, (new / n).open() as g:
            left, right = csv.DictReader(f), csv.DictReader(g)
            check(left.fieldnames == right.fieldnames, n)
            for a, b in zip(left, right, strict=True):
                changed = {k for k in a if a[k] != b[k]}
                check(changed <= permitted[base], f"{n} changed {changed}")
                if base == "decisions" and changed:
                    check(a["scope"] == "S10-S12" and a["model"] == "N6", "unrelated verdict changed")


def supplemental(stats, scored, out):
    """Post hoc counts from the existing synthetic tables. No new inference."""
    pd = stats.pd
    blocks = {}
    for w, h, s, r in itertools.product([1, 2, 8, 24, 60, 120], [2, 4], [-1, 1], range(4)):
        name = f"neural-v1/Q4/2026122405/{w}/{h}/{s}/{r}"
        blocks[hashlib.sha256(name.encode()).hexdigest()[:24]] = h
    swaps, short, quiet = [], [], []
    for batch in BATCHES:
        folder = scored / batch
        meta = pd.read_csv(folder / "per_series.csv.gz", keep_default_na=False,
                           dtype={"key": str, "model_seed": str, "group": str}, low_memory=False)
        m = meta[(meta.direction == "Bi") & (meta.alpha == 0.1)]
        raw = m[(m["mode"] == "raw") & m.model_seed.isin(["NA", "26011"])]
        cols = ["key", "source", "T", "group", "gap", "condition", "width"]
        info = raw[raw.method == "N0"][cols].copy()
        check(info.key.is_unique, "duplicate metadata")
        strata = ["source", "T"]
        if batch == "Q4":
            check(set(info.group) == set(blocks), "unexpected Q4 block IDs")
            info["strength"] = info.group.map(blocks)
            strata += ["condition", "strength", "width"]
        if batch == "CLOSE3":
            strata += ["gap"]
        loc = pd.read_csv(folder / "location_by_mask.csv.gz", dtype={"key": str}, keep_default_na=False)
        loc = loc[(loc.direction == "Bi") & (loc.alpha == 0.1)]
        loc = loc.merge(info, on="key", how="left", validate="many_to_one")
        check(loc.source.notna().all(), "missing key")
        group = ["key", "mask", "bin"]
        check(not loc.duplicated(group + ["locator"]).any(), "duplicate locator")
        check(loc.groupby(group)[["N", "C", "TP", "FP", "FN", "TP11"]].nunique().eq(1).all().all(),
              "peak swap changed detection")
        check(loc.groupby(group).locator.nunique().eq(7).all(), "missing locator")
        loc["complete_in_bin"] = (loc.P == loc.N).astype(int)
        swaps.append(loc.groupby(strata + ["mask", "locator", "bin"], as_index=False).agg(
            N=("N", "sum"), C=("C", "sum"), P=("P", "sum"), series=("key", "size"),
            all_in_bin=("complete_in_bin", "sum")).assign(batch=batch))
        if batch == "CLOSE3":
            for gap in ("1", "4", "16", "60", "240", "near"):
                gaps = ["1", "4", "16"] if gap == "near" else [gap]
                inc = raw[raw.gap.astype(str).isin(gaps)]
                check(inc.key.nunique() == 112 * len(gaps), "incomplete gap")
                counts = ["N_one", "C_one", "P_one", "N_two60", "C_two60", "P_two60"]
                short.append(inc.groupby(["method", "model_seed"])[counts].sum().reset_index().assign(gap=gap))
        if batch.startswith("S"):
            quiet.append(m[(m["mode"] == "NF_QUIET") & (m.pure_normal == 1)].copy())
    q = pd.concat(quiet).groupby(["method", "model_seed", "T"], as_index=False).agg(
        n=("key", "size"), triggered=("alerted", "sum"), rate=("alerted", "mean"))
    check(q.n.eq(288).all(), "wrong pooled S normal denominator")
    stats.nf.write_csv(q.assign(meets_5pct=q.rate <= .05), out / "quiet_by_T.csv")
    stats.nf.write_csv(pd.concat(short), out / "close_by_gap.csv")
    stats.nf.write_csv(pd.concat(swaps), out / "swap_by_group.csv")


def package(out, archive):
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{digest(out / n)}  {n}\n" for n in names))
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        for n in names + ["SHA256SUMS"]:
            z.write(out / n, n)
    with ZipFile(archive) as z:
        check(z.testzip() is None, "corrupt ZIP")
        for n in names:
            check(hashlib.sha256(z.read(n)).hexdigest() == digest(out / n), n)
    with archive.with_suffix(".zip.sha256").open("x") as f:
        f.write(f"{digest(archive)}  {archive.name}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip", type=Path)
    ap.add_argument("output", type=Path, help="a new directory")
    ap.add_argument("--prepare-only", action="store_true", help="check the ZIP and compile the patch only")
    args = ap.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        driver = prepare(args.zip, root)
        out = work / "release"
        out.mkdir()
        shutil.copyfile(driver / "nf_stats.py", out / "nf_stats.py")
        shutil.copyfile(__file__, out / "reissue.py")
        if args.prepare_only:
            print("ZIP verified and patch compiled. No statistics run.")
            return
        stats = fixture(driver)
        check(stats.pd.__version__ == "2.3.3" and stats.np.__version__ == "1.26.4",
              "use the original pandas 2.3.3 and NumPy 1.26.4")
        summary = out / "summary"
        scored = root / "scored"
        subprocess.run([sys.executable, "-B", str(driver / "nf_stats.py"),
                        "--scored", str(scored), "--out", str(summary)], check=True)
        verify_tables(root / "original", summary)
        supplemental(stats, scored, out)
        report = dict(input_sha256=ZIP_SHA, original_stats_sha256=STATS_SHA, draws=stats.DRAWS,
                      paired_seed=stats.PAIR_SEED, axes=["draw", "group"], fixture="PASS",
                      invariant_tables="PASS", pandas=stats.pd.__version__, numpy=stats.np.__version__,
                      scope="paired interval correction and post hoc synthetic diagnostics only")
        (out / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    package(out, work / "nf_v1_stats_r1.zip")
    print(work / "nf_v1_stats_r1.zip")


if __name__ == "__main__":
    main()
