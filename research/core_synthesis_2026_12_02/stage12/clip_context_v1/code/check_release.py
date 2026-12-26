"""Post-freeze release checker (agent C; new file written after the freeze, never used to produce results).

    python -B check_release.py PUBLIC_DIR [--seal PRED_STAGE_DIR ...] [--expect dev=288:64,confirm=1152:256]
                               [--stages dev,confirm]

Why it exists. The frozen check_bundle.py computes the expected synthetic row counts in check_risk and
check_series as len(set(keys)) * ... * stage.nunique(). That assumes every stage holds the same keys. The DEV
(288 D keys) and CONFIRM (1,152 D keys) keys are disjoint and of different sizes, so a correct dev+confirm tree
fails it (file risk rows 34,560 expected as 69,120; settings 11,520 expected as 23,040). With one stage the
formula is right, which is why the DEV-only runs passed.

What it does. check_bundle.py is imported unchanged. For the stage-keyed (synthetic) calls only, its
check_series / check_risk are replaced by strict versions. They keep every frozen check except the wrong count
and add exact (stage, key) joins against the roster, per-stage counts, a complete method x direction (x alpha)
grid per (stage, key) and stage-aware uniqueness. The U calls (no stage column) go to the frozen functions
untouched. check_bundle.main then runs as usual (required files, U checks, decision recomputation, SHA256SUMS,
seals). On top of that, every synthetic table is checked per stage against explicit D/M key counts
(EXPECT, or --expect) and joined on (stage, key) / (stage, mkey).

Stages: by default the stages present in synth/roster.csv. They must include dev. Confirm is also required as
soon as decision.json carries a confirm M or D block. --stages fixes the exact set.
Exit 0 only when the final line is "CHECK_RELEASE OK".
"""
import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import check_bundle as cb                      # frozen; imported, never modified

FROZEN_SERIES, FROZEN_RISK = cb.check_series, cb.check_risk
METHODS, DIRS, ALPHAS = cb.METHODS, cb.DIRS, cb.ALPHAS
STAGE_ORDER = ("dev", "confirm")
EXPECT = {"dev": {"D": 288, "M": 64}, "confirm": {"D": 1152, "M": 256}}   # SEAL.json counts / manifest split sizes
SETTINGS = len(METHODS) * len(DIRS)                    # 8 official settings per key
RISK_ROWS = SETTINGS * len(ALPHAS)                     # 24 file risk rows per key
SERIES_ROWS = 33                                       # official rows per key x method x direction (frozen rule)
QUERIES, PAIR_ROWS = 4, 7                              # M: 4 queries per mkey; N0/P + 3 methods x {new, mixed}
PER_KEY = {"references.csv": (["key"], 1),
           "matched_k.csv": (["key", "method", "ref_method", "direction", "alpha", "side"], 12),
           "swap_peaks.csv": (["key", "direction", "alpha", "segments_from", "peaks_from"], 4)}
UNIQUE = {"metrics.csv": ["scope", "group", "method", "direction", "mode", "alpha", "metric", "weight"],
          "paired.csv": ["scope", "direction", "method", "ref_method", "metric", "mode", "alpha", "kind", "weight"],
          "drop_one.csv": ["scope", "direction", "method", "ref_method", "metric", "mode", "alpha", "kind", "weight",
                           "removed"],
          "mechanism.csv": ["direction", "scope", "family", "width", "quantity"]}
RISK_SUM = ["events", "alerts", "TP", "FP", "FN", "covered", "exact"]
CTX = {}


def need(ok, msg, errs):
    cb.need(bool(ok), msg, errs)


def pairs_of(t, a="stage", b="key"):
    return set(zip(t[a].astype(str), t[b].astype(str)))


def diff_msg(got, exp):
    miss, extra = sorted(exp - got), sorted(got - exp)
    return f"missing {len(miss)} {miss[:3]}, extra {len(extra)} {extra[:3]}"


def stage_sizes(t, col="stage", key="key"):
    return {s: int(n) for s, n in t.groupby(col)[key].nunique().items()}


# ----------------------------------------------------------------------------- strict replacements
def strict_series(s, roster, where, errs, stage_col="stage"):
    ids = ["key", "method", "direction", "mode", "alpha", "metric", stage_col]
    need(not s.duplicated(ids).any(), f"{where}: duplicate official rows", errs)
    per = s.groupby([stage_col, "key", "method", "direction"]).size()
    need((per == SERIES_ROWS).all(), f"{where}: {SERIES_ROWS} official rows per stage x key x method x direction", errs)
    exp, got = pairs_of(roster), pairs_of(s, stage_col)
    need(got == exp, f"{where}: series (stage, key) differ from roster: {diff_msg(got, exp)}", errs)
    grid = per.reset_index().groupby([stage_col, "key"]).apply(
        lambda g: set(zip(g["method"], g["direction"])) == {(m, d) for m in METHODS for d in DIRS}, include_groups=False)
    need(bool(grid.all()) if len(grid) else False, f"{where}: every (stage, key) needs all {SETTINGS} settings", errs)
    for st, n in roster.groupby("stage")["key"].nunique().items():
        k = int((per.index.get_level_values(0) == st).sum())
        need(k == n * SETTINGS, f"{where}: settings in stage {st} {k} != {n} keys x {SETTINGS}", errs)


def strict_risk(risk, roster, where, errs, stage_col="stage"):
    f = risk[risk["level"] == "file"] if "level" in risk else risk
    ids = ["key", "method", "direction", "alpha", stage_col]
    dup = f.duplicated(ids).any()
    need(not dup, f"{where}: duplicate file risk rows", errs)
    exp, got = pairs_of(roster), pairs_of(f, stage_col)
    need(got == exp, f"{where}: risk (stage, key) differ from roster: {diff_msg(got, exp)}", errs)
    for st, n in roster.groupby("stage")["key"].nunique().items():
        k = int((f[stage_col] == st).sum())
        need(k == n * RISK_ROWS, f"{where}: file risk rows in stage {st} {k} != {n} keys x {RISK_ROWS}", errs)
    full = {(m, d, a) for m in METHODS for d in DIRS for a in ALPHAS}
    grid = f.groupby([stage_col, "key"]).apply(lambda g: set(zip(g["method"], g["direction"], g["alpha"])) == full,
                                               include_groups=False)
    need(bool(grid.all()) if len(grid) else False, f"{where}: every (stage, key) needs all {RISK_ROWS} risk rows", errs)
    need(set(f["alpha"]) == set(ALPHAS) and set(f["method"]) == set(METHODS) and set(f["direction"]) == set(DIRS),
         f"{where}: method/direction/alpha keys", errs)
    num = lambda c: pd.to_numeric(risk[c])
    for b in cb.BINS:
        need(((num(f"{b}_E") <= num(f"{b}_C")) & (num(f"{b}_C") <= num(f"{b}_N"))).all(),
             f"{where}: exact <= covered <= N ({b})", errs)
    need((num("FN") == num("events") - num("covered")).all(), f"{where}: FN = N - covered", errs)
    need((num("covered") == num("all_C")).all() and (num("events") == num("all_N")).all(), f"{where}: all-bin", errs)
    if dup:
        return                                          # the frozen many_to_one join would raise; already failing
    j = f.merge(f[f["method"] == "N0"], on=["key", "direction", "alpha", stage_col], suffixes=("", "_ref"), how="left",
                validate="many_to_one")
    need(j["level_ref"].notna().all() if "level_ref" in j else j["events_ref"].notna().all(),
         f"{where}: N0 reference row per (stage, key, direction, alpha)", errs)
    for b in cb.BINS:
        for x, c in (("ex", "E"), ("cov", "C")):
            lhs = pd.to_numeric(j[f"{b}_{x}_new"]) - pd.to_numeric(j[f"{b}_{x}_lost"])
            rhs = pd.to_numeric(j[f"{b}_{c}"]) - pd.to_numeric(j[f"{b}_{c}_ref"])
            need((lhs == rhs).all(), f"{where}: gained - lost = method hits - N0 hits ({b} {x})", errs)


def _guard(fn, where, errs, *a):
    try:
        fn(*a)
    except Exception as e:                              # noqa: BLE001  (a malformed table must fail, not crash)
        errs.append(f"{where}: {type(e).__name__}: {str(e)[:200]}")


def patched_series(s, keys, where, errs, stage_col=None):
    if stage_col is None:
        return FROZEN_SERIES(s, keys, where, errs)
    ro = CTX["roster"]
    need(list(keys) == list(ro["key"]), f"{where}: roster passed by check_bundle differs", errs)
    _guard(strict_series, where + " series", errs, s, ro, where, errs, stage_col)


def patched_risk(risk, where, errs, keys, stage_col=None):
    if stage_col is None:
        return FROZEN_RISK(risk, where, errs, keys)
    ro = CTX["roster"]
    need(list(keys) == list(ro["key"]), f"{where}: roster passed by check_bundle differs", errs)
    _guard(strict_risk, where + " risk", errs, risk, ro, where, errs, stage_col)


# ----------------------------------------------------------------------------- per-stage synthetic tables
def required_stages(pub, ro, forced):
    if forced:
        return list(forced)
    st = [s for s in STAGE_ORDER if s in set(ro["stage"])]
    dec = json.loads((pub / "decision.json").read_text()) if (pub / "decision.json").is_file() else {}
    if dec.get("D") is not None or dec.get("M") is not None:
        st = sorted(set(st) | {"dev", "confirm"}, key=STAGE_ORDER.index)
    return sorted(set(st) | {"dev"}, key=STAGE_ORDER.index)


def check_synth_tables(syn, errs, expect, stages):
    rd = cb.read
    ro = rd(syn / "roster.csv")
    ro_stages = set(ro["stage"])
    need(ro_stages == set(stages), f"synth roster stages {sorted(ro_stages)} != required {stages}", errs)
    need(set(stages) <= set(expect), f"no expected counts for stages {sorted(set(stages) - set(expect))}", errs)
    # roster: explicit D counts, disjoint stages, split column, module
    need(not ro.duplicated(["stage", "key"]).any(), "roster: duplicate (stage, key)", errs)
    need(not ro["key"].duplicated().any(), "roster: a key appears twice (duplicate row or in two stages)", errs)
    need((ro["split"] == ro["stage"]).all(), "roster: split column differs from stage", errs)
    need(set(ro["module"]) <= {"D", "1"}, "roster: non-D module rows", errs)
    if ro["key"].str.match(r"^[DM]-(dev|confirm)-").all():
        need((ro["key"].str.split("-").str[1] == ro["stage"]).all(), "roster: key name stage != stage column", errs)
    for s in stages:
        n = int((ro["stage"] == s).sum())
        need(n == expect.get(s, {}).get("D"), f"roster: D keys in {s} {n} != expected {expect.get(s, {}).get('D')}", errs)
    D = {s: set(ro.loc[ro["stage"] == s, "key"]) for s in stages}
    # manifest: D keys joined per split, explicit M counts
    man = rd(syn / "manifest.csv")
    need("split" in man, "manifest: no split column", errs)
    need(not man["key"].duplicated().any(), "manifest: duplicate key", errs)
    need(set(man["split"]) == set(stages), f"manifest splits {sorted(set(man['split']))} != {stages}", errs)
    Mk = {}
    for s in stages:
        dk = set(man.loc[(man["split"] == s) & man["module"].isin(["D", "1"]), "key"])
        need(dk == D[s], f"manifest D keys of {s} differ from roster: {diff_msg(dk, D[s])}", errs)
        Mk[s] = set(man.loc[(man["split"] == s) & man["module"].isin(["M", "0"]), "key"])
        need(len(Mk[s]) == expect.get(s, {}).get("M"), f"manifest: M keys in {s} {len(Mk[s])} != expected "
             f"{expect.get(s, {}).get('M')}", errs)
    roster_pairs = {(s, k) for s in stages for k in D[s]}
    m_pairs = {(s, k) for s in stages for k in Mk[s]}
    # one row family per D key
    for name, (ids, per) in PER_KEY.items():
        t = rd(syn / name)
        need(not t.duplicated(["stage"] + ids).any(), f"{name}: duplicate rows on stage + {ids}", errs)
        got = pairs_of(t)
        need(got == roster_pairs, f"{name}: (stage, key) differ from roster: {diff_msg(got, roster_pairs)}", errs)
        cnt = t.groupby(["stage", "key"]).size()
        need((cnt == per).all(), f"{name}: rows per (stage, key) {sorted(set(cnt))} != {per}", errs)
        for s in stages:
            k = int((t["stage"] == s).sum())
            need(k == expect[s]["D"] * per, f"{name}: rows in {s} {k} != {expect[s]['D']} x {per}", errs)
    # M pairs: every M key, 4 queries x 7 method/layer rows
    pr = rd(syn / "pairs.csv")
    need(not pr.duplicated(["stage", "mkey", "query_idx", "method", "layer"]).any(), "pairs.csv: duplicate rows", errs)
    got = pairs_of(pr, "stage", "mkey")
    need(got == m_pairs, f"pairs.csv: (stage, mkey) differ from manifest M: {diff_msg(got, m_pairs)}", errs)
    cnt = pr.groupby(["stage", "mkey"]).size()
    need((cnt == QUERIES * PAIR_ROWS).all(), f"pairs.csv: rows per mkey {sorted(set(cnt))} != {QUERIES * PAIR_ROWS}", errs)
    for s in stages:
        k = int((pr["stage"] == s).sum())
        need(k == expect[s]["M"] * QUERIES * PAIR_ROWS, f"pairs.csv: rows in {s} {k} != {expect[s]['M']} x "
             f"{QUERIES * PAIR_ROWS}", errs)
    # events: subset of roster, unique, and joined to the file risk rows (count, covered, exact)
    ev = rd(syn / "events.csv.gz")
    ide = ["stage", "key", "event_id", "method", "direction", "alpha"]
    need(not ev.duplicated(ide).any(), "events: duplicate rows", errs)
    got = pairs_of(ev)
    need(got <= roster_pairs, f"events: (stage, key) outside roster ({len(got - roster_pairs)}, e.g. "
         f"{sorted(got - roster_pairs)[:3]})", errs)
    rk = rd(syn / "risk.csv")
    f = rk[rk["level"] == "file"]
    if not f.duplicated(["stage", "key", "method", "direction", "alpha"]).any():
        e = ev.assign(c=pd.to_numeric(ev["covered"]), x=pd.to_numeric(ev["exact"])).groupby(
            ["stage", "key", "method", "direction", "alpha"]).agg(n=("c", "size"), c=("c", "sum"), x=("x", "sum"))
        j = f.set_index(["stage", "key", "method", "direction", "alpha"])[["events", "covered", "exact"]].apply(
            pd.to_numeric).join(e, how="outer").fillna(0)
        need(len(j) == len(f), f"events: {len(j) - len(f)} event groups without a file risk row", errs)
        need((j["n"] == j["events"]).all() and (j["c"] == j["covered"]).all() and (j["x"] == j["exact"]).all(),
             "events: per (stage, key, method, direction, alpha) count/covered/exact != risk file row", errs)
    # risk ALL rows = sum of the stage's file rows
    a = rk[rk["level"] == "ALL"]
    need(not a.duplicated(["stage", "method", "direction", "alpha"]).any(), "risk: duplicate ALL rows", errs)
    need(set(a["stage"]) == set(stages) and len(a) == len(stages) * RISK_ROWS, "risk: ALL rows per stage", errs)
    sm = f.groupby(["stage", "method", "direction", "alpha"])[RISK_SUM].agg(lambda x: pd.to_numeric(x).sum())
    aa = a.set_index(["stage", "method", "direction", "alpha"])[RISK_SUM].apply(pd.to_numeric)
    if not aa.index.duplicated().any():
        aa, sm = aa.align(sm, join="outer")
        need(bool((aa == sm).all().all()), "risk: ALL row != sum of file rows within stage", errs)
    # neighbours and stage diagnostics: subsets of the stage's keys
    nb = rd(syn / "neighbors.csv.gz")
    dn, mn = nb[nb["module"] == "D"], nb[nb["module"] == "M"]
    need(pairs_of(dn) <= roster_pairs, f"neighbors: D rows outside roster ({len(pairs_of(dn) - roster_pairs)})", errs)
    need(pairs_of(mn, "stage", "mkey") <= m_pairs, f"neighbors: M rows outside manifest M "
         f"({len(pairs_of(mn, 'stage', 'mkey') - m_pairs)})", errs)
    need(set(nb["stage"]) == set(stages), "neighbors: stages", errs)
    sg = rd(syn / "stages.csv.gz")
    need(pairs_of(sg) <= roster_pairs and set(sg["stage"]) == set(stages), "stages.csv.gz: (stage, key) outside roster "
         f"or stage missing ({len(pairs_of(sg) - roster_pairs)})", errs)
    # stage-level tables: stage set, uniqueness, equal shape per stage, explicit denominators
    for name, ids in UNIQUE.items():
        t = rd(syn / name)
        need(set(t["stage"]) == set(stages), f"{name}: stages {sorted(set(t['stage']))} != {stages}", errs)
        need(not t.duplicated(["stage"] + ids).any(), f"{name}: duplicate rows on stage + {ids}", errs)
        rows = t.groupby("stage").size()
        need(rows.nunique() == 1, f"{name}: rows per stage differ {rows.to_dict()}", errs)
        if name == "metrics.csv":
            al = t[t["group"] == "ALL"]
            for s in stages:
                v = {int(float(x)) for x in al.loc[al["stage"] == s, "n_total"] if str(x) != ""}
                need(v == {expect[s]["D"]}, f"metrics.csv: ALL n_total in {s} {sorted(v)} != {expect[s]['D']}", errs)
        if name == "paired.csv":
            for s in stages:
                v = {int(float(x)) for x in t.loc[t["stage"] == s, "n_total"] if str(x) != ""}
                need(v == {expect[s]["D"]}, f"paired.csv: n_total in {s} {sorted(v)} != {expect[s]['D']}", errs)
        if name == "mechanism.csv":
            sc = t[t["scope"] == "scale"]
            for s in stages:
                v = {int(float(x)) for x in sc.loc[sc["stage"] == s, "n_queries"] if str(x) != ""}
                need(v == {expect[s]["M"] * QUERIES}, f"mechanism.csv: scale n_queries in {s} {sorted(v)} != "
                     f"{expect[s]['M']} x {QUERIES}", errs)


# ----------------------------------------------------------------------------- main
def parse_expect(text):
    out = {k: dict(v) for k, v in EXPECT.items()}
    for part in filter(None, (text or "").split(",")):
        s, v = part.split("=")
        d, m = v.split(":")
        out[s] = {"D": int(d), "M": int(m)}
    return out


def main(argv=None):
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("public")
    ap.add_argument("--seal", nargs="*", default=[])
    ap.add_argument("--expect", default="", help="override D:M key counts, e.g. dev=288:64,confirm=1152:256")
    ap.add_argument("--stages", default="", help="exact stage set, e.g. dev,confirm (default: see module doc)")
    a = ap.parse_args(argv)
    pub = Path(a.public)
    syn = pub / "synth"
    errs = []
    CTX.clear()
    if (syn / "roster.csv").is_file():
        CTX["roster"] = cb.read(syn / "roster.csv")
    buf = io.StringIO()
    cb.check_series, cb.check_risk = patched_series, patched_risk
    try:
        with contextlib.redirect_stdout(buf):
            rc = cb.main([str(pub)] + (["--seal"] + a.seal if a.seal else []))
    except Exception as e:                              # noqa: BLE001
        rc = 1
        errs.append(f"check_bundle (frozen, strict stage-key replacements) raised {type(e).__name__}: {str(e)[:200]}")
    finally:
        cb.check_series, cb.check_risk = FROZEN_SERIES, FROZEN_RISK
    lines = buf.getvalue().splitlines()
    errs += [l[5:] for l in lines if l.startswith("FAIL ")]
    if rc != 0 and not errs:
        errs.append("check_bundle returned non-zero without FAIL lines")
    if "roster" in CTX:
        stages = required_stages(pub, CTX["roster"], [s for s in a.stages.split(",") if s])
        expect = parse_expect(a.expect)
        _guard(check_synth_tables, "synth tables", errs, syn, errs, expect, stages)
        print("SYNTH_STAGES", {s: dict(D=int((CTX["roster"]["stage"] == s).sum()), expected=expect.get(s))
                               for s in stages})
    elif syn.exists():
        errs.append("synth/ without roster.csv")
    for e in errs:
        print("FAIL", e)
    print("CHECK_RELEASE", "OK" if not errs else f"FAILED {len(errs)}")
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
