"""Synthetic regression tests for e21a2_analyze.py (S4_REVIEW R4 counterexamples).  Uses fabricated rows only (no E21
result).  Run: python test_e21a2_analyze.py  -> prints PASS/FAIL per case, exit 1 on any failure."""
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AN = HERE / "e21a2_analyze.py"
LIST = HERE / "e21_list.csv"
MAN = HERE.parents[1] / "data_manifests/dev_series_v1.csv"
SPLIT = HERE.parent / "S4_DATA/dev_split_v1.csv"
SHA = "e3b4c158dd2ef6d5"


def starts_count(T):
    st = list(range(0, max(T - 240, 0) + 1, 60))
    if st[-1] + 240 < T:
        st.append(T - 240)
    return len(st)


def nref(n):
    return n if n <= 400 else len(np.unique(np.linspace(0, n - 1, 400).round().astype(int)))


def make_rows(d, seed=0, rr_mode="normal"):
    rng = np.random.default_rng(seed)
    lst = pd.read_csv(LIST)
    man = pd.read_csv(MAN)
    man = man[man.id.str.startswith("TSBADU::")]
    T0 = dict(zip(man.id.str[8:], man["T"]))
    rows = {}
    for _, r in lst.iterrows():
        T = min(int(T0[r["name"]]), 40000) if bool(r["crop"]) else int(T0[r["name"]])
        n = starts_count(T)
        row = dict(series=r["name"], group=r["group"], stratum=r["stratum"], split=r["split"], crop=bool(r["crop"]),
                   T=T, n=n, n_ref=nref(n), code_sha=SHA, device="cuda", status="ok")
        for sp in ("RAW", "PCW"):
            rr = float(rng.lognormal(0, .2))
            if rr_mode == "all_invalid":
                row.update({f"{sp}_RR": None, f"{sp}_RR_reason": "too_few_ok_windows", f"{sp}_n_ok": 5})
            else:
                row.update({f"{sp}_RR": rr, f"{sp}_RR_reason": "ok", f"{sp}_structural": False, f"{sp}_n_ok": 50,
                            f"{sp}_ntop": 3, f"{sp}_c_med": 100.0, f"{sp}_top_frac": .05, f"{sp}_RRk": rr * .9,
                            f"{sp}_RRsym": rr * .95, f"{sp}_RR_pct": float(rng.random())})
            base = float(rng.random())
            for k in ("k3", "x30"):
                v = float(np.clip(base + (0.1 * (rr - 1) if k == "x30" else 0) + rng.normal(0, .05), 0, 1))
                row[f"{sp}_{k}|VUS_PR"], row[f"{sp}_{k}|AUC_PR"] = v, v * .8
        rows[r["name"]] = row
    return rows


def write(d, rows):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for nm, row in rows.items():
        (d / f"{nm}.json").write_text(json.dumps(row))


def run(rows_dir, out_dir, extra=()):
    p = subprocess.run([sys.executable, str(AN), "--rows", str(rows_dir), "--out", str(out_dir), *extra],
                       capture_output=True, text=True)
    runs = sorted(Path(out_dir).glob("run_*/decision.json"), key=lambda f: f.stat().st_mtime)
    dec = json.loads(runs[-1].read_text()) if runs else None
    return p.returncode, dec, p.stdout + p.stderr


def main():
    tmp = Path(tempfile.mkdtemp(prefix="e21a2_test_"))
    names = pd.read_csv(LIST).name.tolist()
    cases, fails = [], 0

    def case(label, mutate, expect_status, expect_level_a=None, rr_mode="normal", problem_prefix=None):
        nonlocal fails
        rows = make_rows(tmp, rr_mode=rr_mode)
        mutate(rows)
        rd, od = tmp / f"rows_{len(cases)}", tmp / f"out_{len(cases)}"
        write(rd, rows)
        code, dec, log = run(rd, od)
        ok = dec is not None and dec.get("status") == expect_status
        if ok and expect_level_a:
            ok = dec.get("level_A_router_hypothesis") == expect_level_a
        if ok and problem_prefix:
            ok = any(p.startswith(problem_prefix) for p in dec.get("problems", []))
        if ok and dec.get("status") == "OK":
            ok = math.isfinite(dec["primary"]["diff"]) and (od.glob("run_*/secondary.json") is not None)
        fails += (not ok)
        cases.append(label)
        print(("PASS" if ok else "FAIL"), label, "|", dec.get("status") if dec else None,
              dec.get("level_A_router_hypothesis") if dec else None, "" if ok else log[-600:])

    def swap(rows):
        a, b = names[0], names[1]
        rows[a]["series"], rows[b]["series"] = rows[b]["series"], rows[a]["series"]

    def drop_crop(rows):
        rows[names[0]].pop("crop")

    def str_crop(rows):
        rows[names[0]]["crop"] = "False"

    def inf_rr(rows):
        rows[names[0]]["PCW_RR"] = float("inf")

    def t_mismatch(rows):
        rows[names[0]]["T"] = 1000
        rows[names[0]]["n"] = starts_count(1000)

    def scoring_invalid(rows):
        r = rows[names[0]]
        r["PCW_RR"], r["PCW_RR_reason"] = None, "nonfinite_tokens"
        for k in ("PCW_k3|VUS_PR", "PCW_k3|AUC_PR", "PCW_x30|VUS_PR", "PCW_x30|AUC_PR"):
            r.pop(k)

    def wrong_sha(rows):
        rows[names[0]]["code_sha"] = "deadbeef"

    def missing_structural(rows):
        rows[names[0]].pop("PCW_structural")

    def unverified_no_positive(rows):
        rows[names[-1]]["status"] = "no_positive"

    def remove_one(rows):
        rows.pop(names[5])

    def drop_stratum(rows):
        lst = pd.read_csv(LIST)
        for nm in lst[(lst.split == "DEV-B") & (lst.stratum == "NONUCR")].name:
            rows.pop(nm)

    def flat(rows):
        for r in rows.values():
            for sp in ("RAW", "PCW"):
                for m in ("VUS_PR", "AUC_PR"):
                    r[f"{sp}_k3|{m}"] = r[f"{sp}_x30|{m}"] = 0.5

    def rr_invalid_but_value(rows):
        r = rows[names[0]]
        r["PCW_RR_reason"] = "too_few_ok_windows"

    case("complete synthetic rows -> OK", lambda r: None, "OK")
    case("identity swap A1<->A2 -> INVALID", swap, "INVALID_INCOMPLETE", problem_prefix="identity")
    case("missing crop field -> INVALID", drop_crop, "INVALID_INCOMPLETE", problem_prefix="crop")
    case("crop as string 'False' -> INVALID", str_crop, "INVALID_INCOMPLETE", problem_prefix="crop")
    case("RR = +inf with reason ok -> INVALID", inf_rr, "INVALID_INCOMPLETE", problem_prefix="rr_ok_not_finite")
    case("T inconsistent with manifest -> INVALID", t_mismatch, "INVALID_INCOMPLETE", problem_prefix="T:")
    case("PCW scoring invalid (nonfinite tokens) -> INVALID", scoring_invalid, "INVALID_INCOMPLETE", problem_prefix="scoring_invalid")
    case("wrong router code_sha -> INVALID", wrong_sha, "INVALID_INCOMPLETE", problem_prefix="code_sha")
    case("missing structural field -> INVALID", missing_structural, "INVALID_INCOMPLETE", problem_prefix="structural_field")
    case("no_positive without label verification -> INVALID", unverified_no_positive, "INVALID_INCOMPLETE", problem_prefix="no_positive_unverified")
    case("missing one row -> INVALID", remove_one, "INVALID_INCOMPLETE", problem_prefix="missing")
    case("expected DEV-B stratum absent -> INVALID", drop_stratum, "INVALID_INCOMPLETE", problem_prefix="missing")
    case("RR invalid reason but value present -> INVALID", rr_invalid_but_value, "INVALID_INCOMPLETE", problem_prefix="rr_invalid_but_value")
    case("all RR invalid -> OK + NEGATIVE_DEGENERATE_TAU (no IndexError)", lambda r: None, "OK",
         expect_level_a="NEGATIVE_DEGENERATE_TAU", rr_mode="all_invalid")
    case("k3 == x30 everywhere -> fixed policy wins -> NEGATIVE_DEGENERATE_TAU", flat, "OK", expect_level_a="NEGATIVE_DEGENERATE_TAU")
    shutil.rmtree(tmp)
    print(f"\n{len(cases) - fails}/{len(cases)} PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
