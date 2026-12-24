"""Validate the public tree before packing (RETURN.md §3). Exit 1 on any failure.

python check_bundle.py PUBLIC_DIR [--seal PRED_STAGE_DIR ...]
Checks: required members, roster and anonymous keys, method x direction x alpha keys, row counts, uniqueness,
event/risk denominators (exact <= covered <= N, FN = N - covered), U subsets by key (U279, U281), threshold
receipts (8,400 for U), decision consistency with the paired tables, and every digest that can be
recomputed: SHA256SUMS (if present) and receipts.csv against the sealed SEAL.json files (--seal).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

METHODS = ("N0", "ctx_center", "ctx_flank", "ctx_swap")
DIRS = ("F", "Bi")
ALPHAS = ("0.1", "0.01", "0.001")
BINS = ("one", "two60", "long", "short", "all")
UKEYS = [f"u{i:04d}" for i in range(1, 351)]
REQ_A = ["README.md", "protocol.json", "freeze.json", "environment.txt", "commands.txt", "checks.json", "tests.csv",
         "errors.csv", "receipts.csv", "time.csv", "decision.json"]
REQ_SYN = ["manifest.csv", "pairs.csv", "neighbors.csv.gz", "mechanism.csv", "stages.csv.gz", "roster.csv",
           "references.csv", "series.csv.gz", "metrics.csv", "risk.csv", "events.csv.gz", "matched_k.csv",
           "swap_peaks.csv", "paired.csv", "drop_one.csv"]
REQ_U = ["release_gate.json", "overlap.csv", "n0_replay.csv", "roster.csv", "references.csv", "series.csv.gz",
         "metrics.csv", "risk.csv", "events.csv.gz", "matched_k.csv", "swap_peaks.csv", "paired.csv", "drop_one.csv"]


class Fail(Exception):
    pass


def need(ok, msg, errs):
    if not ok:
        errs.append(msg)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return pd.read_csv(p, dtype={"key": str, "alpha": str, "file": str}, keep_default_na=False, low_memory=False)


def check_risk(risk, where, errs, keys, stage_col=None):
    f = risk[risk["level"] == "file"] if "level" in risk else risk
    ids = ["key", "method", "direction", "alpha"] + ([stage_col] if stage_col else [])
    need(not f.duplicated(ids).any(), f"{where}: duplicate file risk rows", errs)
    need(set(f["key"]) == set(keys), f"{where}: risk keys differ from roster", errs)
    need(len(f) == len(set(keys)) * len(METHODS) * len(DIRS) * len(ALPHAS) * (f[stage_col].nunique() if stage_col else 1),
         f"{where}: file risk row count {len(f)}", errs)
    need(set(f["alpha"]) == set(ALPHAS) and set(f["method"]) == set(METHODS) and set(f["direction"]) == set(DIRS),
         f"{where}: method/direction/alpha keys", errs)
    num = lambda c: pd.to_numeric(risk[c])
    for b in BINS:
        need(bool(((num(f"{b}_E") <= num(f"{b}_C")) & (num(f"{b}_C") <= num(f"{b}_N"))).all()),
             f"{where}: exact <= covered <= N ({b})", errs)
    need(bool((num("FN") == num("events") - num("covered")).all()), f"{where}: FN = N - covered", errs)
    need(bool((num("covered") == num("all_C")).all() and (num("events") == num("all_N")).all()), f"{where}: all-bin", errs)
    on = ["key", "direction", "alpha"] + ([stage_col] if stage_col else [])
    j = f.merge(f[f["method"] == "N0"], on=on, suffixes=("", "_ref"), how="left", validate="many_to_one")
    for b in BINS:
        for x, c in (("ex", "E"), ("cov", "C")):
            lhs = pd.to_numeric(j[f"{b}_{x}_new"]) - pd.to_numeric(j[f"{b}_{x}_lost"])
            rhs = pd.to_numeric(j[f"{b}_{c}"]) - pd.to_numeric(j[f"{b}_{c}_ref"])
            need(bool((lhs == rhs).all()), f"{where}: gained - lost = method hits - N0 hits ({b} {x})", errs)


def check_series(s, keys, where, errs, stage_col=None):
    ids = ["key", "method", "direction", "mode", "alpha", "metric"] + ([stage_col] if stage_col else [])
    need(not s.duplicated(ids).any(), f"{where}: duplicate official rows", errs)
    per = s.groupby(["key", "method", "direction"] + ([stage_col] if stage_col else [])).size()
    need(bool((per == 33).all()), f"{where}: 33 official rows per key x method x direction", errs)
    need(set(s["key"]) == set(keys), f"{where}: series keys differ from roster", errs)
    need(len(per) == len(set(keys)) * 8 * (s[stage_col].nunique() if stage_col else 1), f"{where}: settings per key", errs)


def recompute_decision(pub, dec, errs):
    """Re-derive the final state from public tables only."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aggregate as ag
    m = dec.get("M") or {}
    d = dec.get("D") or {}
    m_pass = bool(m.get("passed"))
    d_status = d.get("status")
    u = dec.get("U")
    complete = d_status not in (None, "INCOMPLETE") and not dec.get("missing")
    insufficient = d_status == "INSUFFICIENT"
    if u:
        p = read(pub / "u" / "paired.csv")
        for s in ("U350", "U279"):
            for k, met in (("V", "VUS-PR"), ("F1", "author_F1max")):
                r = p[(p["scope"] == s) & (p["direction"] == "Bi") & (p["method"] == "ctx_flank") &
                      (p["ref_method"] == "N0") & (p["metric"] == met)]
                need(len(r) == 1, f"paired row {s} {met}", errs)
                if len(r) == 1:
                    pos = str(r.iloc[0]["positive"]) == "True"
                    need(pos == bool(u[s][k]["positive"]), f"decision {s} {k} positive differs from paired.csv", errs)
                    need(abs(float(r.iloc[0]["delta_pp"]) - float(u[s][k]["delta_pp"])) < 1e-9, f"{s} {k} delta", errs)
            if u[s]["L"]["zero_denominator"]:
                insufficient = True
    state = ag.final_state(complete, insufficient, m_pass, d_status == "PASS", u)
    need(state == dec.get("decision"), f"decision.json {dec.get('decision')} != recomputed {state}", errs)
    if d:
        need((d_status == "PASS") == all(v.get("ok") for v in d["conditions"].values())
             or d_status in ("INCOMPLETE", "INSUFFICIENT"), "D status vs conditions", errs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("public")
    ap.add_argument("--seal", nargs="*", default=[], help="private prediction stage dirs holding SEAL.json")
    a = ap.parse_args(argv)
    pub = Path(a.public)
    errs = []
    for f in REQ_A:
        need((pub / f).is_file(), f"missing {f}", errs)
    need((pub / "code").is_dir(), "missing code/", errs)
    need(not any(p.is_symlink() for p in pub.rglob("*")), "symlink in public tree", errs)
    raw = [p.relative_to(pub).as_posix() for p in pub.rglob("*") if p.suffix in (".npy", ".npz", ".pt", ".png")]
    need(not raw, f"raw waveforms/arrays/images must stay private ({len(raw)}, e.g. {raw[:2]})", errs)
    dec = json.loads((pub / "decision.json").read_text()) if (pub / "decision.json").is_file() else {}
    syn = pub / "synth"
    if syn.is_dir():
        for f in REQ_SYN:
            need((syn / f).is_file(), f"missing synth/{f}", errs)
        if (syn / "roster.csv").is_file():
            ro = read(syn / "roster.csv")
            need(not ro.duplicated(["stage", "key"]).any(), "synth roster duplicate", errs)
            man = read(syn / "manifest.csv") if (syn / "manifest.csv").is_file() else None
            if man is not None and "module" in man:
                dk = set(man.loc[man["module"].isin(["D", "1"]), "key"])
                need(set(ro["key"]) == dk, "synth roster vs manifest D keys", errs)
            if (syn / "series.csv.gz").is_file():
                check_series(read(syn / "series.csv.gz"), ro["key"], "synth", errs, "stage")
            if (syn / "risk.csv").is_file():
                check_risk(read(syn / "risk.csv"), "synth", errs, ro["key"], "stage")
    u = pub / "u"
    if dec.get("U"):
        for f in REQ_U:
            need((u / f).is_file(), f"missing u/{f}", errs)
        ro = read(u / "roster.csv")
        need(list(ro["key"]) == UKEYS, "U roster keys/order", errs)
        need(int(ro["U350"].astype(int).sum()) == 350 and int(ro["U279"].astype(int).sum()) == 279
             and int(ro["U281"].astype(int).sum()) == 281, "U subset sizes", errs)
        fro = ro[ro["frozen71"].astype(int) == 1]
        need(len(fro) == 71 and set(ro.loc[ro["U279"].astype(int) == 1, "key"]) == set(UKEYS) - set(fro["key"]),
             "U279 = U350 minus frozen keys", errs)
        need(set(ro.loc[ro["U281"].astype(int) == 1, "key"]) - set(ro.loc[ro["U279"].astype(int) == 1, "key"])
             == {"u0044", "u0047"}, "U281 adds u0044, u0047", errs)
        if (u / "overlap.csv").is_file():
            need(set(read(u / "overlap.csv")["key"]) == set(fro["key"]), "overlap.csv vs frozen keys", errs)
        check_series(read(u / "series.csv.gz"), UKEYS, "U", errs)
        check_risk(read(u / "risk.csv"), "U", errs, UKEYS)
        names = {f"Uni_{m}_{d}.csv" for m in METHODS for d in DIRS}
        need({p.name for p in (u / "official").iterdir()} == names if (u / "official").is_dir() else False,
             "u/official must hold exactly 8 tables", errs)
        for n in names:
            if (u / "official" / n).is_file():
                t = read(u / "official" / n)
                need(list(t["file"]) == UKEYS and t.shape[1] == 11, f"official {n} rows/columns", errs)
        rc = read(pub / "receipts.csv") if (pub / "receipts.csv").is_file() else None
        if rc is not None and "stage" in rc and "alpha" in rc:
            thr = rc[(rc["stage"] == "U") & (rc["alpha"].isin(ALPHAS))]
            need(len(thr.drop_duplicates(["key", "method", "direction", "alpha"])) == 8400, "U threshold receipts 8,400", errs)
    if dec:
        recompute_decision(pub, dec, errs)
    if (pub / "SHA256SUMS").is_file():
        for line in (pub / "SHA256SUMS").read_text().splitlines():
            h, rel = line.split("  ", 1)
            need((pub / rel).is_file() and sha(pub / rel) == h, f"SHA256SUMS mismatch {rel}", errs)
    rc = read(pub / "receipts.csv") if (pub / "receipts.csv").is_file() else None
    for sd in a.seal:
        sd = Path(sd)
        seal = json.loads((sd / "SEAL.json").read_text())
        files = next(v for k, v in seal.items() if k in ("files", "sha256", "file_sha256", "digests"))
        if isinstance(files, list):
            files = {r.get("path") or r.get("file") or r.get("name"): r["sha256"] for r in files}
        sealed = set(files.values())
        # FORMATS.md: paths relative to $WORK/private ("pred/<stage>/...", "diag/<stage>/..."); bare names = stage dir
        loc = {rel: (sd.parent.parent / rel if Path(rel).parts[0] in ("pred", "diag") else sd / rel) for rel in files}
        preds = [rel for rel, p in loc.items() if p.parent == sd and p.suffix == ".npz"]
        if rc is not None and "pred_npz_sha256" in rc:
            st = rc[rc["stage"] == sd.name] if "stage" in rc else rc
            got = set(st["pred_npz_sha256"]) - {""}
            need(got <= sealed, f"receipts digests not in {sd.name} seal ({len(got - sealed)})", errs)
            need(got == {files[r] for r in preds}, f"receipts cover every sealed {sd.name} prediction", errs)
        for rel, h in files.items():
            p = loc[rel]
            need(p.is_file() and sha(p) == h, f"sealed file changed or missing: {sd.name}/{rel}", errs)
    for e in errs:
        print("FAIL", e)
    print("CHECK_BUNDLE", "OK" if not errs else f"FAILED {len(errs)}")
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
