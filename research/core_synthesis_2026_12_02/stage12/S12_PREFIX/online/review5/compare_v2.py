#!/usr/bin/env python3
"""Cell-by-cell comparison of the old v2 run with the Review 5 v3 run (stdlib).

Keys are (series id, arm) for the 20 F1 C×R×K arms that exist in both runs.
A cell is "unchanged" when status, prefix/test score SHA-256, and the legacy
any-overlap metrics agree. Usage: compare_v2.py [--check]
"""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIELDS = ("status", "prefix_score_sha256", "test_score_sha256", "p99_event_hits",
          "p99_alert_windows", "p99_normal_alert_windows", "top1_event_hits")


def read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key_v2(row):
    return row["id"], f"F1_C{row['C']}_R{row['R']}_K{row['requested_K']}"


def build():
    old = {key_v2(r): r for r in read(DATA / "v2_results.csv")}
    new = {(r["id"], r["arm"]): r for r in read(DATA / "results.csv") if (r["id"], r["arm"]) in old}
    missing = sorted(set(old) - set(new))
    changed = []
    for key in sorted(new):
        diff = [f for f in FIELDS if (old[key].get(f) or "") != (new[key].get(f) or "")]
        if diff:
            changed.append((key, diff))
    lines = ["# v2 → v3 cell comparison (rebuilt by compare_v2.py)", "",
             f"- v2 cells: {len(old)}; matched in v3: {len(new)}; missing in v3: {len(missing)}",
             f"- changed cells: {len(changed)}; unchanged: {len(new) - len(changed)}", ""]
    by_field = {}
    for _, diff in changed:
        for f in diff:
            by_field[f] = by_field.get(f, 0) + 1
    lines += ["field | changed cells", "---|---"]
    lines += [f"{f} | {by_field.get(f, 0)}" for f in FIELDS]
    lines += ["", "series | arm | changed fields | v2 status → v3 status | v2 → v3 p99 hits",
              "---|---|---|---|---"]
    for (sid, arm), diff in changed:
        o, n = old[(sid, arm)], new[(sid, arm)]
        lines.append(f"{sid} | {arm} | {','.join(diff)} | {o['status']} → {n['status']} | "
                     f"{o['p99_event_hits'] or '—'} → {n['p99_event_hits'] or '—'}")
    for sid, arm in missing:
        lines.append(f"{sid} | {arm} | MISSING_IN_V3 | {old[(sid, arm)]['status']} → — | —")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    text = build()
    if parser.parse_args().check:
        ok = text == (HERE / "v2_vs_v3.md").read_text()
        sys.stdout.write("COMPARE_MATCH\n" if ok else "COMPARE_DIFFER\n")
        raise SystemExit(0 if ok else 1)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
