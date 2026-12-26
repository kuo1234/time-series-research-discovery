"""Check the public margins of the three lab-reported U279 overlap rows."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E6F_SHA = "17bde01562857922cfcf7ca7e645e2c0c3955277b38110e5700447b417ff4030"
CASES = {
    "U279 單點": ("loc_one", "full", ""),
    "U279 密集雙中": ("loc_pair", "full", ""),
    "U279 排除 IOPS，密集雙中": ("loc_pair", "omit", "IOPS"),
}


def check():
    raw = (ROOT / "evidence/ink01/aggregate.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != E6F_SHA:
        raise ValueError("Expected E6f aggregate.json from c06b28c7")
    single = json.loads(raw)["results"]["U279_DONLY"]
    with (ROOT / "tables/u279_leave_one_source_out.csv").open(encoding="utf-8", newline="") as f:
        margins = [row for row in csv.DictReader(f) if row["panel"] == "U279"]

    text = (ROOT / "SOURCE_SENSITIVITY.md").read_text(encoding="utf-8")
    header = "|面板／終點|僅 A（失去）|"
    if text.count(header) != 1:
        raise ValueError("Expected one lab supplement table")
    table = text.split(header)[1].split("\n\n", 1)[0].splitlines()
    rows = [line.strip("|").split("|") for line in table[2:]]
    if [row[0] for row in rows] != list(CASES):
        raise ValueError("Expected exactly the three U279 rows in the supplement")
    for label, *values in rows:
        lost, gain, both, neither, a, c, n, net = (int(v.replace(",", "")) for v in values)
        matches = [r for r in margins if (r["endpoint"], r["scope"], r["removed_source"]) == CASES[label]]
        if len(matches) != 1:
            raise ValueError(f"Missing or duplicate CSV row for {label}")
        row = matches[0]
        expected = tuple(int(row[k]) for k in ("A_hits", "C_hits", "denominator", "net_C_minus_A"))
        derived = lost + both, gain + both, lost + gain + both + neither, gain - lost
        if min(lost, gain, both, neither) < 0 or not (derived == (a, c, n, net) == expected):
            raise ValueError(f"Inconsistent margins for {label}")
        if row["endpoint"] == "loc_one":
            fields = ("DUAL_lost_single", "DUAL_gain_single", "RAW_single", "DUAL_single")
            if (lost, gain, a, c) != tuple(single[k] for k in fields):
                raise ValueError("Single-event counts disagree with E6f")
            print(f"E6f single: gained {gain}, lost {lost}")
        print(f"{label}: A={a}, C={c}, n={n}, net={net:+d}")
    print("Dense pairs: margins only. The intersection is lab-reported.")


if __name__ == "__main__":
    check()
