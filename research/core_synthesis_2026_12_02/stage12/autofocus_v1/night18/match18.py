"""Supplementary synthetic accounting. No new predictions or threshold fitting."""
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_score18 import G, g, load, np


def match(audit):
    receipt = load("gpu_receipt", audit)
    design = load("design", receipt["freeze"])["manifest"]
    lock = load("lock", receipt["lock"])
    reference = "L4_original/ink"
    rows = []
    for panel in ("dev", "holdout"):
        pred = load(panel, receipt[panel])["outputs"]
        assert len(pred) == 480
        normal = [j for j in pred if design[int(j)][2] in ("clean", "repeat")]
        assert len(normal) == 96
        for a, threshold in lock["thresholds"].items():
            if panel == "dev":
                assert threshold == np.quantile([pred[j][a]["score"] for j in normal], .95, method="higher")
            for b in (reference, "ink/ink"):
                if a == b:
                    continue
                # Match by number of accepted cases, retaining the most confident
                # original acceptances on each side. The common cases are separate.
                def accepted(arm):
                    return sorted((j for j in pred if pred[j][arm]["score"] > lock["thresholds"][arm]),
                                  key=lambda j: (-pred[j][arm]["score"], int(j)))
                left, right = accepted(a), accepted(b)
                count = min(len(left), len(right))
                common = sorted(set(left) & set(right), key=int)
                for policy, x, y in (("matched", left[:count], right[:count]), ("common", common, common)):
                    row = dict(panel=panel, arm=a, reference=b, policy=policy, n=len(pred), missing=0,
                               status="OK" if x else "NA", sent=len(left), ref_sent=len(right),
                               retained=len(x), paid=2*len(x))
                    assert len(x) == len(y)
                    for arm, ids, prefix in ((a, x, ""), (b, y, "ref_")):
                        c = Counter(normal_cases=0, normal_marks=0, single=0, pair_any=0, pair_both=0, long=0)
                        for j in ids:
                            _, _, kind, _, _, singles, long = design[int(j)]
                            points = set(pred[j][arm]["marks"])
                            hit = points.intersection(singles)
                            assert len(points) == 2
                            c.update(normal_cases=int(j in normal), normal_marks=len(points-set(singles)-set(long)),
                                     single=int(kind == "single" and bool(hit)),
                                     pair_any=int(kind.startswith("pair") and bool(hit)),
                                     pair_both=int(len(hit) == 2), long=int(bool(points.intersection(long))))
                        row.update({prefix+k: v for k, v in c.items()})
                    rows.append(row)
    path = G/"matched.csv"
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("MATCH", len(rows), g.digest(path))


if __name__ == "__main__":
    assert __debug__
    match(sys.argv[1])
