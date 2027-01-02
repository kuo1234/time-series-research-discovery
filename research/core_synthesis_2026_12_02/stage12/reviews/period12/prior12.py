"""Optional local bridge on the exposed PERIOD11 package. Never used on lab."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "period11"), str(ROOT / "review11")]
import portable
from reader11 import check

import reader12


def bridge(pack):
    raw = pack.read_bytes()
    check(portable.design.digest(raw) == portable.SHA, "PERIOD11 release")
    rows = portable.corrected(portable.design.roster())
    with np.load(pack, allow_pickle=False) as f:
        names = json.loads(f["meta"].tobytes())["names"]
        published = dict(zip(names, f["pred"].T))
        outputs = reader12.predict(f["curves"])
    overlaps = outputs.keys() & published.keys()
    check(
        len(overlaps) == 19
        and all(np.array_equal(outputs[k], published[k]) for k in overlaps),
        "old outputs",
    )
    print("published columns matched", len(overlaps))
    t = np.array([r["p"] if r["task"] == "D" else np.nan for r in rows])
    blocks = np.array([r["block"] for r in rows])
    counts = {}
    for name, p in sorted(outputs.items()):
        good = 10 * np.abs(p - t) <= t
        counts[name] = np.bincount(blocks[good], minlength=32)
        print(name, int(good.sum()))
    for a, b in (("N6.new", "N12.new"), ("odd.N9", "N6.new")):
        diff = 4 * (counts[a] - counts[b])
        sd = diff.std(ddof=1)
        print(
            a,
            b,
            "mean pp",
            diff.mean(),
            "SD pp",
            round(sd, 4),
            "projected half-width pp",
            round(1.96 * sd / 8, 4),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period11", type=Path)
    bridge(parser.parse_args().period11)
