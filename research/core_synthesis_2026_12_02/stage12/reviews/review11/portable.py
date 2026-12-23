"""Replay the published PERIOD11 release with separate multiply/add rounding."""

import argparse
import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "period11"))
import design11 as design
import summary11
from gpu11 import ROSTER
from reader11 import check

PIN = "0e1d2a9e2031dad58e39e4129fbff3d6ef012b19"
SHA = "e6829a7d7ff84689e96190451b0c8587071b5d4883fa641f7e26a2d1576e5889"
FUSED = "a9e7646721fe82e7974b1640bf073529047f059907796c945d61486ab543d971"


def corrected(rows):
    """Accept only two known rosters. Always recheck the exact original hash."""
    rows = [r.copy() for r in rows]
    actual = design.digest(design.dump(rows))
    check(actual in (ROSTER, FUSED), "unrecognized input roster")
    for i, j, v in uniforms():
        for k in range(i, j):
            rows[k]["p"] = v
    check(design.digest(design.dump(rows)) == ROSTER, "canonical roster")
    return rows


def uniforms(fused=False):
    """Reproduce only D and ambiguous period draws, preserving the RNG schedule."""
    for b in range(32):
        rng = np.random.default_rng(design.SEED + 300 + b)
        ix = 704 + 44 * b
        bands = [(32, 40), (40, 48), (49, 120), (120, 300), (300, 600)]
        for j, (lo, hi) in enumerate(bands + [(55, 400)] * 3):
            if j >= 5:
                rng.random()  # ambiguous phase
            u = float(rng.random())
            scaled = u * (hi - lo)
            v = scaled + lo
            if fused:
                with localcontext() as context:
                    context.prec = 100
                    v = float(Decimal.from_float(u) * (hi - lo) + lo)
            end = ix + (5 if j < 5 else 1)
            yield ix, end, v
            if j < 5:
                rng.random()  # phase
                rng.choice([0.06, 0.24])
                ix = end if j < 4 else end + 16  # skip negatives
            else:
                ix = end


def test_rounding():
    rows = corrected(design.roster())
    counts = {}
    for i, j, v in uniforms(fused=True):
        for row in rows[i:j]:
            if v != row["p"]:
                key = row["task"]
                counts[key] = counts.get(key, 0) + 1
                check(abs(v - row["p"]) == np.spacing(v), "ULP")
                row["p"] = v
    check(counts == {"D": 80, "ambiguous": 11}, "affected rows")
    check(design.digest(design.dump(rows)) == FUSED, "fused roster")
    rows = corrected(rows)
    rows[0]["p"] += 1
    try:
        corrected(rows)
    except ValueError:
        return
    raise ValueError("accepted modified roster")


def verify(pack, strict=False):
    test_rounding()
    rows = corrected(design.roster())
    with patch.object(summary11, "roster", return_value=rows):
        return summary11.verify(pack, SHA, PIN, strict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args()
    result = summary11.summarize(*verify(args.pack, args.verify_inputs))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
