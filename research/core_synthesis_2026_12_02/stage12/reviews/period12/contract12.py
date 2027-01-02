"""Manifest and shared checks for the staged PERIOD12 CPU and GPU clients."""

import json
import re
from pathlib import Path

import frozen10
from design11 import digest, dump, starts
from reader11 import check

import design12

ROOT = Path(__file__).resolve().parent
FILES = (
    "PLAN.md",
    "job12.sh",
    "design12.py",
    "reader12.py",
    "contract12.py",
    "summary12.py",
    "lab12.py",
    "test12.py",
)
PRIOR = {
    "design11.py": "5657ad6efa6308ddff5fd91c2d82e93f1ba775c6c87508dbc99b5e55adbfeb14",
    "reader11.py": "7add78c2ba7813e592071e5c748b1ce1764c0c92b263b64bb88e08e6135eb4ed",
    "gpu11.py": "101005ca0efafdecd4fb4231bfe83e53b28d91b551f6e21bef0db199f107b8c4",
    "alternatives.py": "94ece0253613f11313e054fc5b453fd6b23bef45f42fc6cfe076d1ffce24f704",
    "independent.py": "2e37e074b292b99fb75bcbd39506904b357dadbc9b0aa52ed68a6e0b442e5988",
    "frozen10.py": "40de00a671f095c3df099789f101442f44eab5667e1301555212f76232daeff3",
    "harmonic.py": "fc286e32ee60a7b81d5bf88f7ee8037e3a3fc6cf7215f7edda1e0feab414d178",
}


def fingerprint():
    result = {p: digest((ROOT / p).read_bytes()) for p in (*FILES, *PRIOR)}
    check(all(result[p] == v for p, v in PRIOR.items()), "frozen readers")
    for p, sha in frozen10.FROZEN.items():
        if p not in ("visual.py", "s4_vit4ts.py"):
            check(digest((ROOT / p).read_bytes()) == sha, "encoder files")
    return result


def manifest(pin, seed):
    check(
        re.fullmatch("[a-f0-9]{40}", pin) and pin == (ROOT / "PIN").read_text().strip(),
        "PIN",
    )
    rows = design12.roster(seed)
    grids = {str(g): starts(g).tolist() for g in {r["grid"] for r in rows}}
    return {
        "pin": pin,
        "code": fingerprint(),
        "seed": seed,
        "rows": rows,
        "grids": grids,
    }


def verify_draw(raw, pin, lock):
    check(digest(raw) == lock, "published lock")
    m = json.loads(raw)
    check(dump(manifest(pin, m["seed"])) == raw, "design, grids or files")
    return m


def lock_line(pin, sha):
    return f"PERIOD12 LOCK {pin} N {design12.N} SHA256 {sha}\n"
