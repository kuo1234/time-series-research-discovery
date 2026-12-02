#!/usr/bin/env python3
"""Audit cross-type token context deltas using existing P1/I1 caches only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
RUN = HOME / "i96_r1/p1/run"
META = HOME / "i96_r1/p1/scoring_final/meta"
I1 = HOME / "i102/out/i1"
TOKEN_DIR = RUN / "tokens"
I1_TOKEN_DIR = I1 / "tokens"
OUT = HOME / "core2612/H2_ctxmem/results"
BASES = [f"{g}_{s}" for g in ("AR2", "SEAS", "RWS") for s in (202612010001, 202612010002)]
POSITIONS = ("SAME", "NEAR", "FAR")
STARTS = np.arange(0, 1201, 60)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def expand(hit: np.ndarray, m: int) -> np.ndarray:
    out = hit.copy()
    for d in range(1, m + 1):
        out[d:] |= hit[:-d]
        out[:-d] |= hit[d:]
    return out


def event_columns(span: tuple[int, int], view: int, m: int = 1) -> np.ndarray:
    a, b = span
    lo = STARTS[view] + np.arange(15) * 16
    hi = lo + 16
    return expand((lo < b) & (hi > a), m)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    keep = den > 1e-10
    return np.sum(a[keep] * b[keep], axis=1) / den[keep]


def main() -> None:
    plan = json.loads((RUN / "plan.json").read_text())
    manifest = json.loads((RUN / "cache_manifest.json").read_text())
    entries = {(e["base"], e["cond"]): e for e in manifest["entries"]}
    ledger = {x["key"]: x for x in
              (json.loads(line) for line in (I1 / "ledger.jsonl").read_text().splitlines())}
    rows, inputs = [], []
    for b in BASES:
        md = json.loads((META / f"{b}.json").read_text())
        deltas = {}
        for pos in POSITIONS:
            current = []
            for spec in ("SPIKE4_a5", "SHIFT128_a3"):
                cond = f"S|{spec}|{pos}"
                entry = entries[(b, cond)]
                p_path = RUN / entry["cache_path"]
                assert sha_file(p_path) == entry["cache_sha256"]
                with np.load(p_path, allow_pickle=False) as z:
                    p = np.asarray(z["global"], dtype=np.float32)
                    assert sha_array(p) == entry["token_sha256"]["global"]
                i1_path = I1_TOKEN_DIR / f"{b}__{cond.replace('|', '~')}.npz"
                ledger_entry = ledger[f"{b}|{cond}"]
                assert sha_file(i1_path) == ledger_entry["file_sha256"]
                with np.load(i1_path, allow_pickle=False) as z:
                    pt = np.asarray(z["global_"], dtype=np.float32)
                    assert sha_array(pt) == ledger_entry["token_sha256"]
                inputs.extend([
                    dict(base=b, condition=cond, kind="P1_c", path=str(p_path), sha256=sha_file(p_path)),
                    dict(base=b, condition=cond, kind="I1_ctilde", path=str(i1_path), sha256=sha_file(i1_path)),
                ])
                current.append(p - pt)
            d_spike, d_shift = current
            la = next(e for e in md[f"S|SPIKE4_a5|{pos}"]["labels"]["events"] if e["cls"] == "strong")
            lb = next(e for e in md[f"S|SHIFT128_a3|{pos}"]["labels"]["events"] if e["cls"] == "strong")
            valid = np.ones((21, 15, 15), dtype=bool)
            for v in range(21):
                excl = event_columns((int(la["start"]), int(la["end"])), v, 1)
                excl |= event_columns((int(lb["start"]), int(lb["end"])), v, 1)
                valid[v] &= ~excl[None, :]
            a = d_spike.reshape(21, 15, 15, 896)[valid]
            z = d_shift.reshape(21, 15, 15, 896)[valid]
            matched = cosine_rows(a, z)
            rng = np.random.default_rng(202612021001 + int(hashlib.sha256(f"{b}|{pos}".encode()).hexdigest()[:8], 16))
            perm = rng.permutation(len(z))
            random = cosine_rows(a, z[perm])
            rows.append(dict(base=b, position=pos, pairing="matched_same_base_view_patch",
                             mean_cos=float(np.mean(matched)), median_cos=float(np.median(matched)),
                             n=int(len(matched))))
            rows.append(dict(base=b, position=pos, pairing="random_patch_pair",
                             mean_cos=float(np.mean(random)), median_cos=float(np.median(random)),
                             n=int(len(random))))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "context_delta_cosine.csv", index=False)
    base = df.groupby(["base", "pairing"], as_index=False).mean(numeric_only=True)
    base.to_csv(OUT / "context_delta_cosine_base.csv", index=False)
    wide = base.pivot(index="base", columns="pairing", values="mean_cos").reset_index()
    wide["matched_minus_random"] = (
        wide["matched_same_base_view_patch"] - wide["random_patch_pair"]
    )
    wide.to_csv(OUT / "context_delta_cosine_paired.csv", index=False)
    pd.DataFrame(inputs).drop_duplicates("path").to_csv(OUT / "context_delta_inputs.csv", index=False)
    print(json.dumps(dict(n_bases=len(BASES), n_rows=len(rows),
                         input_files=len(set(x["path"] for x in inputs))), indent=2))


if __name__ == "__main__":
    main()
