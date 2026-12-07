"""E21-A1 matched toy mechanism replication plus frozen S4_TRANS transition scores."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import lab
from s4_trans_run import _atomic_npz, _atomic_text, _cache_path, _load_cached_tokens, score_tokens

OUT = Path(os.environ.get("S4TRANS_OUT", Path(__file__).resolve().parent / "out"))
SRC = [
    ("253_SVDB_id_17_Medical_tr_17803_1st_17903", 17803, 202712070201),
    ("237_SVDB_id_1_Medical_tr_11587_1st_11687", 11587, 202712070202),
    ("172_MITDB_id_3_Medical_tr_27274_1st_27374", 27274, 202712070203),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    torch.set_num_threads(min(4, max(1, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    rows = []
    toy_dir = OUT / "toy_windows"
    toy_dir.mkdir(parents=True, exist_ok=True)
    for name, cut, seed in SRC:
        x, y, _ = lab.load_tsbad(name)
        x, y = x[:cut], y[:cut]
        assert len(x) >= 10000 and not y.any(), name
        base = x[:10000].astype(float).copy()
        scale = float(np.std(base))
        rng = np.random.default_rng(seed)
        pat = np.convolve(rng.normal(size=60), np.ones(7) / 7, mode="same")
        pat -= pat.mean()
        pat *= (3.0 * scale) / (np.std(pat) + 1e-12)
        for variant, starts_inject in (
            ("none", ()), ("single", (5700,)),
            ("repeat5", (3300, 4500, 5700, 6900, 8100)),
        ):
            xx, yy = base.copy(), np.zeros(10000, dtype=np.int64)
            for s in starts_inject:
                xx[s:s + 60] += pat
                yy[s:s + 60] = 1
            T = len(xx)
            starts = lab.starts_of(T, 240, 60)
            z = lab.own(xx)
            imgs = np.stack([lab.draw(z[a:a + 240]) for a in starts]).astype(np.uint8)
            cache = _cache_path(imgs)
            if not cache.is_file():
                raise RuntimeError(f"toy cache miss (0-encode rule): {name}/{variant}: {cache}")
            tok = _load_cached_tokens(cache, len(starts))
            seed_route = int(hashlib.sha256(f"E21A-toy|{name}|{variant}".encode()).hexdigest()[:8], 16)
            grids, diag = score_tokens(tok, starts, T, route_seed=seed_route)
            row = {"source": name, "variant": variant, "seed": seed,
                   "n_missing_context": diag["n_missing_context"],
                   "input_sha256": _sha256(lab.DATA / f"{name}.csv"),
                   "gpu_seconds": float(diag["gpu_seconds"]),
                   "RAW_RR": diag["routing_raw"]["RR"],
                   "PCW_RR": diag["routing_pcw"]["RR"]}
            points = {key: lab.readout(value, starts, T, 240) for key, value in grids.items()}
            for key, score in points.items():
                if yy.any():
                    m = lab.metrics(score, yy)
                    row[f"{key}|VUS_PR"] = float(m["VUS_PR"])
                    row[f"{key}|AUC_PR"] = float(m["AUC_PR"])
            row["fallback_RAW_K5"] = diag["fallback"]["TS_RAW_K5"]
            row["fallback_RAW_K20"] = diag["fallback"]["TS_RAW_K20"]
            short = hashlib.sha256(f"{name}|{variant}".encode()).hexdigest()[:16]
            _atomic_npz(
                toy_dir / f"{short}.npz", series=np.asarray(name), variant=np.asarray(variant),
                labels=yy, starts=starts, **{f"grid_{k}": v for k, v in grids.items()},
                **{f"point_{k}": v for k, v in points.items()},
            )
            rows.append(row)
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                              for k, v in row.items() if "VUS" in k or k in ("source", "variant")}),
                  flush=True)
    csv_tmp = OUT / f"toy.csv.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, OUT / "toy.csv")
    deps = [Path(__file__), Path(__file__).with_name("s4_trans_run.py"),
            Path(__file__).with_name("lab.py"), Path(__file__).with_name("e8_pw_design.py"),
            Path(__file__).with_name("e20_equal_count.py"),
            Path(__file__).with_name("e21a_router.py")]
    _atomic_text(OUT / "toy_summary.json", json.dumps({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": 3, "variants_per_source": ["none", "single", "repeat5"],
        "n_forward": 0, "gpu_seconds": float(sum(r["gpu_seconds"] for r in rows)),
        "code_sha256": {p.name: _sha256(p) for p in deps},
        "source_input_sha256": {name: _sha256(lab.DATA / f"{name}.csv") for name, _, _ in SRC},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
