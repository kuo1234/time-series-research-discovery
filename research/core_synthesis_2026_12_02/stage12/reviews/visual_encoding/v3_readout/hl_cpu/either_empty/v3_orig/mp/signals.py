"""Fixed V3 scoring. Use only the value column until the evaluation step."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import multiscale as ms
import trial
from encode import cohort

PILOT = ("Occupancy", "Dodgers")
EXTRA = ("Genesis", "GECCO", "CreditCard", "SensorScope")
BITS = tuple("".join(bits) for bits in itertools.product("01", repeat=3))


def indices(bits):
    """Row-major addresses for the three overview rows. H, R, S in that order."""
    h, r, s = map(int, bits)
    idx = torch.arange(45).reshape(3, 15)
    idx[:, :-1] += h
    idx[:2, -1] += r
    idx[2, -1] += s
    return idx.flatten()


def shifted(g):
    # Slot 224 has no member in the author's idx+1 calculation.
    return torch.cat([g[:, 1:], torch.full_like(g[:, :1], float("nan"))], 1)


def fuse(large, medium, small):
    return torch.nan_to_num(
        (large + medium + small) / 3, nan=0.0, posinf=0.0, neginf=0.0
    )


def distances(raw, v3):
    p = ms.match(raw, ms.memory(raw))
    grids = {}
    for k in (3, 2):
        ids = ms.mask(k)
        t = ms.pool(raw, ids)
        mem = ms.memory(t)
        grids[k] = ms.harmonic(ms.match(t, mem), ids, 0)
        if v3 and k == 2:
            keep = ids[:, 0] // 45 == ids[:, -1] // 45
            assert int(keep.sum()) == 140
            # Subsetting positions commutes with the component-wise median.
            grids["within"] = ms.harmonic(ms.match(t[:, keep], mem[keep]), ids[keep], 0)
        del t
    return p, grids[2], grids[3], grids.get("within")


def overview(g, code):
    v = g[:, indices(code)].reshape(-1, 3, 15)
    return torch.cat([ms.columns(b) for b in v.split(128)]).numpy()


def vectors(p, m, lrg, within, n, eu):
    def stitch(w):
        return ms.stitch(w, n, eu)

    def native(g):
        return stitch(ms.project(g.view(-1, 15, 15)))

    base = fuse(lrg, m, p)
    original = fuse(shifted(lrg), shifted(m), p)
    if within is None:
        return {"A": native(original)}
    out = {"B": native(original)}
    # Bxy toggles the address of the first 224 cells, then last-cell blanking.
    for move, g in enumerate([base, original]):
        for blank in (0, 1):
            varied = g.clone()
            varied[:, -1] = 0.0 if blank else base[:, -1]
            out[f"B{move}{blank}"] = native(varied)
    np.testing.assert_array_equal(out["B11"], out["B"])

    for name, g in [("MS", original), ("P", p.double())]:
        pano, local = ms.project(g.view(-1, 15, 15), True)
        if name == "MS":
            out["align_MS"] = stitch((pano + local) / 2)
        else:
            out["C"] = stitch((pano + local) / 2)
            out["v3_P"] = native(g)
            out["overview_P"] = stitch(pano)
            out["local_P"] = stitch(local)
            for k in range(1, 4):
                out[f"rot{k}"] = stitch(np.roll(local, 60 * k, axis=1))
    for code in BITS:
        out["D" + code] = stitch(overview(m, code))
    for code in ("000", "111"):
        out["within" + code] = stitch(overview(within, code))
    # Two independent paths to D, one using the original flat shift.
    authored = torch.nan_to_num(shifted(m), nan=0.0, posinf=0.0, neginf=0.0)
    out["D"] = stitch(ms.project(authored.view(-1, 15, 15), True)[0])
    np.testing.assert_array_equal(out["D111"], out["D"])
    assert all(v.shape == (n,) and np.isfinite(v).all() for v in out.values())
    return out


@torch.inference_mode()
def project_file(path, meta, eu, v3=True):
    assert cohort.digest(path) == path.with_suffix(".sha256").read_text().strip()
    raw = torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False))
    assert raw.shape == (meta["windows"], 225, 896) and raw.dtype == torch.float32
    return vectors(*distances(raw, v3), meta["T"], eu)


def store(dest, meta, scores):
    name = dest / (meta["key"] + ".npz")
    temp = name.with_suffix(".part.npz")
    np.savez(temp, **scores)
    temp.replace(name)
    info = {k: meta[k] for k in ["key", "source", "input_sha", "T", "windows"]}
    info["scores"] = {k: cohort.sha(v.tobytes()) for k, v in scores.items()}
    name.with_suffix(".json").write_text(json.dumps(info, sort_keys=True) + "\n")


def read(dest, meta):
    name = dest / (meta["key"] + ".npz")
    info = json.loads(name.with_suffix(".json").read_text())
    for k in ["key", "source", "input_sha", "T", "windows"]:
        assert info[k] == meta[k]
    with np.load(name, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    assert info["scores"] == {k: cohort.sha(v.tobytes()) for k, v in out.items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "evaluator", "cache", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--sets", choices=cohort.SOURCES, nargs="+", default=cohort.SOURCES
    )
    parser.add_argument(
        "--available", action="store_true", help="Process completed caches only"
    )
    args = parser.parse_args()
    eu = trial.load_eu(args.evaluator)
    args.out.mkdir(parents=True, exist_ok=True)
    for meta, _, _ in cohort.real(args.data):
        if meta["source"] not in args.sets:
            continue
        path = args.cache / (meta["key"] + "_v3.npy")
        if args.available and not path.with_suffix(".sha256").is_file():
            continue
        if (args.out / (meta["key"] + ".json")).is_file():
            read(args.out, meta)
            continue
        store(args.out, meta, project_file(path, meta, eu))
        print(meta["source"], meta["key"], meta["windows"], flush=True)


if __name__ == "__main__":
    main()
