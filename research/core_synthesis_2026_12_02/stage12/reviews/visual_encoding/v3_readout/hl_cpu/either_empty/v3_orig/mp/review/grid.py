"""Separate moving M vs L, and shifting a map before vs after fusion."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signals as sg
from signals import cohort, ms, trial


@torch.inference_mode()
def examine(path, m, eu):
    assert cohort.digest(path) == path.with_suffix(".sha256").read_text().strip()
    raw = torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False))
    assert raw.shape == (m["windows"], 225, 896)
    p, mid, large, _ = sg.distances(raw, False)
    base = sg.fuse(large, mid, p)

    def project(grid):
        return ms.stitch(ms.project(grid.reshape(-1, 15, 15)), m["T"], eu)

    out = {"base": project(base)}
    for name, b, c in (("move_M", 1, 0), ("move_L", 0, 1), ("move_ML", 1, 1)):
        grid = sg.fuse(
            sg.shifted(large) if c else large, sg.shifted(mid) if b else mid, p
        )
        grid[:, -1] = base[:, -1]
        out[name] = project(grid)
    post = sg.shifted(base)
    post[:, -1] = base[:, -1]
    out["move_all"] = project(post)

    # Hold the final column stationary in every row, eliminating row wrap.
    def horizontal(t):
        z = t.clone().reshape(-1, 15, 15)
        z[:, :, :14] = t.reshape(-1, 15, 15)[:, :, 1:]
        return z.reshape(-1, 225)

    out["only_horizontal"] = project(sg.fuse(horizontal(large), horizontal(mid), p))
    out["all_horizontal"] = project(horizontal(base))
    return out


def main():
    parser = argparse.ArgumentParser()
    for k in ("data", "evaluator", "cache", "vectors", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--spot", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    eu = trial.load_eu(a.evaluator)
    if a.spot:
        from spot import selected

        cases = selected()
    else:
        cases = cohort.real(a.data)
    for m, _, _ in cases:
        path = a.cache / (m["key"] + "_v3.npy")
        out = examine(path, m, eu)
        v = sg.read(a.vectors, m)
        np.testing.assert_array_equal(out["base"], v["B00"])
        np.testing.assert_array_equal(out["move_ML"], v["B10"])
        np.savez(a.out / (m["key"] + ".npz"), **out)
        print(m["source"], m["key"], flush=True)


if __name__ == "__main__":
    main()
