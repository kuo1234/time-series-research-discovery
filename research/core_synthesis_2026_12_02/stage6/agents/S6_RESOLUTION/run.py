"""Launch via S6_RESOLUTION/launch.sh."""
import sys
import os
import json
from pathlib import Path
import time

import numpy as np

HOME = Path.home() / "geo_pilot"
OUT = HOME / "resolution_1212"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "S6_HEADROOM"))
import headroom_eval as he
import geo_run as geo
import pandas as pd


def stitch(grid, starts, size):
    import torch
    import lab
    import i96_core as core

    g = torch.from_numpy(np.nan_to_num(grid.astype(float).reshape(-1, 15, 15), posinf=0.))
    smooth = core.grid_to_window_vectors(g, core.coarse_centres()).numpy()
    rows = torch.nn.functional.interpolate(g[:, None], (240, 15), mode="bilinear",
                                           align_corners=False)[:, 0]
    columns = rows.topk(core.TOPK_ROWS, dim=1).values.mean(1).numpy()
    # 4 identical 4-point cells per column; retain shifted tail boundaries exactly.
    steps = columns.repeat(4, axis=1).repeat(4, axis=1)
    mx, hard = np.full((2, size), -np.inf)
    acc, count = np.zeros((2, size))
    for i, s in enumerate(starts):
        sl = slice(s, s + 240)
        mx[sl] = np.maximum(mx[sl], smooth[i])
        hard[sl] = np.maximum(hard[sl], steps[i])
        acc[sl] += steps[i]
        count[sl] += 1
    assert count.min() > 0
    return dict(R0=lab.readout(grid, starts, size, 240), R1=mx, R2=hard, R3=acc/count)


def score(r, device):
    import lab
    import rr_features as rr
    import geo_core
    x = geo.series_values(lab, r.series, r.crop)
    starts, images = geo.render_windows(lab, x)
    a, b = geo.encode_ab(lab.enc().visual, images, device=device)
    del b, images
    a = geo_core.round_tokens_fp16(a)
    pcw = rr.apply_pcw_transform(a, rr.fit_pcw_transform(a, shrinkage=.1))
    grid = rr.e21_k3_x30_grids(pcw, starts, device=device, batch_windows=2)["x30"]
    scores = stitch(grid, starts, len(x))
    with np.load(HOME / f"headroom_a1_full/scores/{r.series}.npz") as ref:
        assert np.array_equal(starts, ref["starts"])
        diff = np.abs(scores["R0"] - ref["H0_x30"])
        print(r.series, device, "max_abs", diff.max(), "neq", np.count_nonzero(diff), flush=True)
        print("point_parity", diff.max() <= 1e-5)
    np.savez(OUT / f"scores/{r.series}.npz", **scores, code_fingerprint="resolution-v1")


def evaluate(r):
    he.EVAL_KEYS = ("R0", "R1", "R2", "R3")
    he.META = pd.read_csv(geo.GEO_ROOT / "S4_BENCH/data/dev_series_v1.csv").set_index("id")
    n = r.series
    he.evaluate_task((n, r.crop, r.T, OUT / f"scores/{n}.npz",
        OUT / f"metrics/{n}.json", geo.GEO_ROOT / f"S5_P4/store/labels/{n}.npy",
        Path(os.environ["S4LAB_SP"]) / f"data/tsbadu/TSB-AD-U/{n}.csv"))
    actual = json.loads((OUT / f"metrics/{n}.json").read_text())["metrics"]["R0"]
    ref = json.loads((HOME / f"headroom_a1_full/metrics/{n}.json").read_text())["metrics"]["H0_x30"]
    diff = abs(actual["VUS-PR"] - ref["VUS-PR"])
    print(n, "vus_abs", diff, "vus_parity", diff <= 1e-6)


if __name__ == "__main__":
    from types import SimpleNamespace
    device = sys.argv[1]
    os.environ["S4LAB_DEVICE"] = device
    import torch
    import lab
    if device == "cuda":
        lab.enc()
        torch.cuda.set_per_process_memory_fraction(.20)
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    pool = geo.load_pool()
    pool.to_csv(OUT / "pool.csv", index=False)
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    print("threads", torch.get_num_threads(), "pid", os.getpid())
    start = time.monotonic()
    for i, d in enumerate(pool.to_dict("records"), 1):
        r = SimpleNamespace(**d)
        if not (OUT / f"scores/{r.series}.npz").exists():
            score(r, device)
        evaluate(r)
        print("completed", i, "elapsed", time.monotonic() - start)
    print("DONE", len(pool))
