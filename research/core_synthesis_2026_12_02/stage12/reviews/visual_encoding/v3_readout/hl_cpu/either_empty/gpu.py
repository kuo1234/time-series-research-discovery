"""GPU adapter for the existing sealed PAPER11 installation."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import method

import lab_run  # isort: skip
from cohort import digest, sha


def runtime(base, work):
    import lab
    import operators as op

    lab.P = base / "upstream"
    lab.SCRATCH = work
    env, build, pre = lab.runtime()
    os.chdir(base)
    net = build()
    mu, _, _, draw, _ = lab.s4.load_source(lab.P / "src", "0be0fc5")
    return env, (net, pre, lab, mu, draw, op)


def original(x, eu, state):
    """Released harmonic membership and native stitch, no FIXED correction."""
    import torch

    net, pre, lab, mu, draw, _ = state
    s4 = lab.s4
    with tempfile.TemporaryDirectory(dir=lab.SCRATCH) as folder, torch.no_grad():
        d = Path(folder)
        _, imgs = s4.render_views(x, pre, draw, 0.1, d)
        n = len(imgs)
        assert n == (len(x) - 240) // 60 + 1
        tokens, (lm, mm) = s4.encode(net, imgs, 25, d / "tokens")
        mem = s4.median_memory(mu, tokens, "id")["id"]
        maps = np.lib.format.open_memmap(
            d / "maps.npy", mode="w+", dtype="<f8", shape=(n, 240, 240)
        )
        for i in range(0, n, 25):
            b = min(25, n - i)
            hw = (b, 15, 15)
            sim = {
                k: mu.few_shot(
                    {"id": mem[k]},
                    torch.from_numpy(np.array(t[i : i + b], copy=True)).cuda(),
                    ["id"] * b,
                )
                for k, t in tokens.items()
            }
            a = mu.harmonic_aggregation(hw, sim["L"], lm).cuda()
            m = mu.harmonic_aggregation(hw, sim["M"], mm).cuda()
            p = sim["P"].reshape(hw).cuda()
            fused = torch.nan_to_num((a + m + p) / 3, nan=0.0, posinf=0.0, neginf=0.0)
            maps[i : i + b] = (
                torch.nn.functional.interpolate(
                    fused[:, None], size=(240, 240), mode="bilinear"
                )
                .squeeze(1)
                .cpu()
                .numpy()
            )
        return eu.align_anomaly_vector(
            mu.stitch_anomaly_maps(maps, 4, 0.25), len(x), 240, 60, n
        )


def points(x, eu, state):
    net, pre, lab, _, _, op = state
    h = sha(x.tobytes())
    with patch.object(lab, "load_x", return_value=(x, h)):
        for arm in ("V3", "B0"):
            got, z, _ = lab.score(net, pre, {"set": "D", "T": len(x)}, arm, {}, {})
            assert got == h and z["legal"].min() > 0
            np.testing.assert_array_equal(z["starts"], np.arange(0, len(x) - 239, 60))
            if arm == "V3":
                v = method.experiment.vectors(z["grid"], op, "cuda")
                out = method.experiment.series_scores(v, len(x), op)
                del out["S"]
                np.testing.assert_array_equal(out["L"], z["points"])
            else:
                out["B0"] = z["points"]
    out["ORIG"] = original(x, eu, state)
    assert h == sha(x.tobytes())
    return out


def pilot(base, src, state):
    inv = pd.read_csv(base / "inventory.csv")
    inv["key"] = inv.series.map(lambda x: sha(x.encode())[:24])
    old = pd.read_csv(base / "series.csv").set_index(["series", "arm"])
    report = []
    for r in (
        inv[inv.dataset.isin(["A1", "Art", "SMAP"])]
        .drop_duplicates("dataset")
        .itertuples()
    ):
        x = lab_run.load_input(r, src.root)
        v, b = lab_run.old_points(r, base, old)
        assert digest(src.root / r.cache) == r.cache_sha
        with np.load(src.root / r.cache, allow_pickle=False) as z:
            orig = src.eu.align_anomaly_vector(z["ORIG"], r.T, 240, 60, r.windows)
        gold = lab_run.truth_for(r, src)
        new = points(x, src.eu, state)
        method.predict(new, src.eu)
        for arm, ref in [("L", v), ("B0", b), ("ORIG", orig)]:
            now = new[arm]
            diff = float(np.abs(now - ref).max())
            print("pilot", r.key, arm, diff)
            assert diff <= 1e-4
            for alpha in method.ALPHAS:
                a, b = [
                    src.eu.compute_detection_intervals(t, alpha, smoothing=True)[0]
                    for t in (now, ref)
                ]
                counts = src.eu.window_wise_metrics(gold, a)
                assert counts == src.eu.window_wise_metrics(gold, b)
                report.append(
                    dict(
                        key=r.key,
                        arm=arm,
                        alpha=alpha,
                        max_abs=diff,
                        boundaries_equal=np.array_equal(a, b),
                        **{k: int(v) for k, v in counts.items()},
                    )
                )
    assert len(report) == 27
    return report
