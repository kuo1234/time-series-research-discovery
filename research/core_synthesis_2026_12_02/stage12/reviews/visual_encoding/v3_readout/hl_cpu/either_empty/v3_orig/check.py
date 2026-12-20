"""Cross-check V3 imagery and original pooling/scoring against pinned source."""

import argparse
import ast
import sys
from pathlib import Path

import encode
import multiscale as ms
import numpy as np
import torch
import torch.nn.functional as F
from encode import HERE, cohort

PIN = HERE.parents[3] / "v2"
VISION = "4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f"
UTILS = "1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3"
RENDER = "48811c99c33df2ae48a9a2036069db52313dd278f1fc3818789570f248720ad4"


def definitions(path, sha, ns, names):
    # Import only the specified original definitions, omitting OpenCLIP setup.
    if cohort.digest(path) != sha:
        raise ValueError("Unrecognized source file")
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    assert len(tree.body) == len(names)
    exec(compile(tree, str(path), "exec"), ns)  # noqa: S102 - pinned function definitions above


def check_render(m, x):
    assert cohort.digest(PIN / "operators.py") == RENDER
    sys.path.insert(0, str(PIN))
    import operators

    z = encode.normalize(x)
    old = operators.render(z, np.arange(m["windows"]) * 60, "V3", None)
    new = encode.v3(z)
    n = 0
    for _, batch in old:
        np.testing.assert_array_equal(batch, np.stack([next(new) for _ in batch]))
        n += len(batch)
    assert n == m["windows"] and next(new, None) is None
    print("Identical V3 images", n)


def check_scores(raw, src):
    ns = {"F": F, "torch": torch, "np": np}
    definitions(
        src / "model_utils.py",
        UTILS,
        ns,
        {
            "patch_scale",
            "harmonic_aggregation",
            "few_shot",
            "aggregate_anomaly_map",
            "stitch_anomaly_maps",
        },
    )
    definitions(src / "clip_vision.py", VISION, ns, {"multi_scale_aggregation"})
    helper = ns["patch_scale"]((240, 240))
    lrg, mid, lm, mm = ns["multi_scale_aggregation"](raw, 16, helper)
    maps = []
    for k, t, mask in [(3, lrg, lm), (2, mid, mm), (1, raw, None)]:
        if k > 1:
            torch.testing.assert_close(ms.mask(k), mask.T.long())
            torch.testing.assert_close(ms.pool(raw, ms.mask(k)), t, rtol=0, atol=0)
        mem = t.median(dim=0).values
        torch.testing.assert_close(ms.memory(t), mem, rtol=0, atol=0)
        d = ns["few_shot"]({"a": t}, t, ["a"] * len(t))
        torch.testing.assert_close(ms.match(t, mem), d, rtol=0, atol=1e-7)
        maps.append(
            ns["harmonic_aggregation"]((len(t), 15, 15), d, mask)
            if k > 1
            else d.view(-1, 15, 15)
        )
    fused = torch.nan_to_num(sum(maps) / 3, nan=0.0, posinf=0.0, neginf=0.0)
    got = dict(ms.grids(raw, True))["MS"]
    torch.testing.assert_close(got, fused, rtol=0, atol=1e-7)
    assert (got[:, -1, -1] == 0).all()
    maps240 = F.interpolate(fused[:, None], size=(240, 240), mode="bilinear")[
        :, 0
    ].numpy()
    ref = ns["stitch_anomaly_maps"](maps240, 4, 0.25)

    class Covered:
        @staticmethod
        def align_anomaly_vector(a, *args):
            return a

    new = ms.stitch(ms.project(got), len(ref), Covered)
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-7)
    print(
        "Max absolute errors, grid and covered score",
        float((got - fused).abs().max()),
        float(abs(new - ref).max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for item in ("data", "cache", "src"):
        p.add_argument(item, type=Path)
    args = p.parse_args()
    m, x = next(encode.jobs(args.data, ["Occupancy"]))
    check_render(m, x)
    # Even sample to exercise the lower-middle convention.
    path = args.cache / (m["key"] + "_v3.npy")
    assert cohort.digest(path) == path.with_suffix(".sha256").read_text().strip()
    check_scores(torch.from_numpy(np.load(path)[:6]), args.src)
