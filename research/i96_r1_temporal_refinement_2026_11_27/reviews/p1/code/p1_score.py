"""Score the frozen inference cache and summarize paired, spatially aligned gaps."""
import csv
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from p1_cache import array_sha, core, file_sha, json_sha, load_json, save_json, tasks
from p1_match import match

GAP_TOL = 3e-6


def regions(labels):
    events = {}
    support = {}
    for kind in ("weak", "strong"):
        events[kind], support[kind] = np.zeros(core.T, bool), np.zeros(core.T, bool)
        for e in labels["events"]:
            if e["cls"] == kind:
                a, b = e["start"], e["end"]
                events[kind][a:b] = True
                support[kind][max(0, a - 240):min(core.T, b + 240)] = True
    occupied = events["weak"] | events["strong"]
    if not occupied.any():
        return {labels["kind"]: np.ones(core.T, bool)}
    return {
        "weak": events["weak"] & ~events["strong"], "strong": events["strong"] & ~events["weak"],
        "both_events": events["weak"] & events["strong"],
        "weak_halo": support["weak"] & ~support["strong"] & ~occupied,
        "strong_halo": support["strong"] & ~support["weak"] & ~occupied,
        "both_halos": support["weak"] & support["strong"] & ~occupied,
        "background": ~(support["weak"] | support["strong"]),
    }


def distribution(values):
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    q = np.quantile(values, [0.05, 0.5, 0.95])
    return dict(n=len(values), mean=float(values.mean()), p05=float(q[0]), median=float(q[1]), p95=float(q[2]))


def gap_summary(masks, gaps, identity, normal):
    # A token column belongs to a region only if all four points agree.
    # Straddling columns are summarized separately; time-point projection uses exact masks.
    column_samples = np.asarray(core.STARTS60)[:, None, None] + np.arange(60)[None, :, None] * 4 + np.arange(4)
    assert np.all(np.sum(list(masks.values()), axis=0) == 1)
    columns = {region: mask[column_samples].all(-1) for region, mask in masks.items()}
    columns["mixed_column"] = ~np.any(list(columns.values()), axis=0)
    for region, memberships in columns.items():
        for name, gap in gaps.items():
            if gap.ndim == 1:
                if region == "mixed_column":
                    continue
                mask = masks[region]
                data, reference_data = gap[mask], normal[name][mask] if normal else None
            else:
                # (query view, 60 cols, 15 rows[, reference view]); identical view/col mask in N0.
                data = gap.swapaxes(1, 2)[memberships]
                reference_data = normal[name].swapaxes(1, 2)[memberships] if normal else None
            sample = distribution(data)
            if sample:
                yield dict(**identity, region=region, gap=name, comparison="observed", **sample)
            if reference_data is not None:
                sample = distribution(data - reference_data)
                if sample:
                    yield dict(**identity, region=region, gap=name, comparison="minus_aligned_N0", **sample)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def project(grid):
    windows = core.grid_to_window_vectors(grid, core.tile_centres())
    return core.stitch(windows.cpu().numpy(), core.STARTS60)


def score_one(run, entry, eligible, chunk, device):
    index = entry["index"]
    token_file = run / entry["cache_path"]
    assert file_sha(token_file) == entry["cache_sha256"], token_file
    with np.load(token_file) as z:
        assert all(array_sha(z[k]) == entry["token_sha256"][k] for k in ("global", "tile"))
        p, t = (torch.from_numpy(z[k]).to(device) for k in ("global", "tile"))
    g = core.interp_cols(p, core.coarse_centres(), core.tile_centres())
    grids, view_gap = match(g, t, eligible, chunk=chunk)
    if float(torch.nan_to_num(view_gap, nan=0).min()) < -GAP_TOL:
        raise ValueError(f"negative per-view joint gap at condition {index}")
    kth_gap = grids["SHARED_TOKEN"] - grids["SHARED_VIEW"]
    assert float(kth_gap.min()) >= -GAP_TOL, index
    norm = torch.nn.functional.normalize
    joint = torch.cat([norm(g, dim=-1), norm(t, dim=-1)], dim=-1)
    original_grid = core.oewk(joint.flatten(1, 2), eligible).view_as(kth_gap)
    grid_error = float((original_grid - grids["SHARED_TOKEN"]).abs().max())
    scored = {name: project(value) for name, value in grids.items()}
    replay_file = run / "replay" / f"{index:03d}.npz"
    assert file_sha(replay_file) == entry["replay_sha256"], replay_file
    with np.load(replay_file) as replay:
        projected_error = float(np.abs(scored["SHARED_TOKEN"] - replay["JOINT_P"]).max())
        scored.update({arm: replay[arm] for arm in ("BASE_P", "TINT_P", "TILE_P")})
    assert max(grid_error, projected_error) <= GAP_TOL, (index, grid_error, projected_error)
    for label, arm in (("ZFUSE_P", "BASE_P"), ("ZFUSE_TINT", "TINT_P")):
        scored[label] = (core.robust_z(scored[arm]) + core.robust_z(scored["TILE_P"])) / 2
    gaps = dict(per_view=view_gap.cpu().numpy(), post_k=kth_gap.cpu().numpy(),
                projected=scored["SHARED_TOKEN"] - scored["SHARED_VIEW"])
    return scored, grids, gaps, grid_error, projected_error


def main():
    ap = ArgumentParser(description=__doc__)
    for arg in ("stage", "run", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run, out = args.run, args.out
    frozen, cache = (load_json(run / f"{name}.json") for name in ("plan", "cache_manifest"))
    entries = cache["entries"]
    assert cache["encoded_images"] == frozen["expected_images"] == 15120 and len(entries) == 144
    assert file_sha(run / "plan.json") == cache["plan_sha256"]
    assert [e["index"] for e in entries] == list(range(len(entries)))
    assert all(check["passed"] for e in entries for check in e["parity"].values())
    eligible = core.disjoint_sets(frozen["starts"])
    check = [[j for j in range(21) if abs(i - j) > 3] for i in range(21)]
    assert eligible == check and min(map(len, check)) >= 3
    for sub in ("meta", "scores", "grids"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    diagnostics, gap_rows, score_by_base, meta_by_base = [], [], {}, {}
    normal = None
    assert np.array_equal(core.STARTS60, frozen["starts"])
    for (base, cond, raw, meta), entry in zip(tasks(args.stage), entries, strict=True):
        expected = frozen["cases"][entry["index"]]
        assert all(entry[k] == value for k, value in expected.items()), entry["index"]
        assert (base.name, cond, array_sha(raw), json_sha(meta)) == (
            expected["base"], expected["cond"], expected["raw_sha256"], expected["meta_label_sha256"])
        t0 = time.monotonic()
        scored, grids, gaps, grid_error, projected_error = score_one(run, entry, eligible, args.chunk, args.device)
        identity = dict(base=base.name, phase=base.ph, condition=cond)
        if cond == "N0":
            normal = gaps
        matched = normal if cond != "N0" else None
        gap_rows.extend(gap_summary(regions(meta["labels"]), gaps, identity, matched))
        index = entry["index"]
        grid_file = out / "grids" / f"{index:03d}.npz"
        np.savez_compressed(grid_file, **{k: v.cpu().numpy() for k, v in grids.items()},
                            per_view_gap=gaps["per_view"], post_k_gap=gaps["post_k"])
        diagnostics.append(dict(**identity, joint_grid_max_abs=grid_error, joint_stitch_max_abs=projected_error,
                                per_view_gap_min=float(np.nanmin(gaps["per_view"])),
                                post_k_gap_min=float(gaps["post_k"].min()), grid_sha256=file_sha(grid_file),
                                seconds=time.monotonic() - t0))
        score_by_base.setdefault(base.name, {}).update({f"{k}|{cond}": v for k, v in scored.items()})
        meta_by_base.setdefault(base.name, {})[cond] = meta
        print(index, base.name, cond, f"{grid_error:.3g} {projected_error:.3g}", flush=True)
    test = {}
    for base, scores in score_by_base.items():
        path = out / "scores" / f"{base}.npz"
        np.savez_compressed(path, **scores)
        meta = out / "meta" / f"{base}.json"
        save_json(meta, meta_by_base[base])
        test[base] = {"scores_sha256": file_sha(path), "meta_sha256": file_sha(meta), "arrays": len(scores)}
    write_csv(out / "matching_diagnostics.csv", diagnostics)
    write_csv(out / "gap_by_condition.csv", gap_rows)
    gaps_by_base = pd.DataFrame(gap_rows)
    gaps_by_base["kind"] = gaps_by_base.condition.str.split("|", regex=False).str[0]
    grouped = gaps_by_base.groupby(["base", "phase", "kind", "region", "gap", "comparison"])
    grouped["mean"].agg(mean="mean", n_conditions="size").reset_index().to_csv(out / "gap_by_base.csv", index=False)
    save_json(out / "matching_manifest.json", dict(
        code_sha256={p.name: file_sha(p) for p in (Path(__file__), Path(__file__).with_name("p1_match.py"))},
        token_manifest_sha256=file_sha(run / "cache_manifest.json"), eligibility=eligible,
        counts=[len(s) for s in eligible], k=3, chunk=args.chunk, device=args.device, bases=test,
    ))


if __name__ == "__main__":
    main()
