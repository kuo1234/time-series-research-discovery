"""Verify the archived #97/#95 sources on kuo; independently score one cached DEV condition.

Extract STUDY97 at I97 and SEAL95 at I95 with git archive, preserving the
research/ paths under ~/i98_r2/audit/pins. Copy this script to ~/i98_r2/audit.
On kuo, run from that directory:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$PWD/mpl" \
        ~/vlm4ts_phase_r/venv/bin/python -B audit_sources.py pins
The default output is ~/i98_r2/audit/source_audit.json. No encoder is constructed.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


I97 = "652cd67175e926cc6da7867aba9afd71e0940b5a"
I95 = "7affc7d8f179b61f20b0818812f8fb4d30b0a83f"
UPSTREAM = "0be0fc57112debc488b646202884547465d4a0fa"
STUDY97 = Path("research/i96_r1_temporal_refinement_2026_11_27")
SEAL95 = Path("research/i94_weak_anomaly_rescue_2026_11_27/phase2/results/numeric_integrity.json")
P1 = Path("reviews/p1")
P0 = Path("reviews/erratum1/results")
LABEL_FOLLOWUP = P1 / "label_followup/results"
REPLAY_ARMS = {"BASE_P", "TINT_P", "TILE_P", "JOINT_P"}
P1_ARMS = (REPLAY_ARMS - {"JOINT_P"}) | {
    "INDEP_VIEW", "SHARED_VIEW", "SHARED_TOKEN", "ZFUSE_P", "ZFUSE_TINT",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expect_sha(path, expected):
    actual = sha(path)
    assert actual == expected, (str(path), actual, expected)
    return actual


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def inventory(folder, names, suffix):
    assert {p.name for p in folder.glob(f"*{suffix}")} == set(names), folder


def arrays(path, keys, length):
    with np.load(path, allow_pickle=False) as source:
        assert len(source.files) == len(keys) and set(source.files) == keys, path
        result = {key: source[key] for key in source.files}
    assert all(v.shape == (length,) and np.isfinite(v).all() for v in result.values()), path
    return result


def pin_index(pins):
    index = {}
    anchors = {
        "MANIFEST.sha256": "cc5211ae4157155c577869291fb99a667e50b058cceb3f5cade0fb027def7405",
        "reviews/REVIEW_MANIFEST.sha256": "33c8c582785f6397ec5d899bda1bbfb998cad6444968c85c2779311c49a32c51",
    }
    for name, digest in anchors.items():
        manifest = pins / name
        expect_sha(manifest, digest)
        for row in manifest.read_text().splitlines():
            digest, name = row.split(maxsplit=1)
            index[Path(name)] = digest
    return index, anchors


def verify_pins(root, pins, index):
    copies = {
        Path("results/manifests/stageA_run_summary.json"): root / "stageA/run_summary.json",
        Path("results/manifests/stageC_run_summary.json"): root / "stageC/run_summary.json",
        Path("results/manifests/stageC_num_run_summary.json"): root / "stageC_num/run_summary.json",
        Path("results/manifests/numeric_import_summary.json"): root / "numeric/import_summary.json",
        P1 / "PROTOCOL.md": root / "p1/PROTOCOL.md",
    }
    for name in ("plan.json", "cache_manifest.json", "attempts.jsonl"):
        copies[P1 / "results" / name] = root / "p1/run" / name
    for name in ("matching_manifest.json", "matching_diagnostics.csv", "gap_by_base.csv", "gap_by_condition.csv"):
        copies[P1 / "results" / name] = root / "p1/scoring_final" / name
    for name in ("integrity.json", "corrected_real_spans.json", "real_label_audit.csv"):
        copies[P0 / name] = root / "erratum1/out/integrity" / name
    for name in ("replay_summary.json", "twitter_annotation_map.csv"):
        copies[LABEL_FOLLOWUP / name] = root / "p1/label_followup/results" / name
    for name in ("p1_cache.py", "p1_match.py", "p1_score.py"):
        copies[P1 / "code" / name] = root / "p1/code" / name
    exact, normalized = {}, {}
    for name, remote in copies.items():
        digest = expect_sha(pins / name, index[name])
        if remote.suffix == ".csv" and sha(remote) != digest:
            assert remote.read_bytes().replace(b"\r\n", b"\n") == (pins / name).read_bytes(), remote
            normalized[str(name)] = {"remote_sha256": sha(remote), "lf_sha256": digest}
        else:
            exact[str(name)] = expect_sha(remote, digest)
    return exact, normalized


def verify_implementation(root, pins, index, plan, matching):
    code_v5 = root / "code_v5"
    code_files = [*code_v5.glob("*.py"), *(code_v5 / "vendor_i94").glob("*.py")]
    code_files += [root / "p1/PROTOCOL.md", root / "p1/code/p1_cache.py"]
    digests = {}
    for path in code_files:
        name = (Path("code") / path.relative_to(code_v5) if path.is_relative_to(code_v5)
                else P1 / path.relative_to(root / "p1"))
        digests[path.name] = expect_sha(path, expect_sha(pins / name, index[name]))
    assert digests == plan["code_sha256"], "P1 plan code"
    for name, digest in matching["code_sha256"].items():
        assert digest == index[P1 / "code" / name], name
    return digests


def verify_dev(root, archive, old_seal, integrity):
    from import_numeric import ARMS as numeric_arms
    from stageA_run import ARMS, STRONG, fx

    stage, numeric = root / "stageA", root / "numeric"
    stage_items = load(stage / "run_summary.json")["bases"]
    num_items = load(numeric / "import_summary.json")["bases"]
    bases = fx.bases("DEV")
    names = {b.name for b in bases}
    assert len(names) == 30 and names == set(stage_items) == set(num_items)
    for folder in (stage, numeric, archive):
        inventory(folder / "meta", {f"{b}.json" for b in names}, ".json")
        inventory(folder / "scores", {f"{b}.npz" for b in names}, ".npz")
    counts = Counter()
    source_digests = old_seal["core_manifest_sha256"]
    for base in bases:
        name = base.name
        cases = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
        expected = json.loads(json.dumps({
            cond: {key: case[key] for key in ("meta", "labels")} for cond, case in cases.items()
        }))
        assert len(cases) == stage_items[name]["n_cond"] == 53, name
        for folder in (stage, numeric):
            assert load(folder / "meta" / f"{name}.json") == expected, (folder, name)
        stage_npz = stage / "scores" / f"{name}.npz"
        expect_sha(stage_npz, stage_items[name]["sha256"])
        counts["stageA_score_arrays"] += len(arrays(stage_npz, {f"{a}|{c}" for a in ARMS for c in cases}, 1440))

        original, metadata = archive / "scores" / f"{name}.npz", archive / "meta" / f"{name}.json"
        assert expect_sha(original, source_digests[f"numeric_core/scores/{name}.npz"]) == num_items[name]["src_sha256"]
        expect_sha(metadata, source_digests[f"numeric_core/meta/{name}.json"])
        old_cases = load(metadata)
        assert all(old_cases[c]["labels"] == expected[c]["labels"] for c in cases), name
        key_map = {f"{a.replace('num:', 'NUM_', 1)}|{c}": f"{a}|{c}" for a in numeric_arms for c in cases}
        imported = arrays(numeric / "scores" / f"{name}.npz", set(key_map), 1440)
        with np.load(original, allow_pickle=False) as source:
            assert all(np.array_equal(v, source[key_map[key]]) for key, v in imported.items()), name
        assert len(imported) == num_items[name]["n"]
        counts["numeric_score_arrays_value_equal_to_95"] += len(imported)
        counts["dev_regenerated_meta_label_conditions"] += len(cases)
    assert counts["stageA_score_arrays"] == integrity["dev"]["stageA"]["arrays"]
    assert counts["numeric_score_arrays_value_equal_to_95"] == integrity["dev"]["numeric"]["arrays"]
    return dict(counts, bases=len(bases), numeric_95_sealed_files=2 * len(bases))


def verify_real(root, pins, integrity):
    series = load(root / "stageC/run_summary.json")["series"]
    numeric = load(root / "stageC_num/run_summary.json")["series"]
    audit_rows = {row["series"]: row for row in rows(pins / P0 / "real_label_audit.csv")}
    assert len(series) == 245 and set(series) == set(numeric) == set(audit_rows)
    labels = integrity["label_file_sha256"]
    assert set(labels) == {str(Path(item["dir"]) / "anomalies.csv") for item in series.values()}
    for name, digest in labels.items():
        expect_sha(Path(name), digest)
    counts, benches = Counter(), Counter()
    for folder, items in (("stageC", series), ("stageC_num", numeric)):
        inventory(root / folder / "scores", {f"{s}.npz" for s in series}, ".npz")
        arms = set(integrity["real"][folder]["arms"])
        for name, item in items.items():
            primary = series[name]
            assert all(item[k] == primary[k] for k in ("bench", "dir", "T", "Tc")), name
            path = root / folder / "scores" / f"{name}.npz"
            expect_sha(path, item["scores_sha256"])
            counts[f"{folder}_score_arrays"] += len(arrays(path, arms, item["Tc"]))
    for name, item in series.items():
        raw = Path(item["dir"]) / f"{name}.csv"
        expect_sha(raw, item["raw_sha256"])
        frame = pd.read_csv(raw, usecols=["timestamp", "value"])
        ts = frame["timestamp"].to_numpy()
        assert len(ts) == item["T"] and np.isfinite(frame.to_numpy()).all(), raw
        n_win = (item["T"] - 240) // 60 + 1
        assert n_win == item["n_win"] and item["Tc"] == 240 + 60 * (n_win - 1), raw
        row = audit_rows[name]
        assert row["bench"] == item["bench"] and int(row["tail"]) == item["T"] - item["Tc"], raw
        assert int(row["descents"]) == int((ts[1:] < ts[:-1]).sum()), raw
        assert int(row["duplicate_timestamps"]) == len(ts) - len(np.unique(ts)), raw
        benches[item["bench"]] += 1
    return dict(counts, raw_csv_sha256_files=len(series), by_benchmark=dict(benches),
                label_file_sha256=labels, p0_timestamp_prefix_rows=len(audit_rows),
                p1_verified_label_contract=load(pins / LABEL_FOLLOWUP / "replay_summary.json"))


def compare_scores(new, old, limits, identity):
    diff = np.abs(new - old)
    exact = np.array_equal(new, old)
    rho = 1.0 if exact else float(spearmanr(new, old).statistic)
    stats = dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()), rho=rho, exact=exact)
    assert stats["max_abs"] <= limits["max_abs"] and stats["mean_abs"] <= limits["mean_abs"], (identity, stats)
    assert rho >= limits["rho_min"], (identity, stats)
    return stats


def spot_replay(root, src, weights, plan, entry, raw, core, p1_cache):
    index, base, cond = (entry[k] for k in ("index", "base", "cond"))
    assert (index, base, cond) == (0, "AR2_202612010001", "N0")
    checkpoint = expect_sha(weights, plan["checkpoint_sha256"])
    assert checkpoint == core.pl.WEIGHTS_SHA
    images = np.stack(core.pl.render_series(raw, core.pl.Own()))
    tiles = np.stack([tile for image in images for tile in core.tiles_of(image)])
    assert len(images) == 21 and len(tiles) == 84
    render_hashes = {"global": p1_cache.array_sha(images), "tile": p1_cache.array_sha(tiles)}
    assert all(digest == entry[f"{key}_render_sha256"] for key, digest in render_hashes.items())
    with np.load(root / "p1/run" / entry["cache_path"], allow_pickle=False) as cache:
        assert set(cache.files) == {"global", "tile"}
        for key in ("global", "tile"):
            value = cache[key]
            assert list(value.shape) == plan["shapes"][key] and str(value.dtype) == plan["dtype"]
            assert p1_cache.array_sha(value) == entry["token_sha256"][key] and np.isfinite(value).all()
        tokens = torch.from_numpy(cache["global"])

    upstream_files = {}
    for name in ("models/model_utils.py", "models/clip_vision.py"):
        expected = subprocess.check_output(["git", "-C", str(src.parent), "show", f"{UPSTREAM}:src/{name}"])
        upstream_files[name] = expect_sha(src / name, hashlib.sha256(expected).hexdigest())
    sys.path.insert(0, str(src))
    import models.model_utils as mu
    from models.clip_vision import multi_scale_aggregation

    # OEWK arms() needs only these scoring primitives; _setup() loads the encoder.
    scorer = object.__new__(core.pl.ViT4TSScorer)
    scorer.torch, scorer.mu, scorer.msa = torch, mu, multi_scale_aggregation
    scorer.MASK = mu.patch_scale(image_size=(240, 240))
    with torch.inference_mode():
        lmp = scorer.arms(tokens.reshape(21, 225, -1), which=("OEWK",))["OEWK"]
        p_score = core.score_grid(tokens, core.coarse_centres(), core.STARTS60)
    p1 = root / "p1"
    comparisons = {}
    with np.load(root / "stageA/scores" / f"{base}.npz", allow_pickle=False) as stage, \
         np.load(p1 / "run/replay/000.npz", allow_pickle=False) as replay, \
         np.load(p1 / "scoring_final/scores" / f"{base}.npz", allow_pickle=False) as final:
        for label, new, old in (
            ("BASE_LMP_vs_stageA", lmp, stage[f"BASE_LMP|{cond}"]),
            ("BASE_P_vs_stageA", p_score, stage[f"BASE_P|{cond}"]),
            ("BASE_P_vs_p1_replay", p_score, replay["BASE_P"]),
            ("BASE_P_vs_p1_scoring_final", p_score, final[f"BASE_P|{cond}"]),
        ):
            assert new.shape == old.shape == (1440,) and np.isfinite(new).all()
            comparisons[label] = compare_scores(new, old, plan["parity_limits"], label)
    return dict(index=index, base=base, condition=cond, device="cpu", checkpoint_sha256=checkpoint,
                render_images={"global": len(images), "tile": len(tiles)}, render_sha256=render_hashes,
                decompressed_token_sha256=entry["token_sha256"], upstream_file_sha256=upstream_files,
                comparisons=comparisons)


def verify_p1(root, pins, src, weights, plan, matching):
    import i96_core as core
    import p1_cache

    p1 = root / "p1"
    run, final = p1 / "run", p1 / "scoring_final"
    cache = load(run / "cache_manifest.json")
    expect_sha(run / "cache_manifest.json", matching["token_manifest_sha256"])
    expect_sha(run / "plan.json", cache["plan_sha256"])
    expect_sha(run / "attempts.jsonl", cache["ledger_sha256"])
    expect_sha(root / "stageA/run_summary.json", plan["stageA_summary_sha256"])
    assert plan["starts"] == core.STARTS60 and plan["layer"] == 12 and plan["dtype"] == "float32"
    assert plan["coarse_centres"] == core.coarse_centres().tolist()
    assert plan["tile_centres"] == core.tile_centres().tolist()
    eligible = core.disjoint_sets(plan["starts"])
    assert matching["k"] == core.KNN == 3 and matching["eligibility"] == eligible
    assert matching["counts"] == list(map(len, eligible))
    budget = load(pins / P1 / "results/budget_and_runtime.json")
    entries = cache["entries"]
    assert len(entries) == len(plan["cases"]) == budget["conditions"] == 144
    assert plan["images_per_condition"] == 105
    expected_images = 144 * plan["images_per_condition"]
    assert cache["encoded_images"] == plan["expected_images"] == budget["actual_images"] == expected_images
    ledger = [json.loads(line) for line in (run / "attempts.jsonl").read_text().splitlines()]
    assert [(e["index"], e["type"], e["images"]) for e in ledger] == [
        (i, action, 105) for i in range(144) for action in ("submitted", "encoded")
    ]
    assert all(a["epoch"] <= b["epoch"] for a, b in zip(ledger, ledger[1:]))
    assert budget["interrupted_or_retried_conditions"] == 0
    for folder, suffix in ((run / "entries", ".json"), (run / "tokens", ".npz"),
                           (run / "replay", ".npz"), (final / "grids", ".npz")):
        inventory(folder, {f"{i:03d}{suffix}" for i in range(144)}, suffix)
    diagnostics = rows(pins / P1 / "results/matching_diagnostics.csv")
    assert len(diagnostics) == 144
    metadata, replays = {}, {}
    token_bytes = 0
    for i, (entry, frozen, diag, task) in enumerate(zip(
        entries, plan["cases"], diagnostics, p1_cache.tasks(root / "stageA"), strict=True,
    )):
        base, cond, raw, meta = task
        assert frozen == dict(index=i, base=base.name, cond=cond, seed=base.seed, phase=base.ph,
                              raw_sha256=p1_cache.array_sha(raw), meta_label_sha256=p1_cache.json_sha(meta)), i
        assert all(entry[k] == value for k, value in frozen.items()), i
        assert (diag["base"], diag["condition"], int(diag["phase"])) == (base.name, cond, base.ph)
        assert load(run / "entries" / f"{i:03d}.json") == entry and entry["images"] == 105
        assert set(entry["parity"]) == REPLAY_ARMS and all(r["passed"] for r in entry["parity"].values())
        assert entry["cache_path"] == f"tokens/{i:03d}.npz"
        token = run / entry["cache_path"]
        expect_sha(token, entry["cache_sha256"])
        assert token.stat().st_size == entry["cache_bytes"], token
        token_bytes += entry["cache_bytes"]
        replay = run / "replay" / f"{i:03d}.npz"
        expect_sha(replay, entry["replay_sha256"])
        expect_sha(final / "grids" / f"{i:03d}.npz", diag["grid_sha256"])
        metadata.setdefault(base.name, {})[cond] = meta
        replays.setdefault(base.name, {})[cond] = arrays(replay, REPLAY_ARMS, 1440)
        if i == 0:
            spot = spot_replay(root, src, weights, plan, entry, raw, core, p1_cache)
    assert token_bytes == budget["cache_bytes"]
    assert len(metadata) == 6 and all(len(cases) == 24 for cases in metadata.values())
    assert set(metadata) == set(matching["bases"])
    inventory(final / "scores", {f"{name}.npz" for name in metadata}, ".npz")
    inventory(final / "meta", {f"{name}.json" for name in metadata}, ".json")
    comparisons, joint_errors = [], []
    for base, cases in metadata.items():
        record = matching["bases"][base]
        score_path, meta_path = final / "scores" / f"{base}.npz", final / "meta" / f"{base}.json"
        expect_sha(score_path, record["scores_sha256"])
        expect_sha(meta_path, record["meta_sha256"])
        assert load(meta_path) == cases
        scores = arrays(score_path, {f"{a}|{cond}" for a in P1_ARMS for cond in cases}, 1440)
        assert len(scores) == record["arrays"]
        stage = root / "stageA/scores" / f"{base}.npz"
        with np.load(stage, allow_pickle=False) as sealed:
            for cond, replay in replays[base].items():
                for arm in REPLAY_ARMS:
                    comparisons.append(compare_scores(replay[arm], sealed[f"{arm}|{cond}"],
                                                      plan["parity_limits"], (base, cond, arm)))
                    if arm != "JOINT_P":
                        assert np.array_equal(replay[arm], scores[f"{arm}|{cond}"]), (base, cond, arm)
                error = float(np.abs(replay["JOINT_P"] - scores[f"SHARED_TOKEN|{cond}"]).max())
                assert error <= 3e-6, (base, cond)
                joint_errors.append(error)
    replay_parity = dict(arrays=len(comparisons), exact_arrays=sum(c["exact"] for c in comparisons),
                         max_abs=max(c["max_abs"] for c in comparisons),
                         max_mean_abs=max(c["mean_abs"] for c in comparisons),
                         min_rho=min(c["rho"] for c in comparisons))
    return dict(conditions=144, bases=6, token_npz_files_sha256=144, token_bytes=token_bytes,
                replay_npz_files_sha256=144, scoring_grid_npz_files_sha256=144,
                scoring_final_score_files_sha256=6, scoring_final_meta_files_sha256=6,
                scoring_final_score_arrays=144 * len(P1_ARMS), replay_to_stageA=replay_parity,
                scoring_final_shared_token_vs_replay_joint_max_abs=max(joint_errors),
                dev_raw_and_meta_label_digests=144, ledger_rows=len(ledger), historical_images=expected_images,
                cached_global_p_spot_replay=spot)


def main():
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pins", type=Path, help="directory containing the archived research/ pin files")
    parser.add_argument("--root", type=Path, default=home / "i96_r1")
    parser.add_argument("--src", type=Path, default=home / "vlm4ts_phase_r/VLM4TS/src")
    parser.add_argument("--weights", type=Path,
                        default=home / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt")
    parser.add_argument("--out", type=Path, default=home / "i98_r2/audit/source_audit.json")
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    if not args.out.resolve().is_relative_to((home / "i98_r2/audit").resolve()):
        parser.error("--out must be under ~/i98_r2/audit")
    sys.dont_write_bytecode = True
    torch.set_num_threads(8)
    root, pins = args.root, args.pins / STUDY97
    index, anchors = pin_index(pins)
    exact, normalized = verify_pins(root, pins, index)
    expect_sha(pins / P1 / "results/budget_and_runtime.json", index[P1 / "results/budget_and_runtime.json"])
    plan = load(root / "p1/run/plan.json")
    matching = load(root / "p1/scoring_final/matching_manifest.json")
    code = verify_implementation(root, pins, index, plan, matching)
    integrity = load(pins / P0 / "integrity.json")
    archive = Path(load(root / "numeric/import_summary.json")["archive"])
    seal95 = args.pins / SEAL95
    digest95 = expect_sha(seal95, "4f5378e0d24fd1e2c0e692452ad3013a3702dd0d7cec145405acd21484656cf8")
    expect_sha(archive.parent / "numeric_integrity.json", digest95)
    sys.path[:0] = [str(root / "code_v5"), str(root / "p1/code")]
    dev = verify_dev(root, archive, load(seal95), integrity)
    real = verify_real(root, pins, integrity)
    p1 = verify_p1(root, pins, args.src, args.weights, plan, matching)
    result = dict(status="passed", issue97_commit=I97, issue95_commit=I95, upstream_commit=UPSTREAM,
                  image_encodes=0, confirm_generated=False, pin_manifest_sha256=anchors,
                  exact_remote_pin_sha256=exact, csv_newline_only_differences=normalized,
                  p1_plan_code_sha256=code, numeric_95_seal_sha256=digest95,
                  dev=dev, real=real, p1=p1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    pending.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
