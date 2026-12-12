from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from w2r_analysis import (
    DEFERRED_ARMS,
    PREF_ARMS,
    PREF_CONDITIONS,
    calculate_pref_z,
    decide_w2r,
    evaluate_r1,
    evaluate_r2,
    evaluate_r3,
    evaluate_r4,
    group_bootstrap,
    nms_event_recall,
)
from launch_w2r_train_slots import (
    MAX_W2R_CONCURRENT_FOLDS,
    MIN_W2R_SLOT_FRACTION,
    _fold_receipt_passes,
    _parse_fold_worker_command,
    _run_manifest_compatible_for_resume,
)
from w2r_data import (
    DiskBackedW2RStore,
    W2RBatchSource,
    W2RSequenceFeatures,
    assemble_e_features,
    build_selection_interventions,
    cyclic_sequence_donors,
    reference_pool_indices,
    selected_pair_batch,
    stitch_window_probabilities,
    window_column_targets,
)
from w2r_inference import average_seed_probabilities
from w2r_model import (
    ARM_NAMES,
    E_DIM,
    PRIMARY_TRAINING_ARMS,
    W2RModel,
    count_parameters,
    create_w2r_model,
)
from w2r_n1 import aggregate_n1_by_group, n1_replay_event
from run_w2r_analysis import (
    _analyze_pref,
    _audit_store_provenance,
    _common_group_set_receipt,
    _read_pcw_x30_score,
    _summarize_pref_effective_support,
)
import run_w2r_pref_scores as pref_score_runner
import w2r_resources
from w2r_preflight import (
    PREF_COPY_SLOTS,
    PREF_REFERENCE_STARTS,
    count_n1_sequence,
    estimate_w2r_cost,
    pref_selection_counts,
    pref_geometry_bounds,
    summarize_n1_counts,
    validate_pref_fold_membership,
)
from w2r_selection import (
    PAIR_PARITY_ATOL,
    PairSelection,
    build_pref_shuffle_interventions,
    cross_sequence_source_indices,
    descriptive_label_agreement,
    gather_selected_reference_tokens,
    knn_grid_selection_parity,
    natural_shuffle_permutation,
    pack_selected_reference_candidates,
    pack_selection_cache,
    pref_shuffle_sources,
    select_reference_pairs,
    shuffle_marginal_diagnostics,
    slice_pair_selection,
    shuffle_selection_blocks,
    transfer_selection_block,
    unpack_selection_cache,
)
from w2r_training import (
    SEEDS,
    W2RFoldStandardizer,
    _move_batch,
    column_targets,
    group_equal_positive_weight,
    group_epoch_batches,
    sample_group_epoch,
)

HERE = Path(__file__).resolve().parent
TEST_DEVICE = os.environ.get("S6_W2R_TEST_DEVICE", "cpu")
if TEST_DEVICE == "cuda" and not torch.cuda.is_available():
    pytest.skip("S6_W2R_TEST_DEVICE=cuda but CUDA is unavailable", allow_module_level=True)


def _pref_exact_guard_ast():
    source = Path(pref_score_runner.__file__).read_text()
    module = ast.parse(source)
    score_pref = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "score_pref"
    )
    guards = [
        node
        for node in ast.walk(score_pref)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "condition_name"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.In)
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Name)
        and node.test.comparators[0].id == "PREF_EXACT_CONDITIONS"
    ]
    assert len(guards) == 1
    return guards[0]


def _pref_exact_guard_runtime():
    guard = _pref_exact_guard_ast()
    code = compile(
        ast.fix_missing_locations(
            ast.Module(body=[copy.deepcopy(guard)], type_ignores=[])
        ),
        str(pref_score_runner.__file__),
        "exec",
    )
    slots = pref_score_runner.PREF_COMMON_ANCHOR_SLOTS
    arms = pref_score_runner.CORE_ANALYSIS_ARMS
    seeds = pref_score_runner.SEEDS
    exact_feature = {
        "anchor_tokens": np.zeros((len(slots), 4), dtype=np.float32),
        "references": np.zeros((len(slots), 240, 4), dtype=np.float32),
        "reference_starts": np.arange(len(slots), dtype=np.int64) * 240,
        "anchor_starts": np.arange(len(slots), dtype=np.int64) * 240,
        "query": np.zeros((1, 4), dtype=np.float32),
        "query_e": np.zeros((1, 3), dtype=np.float32),
        "query_selection": object(),
    }
    score_calls = []
    feature_calls = []

    def fake_score(*_args):
        score_calls.append(True)
        return np.zeros((1, 240), dtype=np.float32)

    namespace = {
        "condition_name": None,
        "shape": "spike",
        "rendered": {("spike", "C5", "exact"): object()},
        "p5_probe": object(),
        "encoded": {},
        "pcw_state": object(),
        "models": {(arm, seed): object() for arm in arms for seed in seeds},
        "scalers": {(arm, seed): object() for arm in arms for seed in seeds},
        "exact_query_by_seed": {
            seed: {
                arm: {
                    condition: {}
                    for condition in pref_score_runner.PREF_EXACT_CONDITIONS
                }
                for arm in arms
            }
            for seed in seeds
        },
        "group": "synthetic-probe-group",
        "CORE_ANALYSIS_ARMS": arms,
        "SEEDS": seeds,
        "PREF_EXACT_CONDITIONS": pref_score_runner.PREF_EXACT_CONDITIONS,
        "PREF_COMMON_ANCHOR_SLOTS": slots,
        "ZONE": pref_score_runner.ZONE,
        "_condition_feature_bundle": (
            lambda *_args: (feature_calls.append(True), exact_feature)[1]
        ),
        "select_reference_pairs": lambda *_args, **_kwargs: object(),
        "build_pref_shuffle_interventions": lambda _selection, _starts: {
            "query_selection_by_anchor": {slot: object() for slot in slots}
        },
        "_concat": lambda rows: rows,
        "_score": fake_score,
        "np": np,
    }
    return code, namespace, score_calls, feature_calls


def test_pref_exact_arm_loop_is_nested_under_exact_condition_guard():
    guard = _pref_exact_guard_ast()
    exact_arm_loops = [
        node
        for node in ast.walk(guard)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "arm"
        and isinstance(node.iter, ast.Name)
        and node.iter.id == "CORE_ANALYSIS_ARMS"
    ]
    assert len(exact_arm_loops) == 1
    assert exact_arm_loops[0] in guard.body


def test_pref_nonexact_condition_after_exact_does_not_reuse_exact_feature():
    code, namespace, score_calls, feature_calls = _pref_exact_guard_runtime()

    namespace["condition_name"] = "A"
    exec(code, namespace)
    assert score_calls == []
    assert feature_calls == []
    assert "exact_feature" not in namespace

    namespace["condition_name"] = "C5"
    exec(code, namespace)
    expected_calls = len(pref_score_runner.CORE_ANALYSIS_ARMS) * len(
        pref_score_runner.SEEDS
    )
    assert len(score_calls) == expected_calls
    assert len(feature_calls) == 1
    previous_feature = namespace["exact_feature"]

    namespace["condition_name"] = "A"
    exec(code, namespace)
    assert len(score_calls) == expected_calls
    assert len(feature_calls) == 1
    assert namespace["exact_feature"] is previous_feature


def test_pref_exact_query_scores_only_use_registered_exact_condition_keys():
    module = ast.parse(Path(pref_score_runner.__file__).read_text())
    score_pref = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "score_pref"
    )
    initializer = next(
        node.value
        for node in ast.walk(score_pref)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "exact_query_by_seed"
    )
    assert any(
        isinstance(generator.target, ast.Name)
        and generator.target.id == "condition"
        and isinstance(generator.iter, ast.Name)
        and generator.iter.id == "PREF_EXACT_CONDITIONS"
        for generator in ast.walk(initializer)
        if isinstance(generator, ast.comprehension)
    )

    code, namespace, _score_calls, _feature_calls = _pref_exact_guard_runtime()
    namespace["condition_name"] = "C5"
    exec(code, namespace)

    for seed in pref_score_runner.SEEDS:
        for arm in pref_score_runner.CORE_ANALYSIS_ARMS:
            by_condition = namespace["exact_query_by_seed"][seed][arm]
            assert set(by_condition) == set(pref_score_runner.PREF_EXACT_CONDITIONS)
            assert set(by_condition["C5"]) == {"synthetic-probe-group"}
            assert all(
                not by_condition[condition]
                for condition in pref_score_runner.PREF_EXACT_CONDITIONS
                if condition != "C5"
            )


def test_supervisor_can_identify_matching_live_workers_and_complete_fold_receipts(
    tmp_path,
):
    runner = tmp_path / "run_w2r_train.py"
    pool = tmp_path / "pool.csv"
    feature_store = tmp_path / "feature_store"
    output_root = tmp_path / "training"
    argv = [
        "/venv/bin/python",
        str(runner),
        "--fold",
        "3",
        "--pool-manifest",
        str(pool),
        "--feature-store",
        str(feature_store),
        "--output-root",
        str(output_root),
        "--device",
        "cuda",
        "--memory-fraction",
        "0.1",
    ]
    assert (
        _parse_fold_worker_command(
            argv,
            runner=runner,
            pool_manifest=pool,
            feature_store=feature_store,
            output_root=output_root,
        )
        == 3
    )
    assert (
        _parse_fold_worker_command(
            argv,
            runner=runner,
            pool_manifest=pool,
            feature_store=feature_store,
            output_root=tmp_path / "other-training",
        )
        is None
    )

    receipt = {
        "status": "PASS_FOLD_TRAINING_AND_OOF",
        "fold": 3,
        "fit_count": len(PRIMARY_TRAINING_ARMS) * len(SEEDS),
        "token_storage_dtype": "float16",
        "fits": [
            {
                "arm": arm,
                "seed": seed,
                "training_receipt": {"status": "PASS_TRAINED"},
            }
            for arm in PRIMARY_TRAINING_ARMS
            for seed in SEEDS
        ],
    }
    assert _fold_receipt_passes(receipt, 3, "float16")
    assert not _fold_receipt_passes(receipt, 3, "float32")

    deferred_receipt = {
        **receipt,
        "run_phase": "deferred",
        "fit_count": len(DEFERRED_ARMS) * len(SEEDS),
        "fits": [
            {
                "arm": arm,
                "seed": seed,
                "training_receipt": {"status": "PASS_TRAINED"},
            }
            for arm in DEFERRED_ARMS
            for seed in SEEDS
        ],
    }
    assert _fold_receipt_passes(
        deferred_receipt,
        3,
        "float16",
        training_arms=DEFERRED_ARMS,
        phase="deferred",
    )
    assert not _fold_receipt_passes(
        deferred_receipt, 3, "float16", training_arms=PRIMARY_TRAINING_ARMS
    )
    assert 2 <= MAX_W2R_CONCURRENT_FOLDS <= 3


def test_scheduler_fraction_can_change_on_resume_without_changing_fit_contract():
    original = {
        "protocol": "W2-R_PREREG_v3_639d44b",
        "pool_manifest": "/frozen/pool.csv",
        "memory_fraction": 0.08,
        "training_arms": list(ARM_NAMES),
    }
    reduced_reservation = {
        **original,
        "memory_fraction": 0.05,
        "training_arms": list(PRIMARY_TRAINING_ARMS),
        "execution_scope_amendment": "W2-A1",
        "deferred_arms": ["C-xshuffle", "C-scalar"],
    }
    changed_training_contract = {
        **reduced_reservation,
        "protocol": "different-preregistration",
    }
    assert MIN_W2R_SLOT_FRACTION == pytest.approx(0.05)
    assert _run_manifest_compatible_for_resume(original, reduced_reservation)
    assert not _run_manifest_compatible_for_resume(
        original, changed_training_contract
    )


def test_pref_analysis_accepts_json_stringified_seed_keys():
    groups = [f"g{index:02d}" for index in range(16)]
    query_by_seed = {}
    anchors_by_seed = {}
    for seed_index, seed in enumerate((20261208, 20261209, 20261210)):
        query_by_seed[str(seed)] = {
            arm: {
                condition: {
                    group: (
                        0.35
                        + 0.001 * group_index
                        + 0.002 * condition_index
                        + 0.003 * PREF_ARMS.index(arm)
                        + 0.0001 * seed_index
                    )
                    for group_index, group in enumerate(groups)
                }
                for condition_index, condition in enumerate(PREF_CONDITIONS)
            }
            for arm in PREF_ARMS
        }
        anchors_by_seed[str(seed)] = {
            arm: {
                group: [
                    0.2 + 0.001 * group_index + 0.01 * anchor_index
                    + 0.001 * PREF_ARMS.index(arm)
                    + 0.0001 * seed_index
                    for anchor_index in range(11)
                ]
                for group_index, group in enumerate(groups)
            }
            for arm in PREF_ARMS
        }
    ensemble_scores = {
        arm: {
            condition: {
                group: float(
                    np.mean(
                        [
                            query_by_seed[str(seed)][arm][condition][group]
                            for seed in (20261208, 20261209, 20261210)
                        ]
                    )
                )
                for group in groups
            }
            for condition in PREF_CONDITIONS
        }
        for arm in PREF_ARMS
    }
    ensemble_anchors = {
        arm: {
            group: np.mean(
                np.asarray(
                    [
                        anchors_by_seed[str(seed)][arm][group]
                        for seed in (20261208, 20261209, 20261210)
                    ],
                    dtype=np.float64,
                ),
                axis=0,
            ).tolist()
            for group in groups
        }
        for arm in PREF_ARMS
    }
    receipt = {
        "status": "PASS_W2R_PREF_CACHE_ONLY_SCORES",
        "encoder_invocations": 0,
        "metric_or_natural_score_reads": 0,
        "query_scores_shape_averaged_per_seed": query_by_seed,
        "common_anchor_scores_per_seed": anchors_by_seed,
        "ensemble_condition_scores": ensemble_scores,
        "ensemble_anchor_scores": ensemble_anchors,
    }
    result = _analyze_pref(receipt)
    assert set(result["per_seed_z"]) == {
        20261208,
        20261209,
        20261210,
    }
    assert set(result["per_seed_fixed_B_denominator_z"]) == {
        20261208,
        20261209,
        20261210,
    }


def _normalized_fixture(seed: int = 13):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(2, 225, 896)).astype(np.float32)
    refs = rng.normal(size=(4, 225, 896)).astype(np.float32)
    return q, refs


def _fixture_knn_grid(zq, zr, excl, *, k=1, mode="cross"):
    assert mode == "cross"
    device = "cuda" if torch.cuda.is_available() and TEST_DEVICE == "cuda" else "cpu"
    q = F.normalize(torch.as_tensor(zq, dtype=torch.float32, device=device), dim=-1)
    r = F.normalize(torch.as_tensor(zr, dtype=torch.float32, device=device), dim=-1)
    sims = (q.reshape(-1, 896) @ r.reshape(-1, 896).T).view(
        len(q), 225, len(r), 225
    )
    distances = 0.5 * (1.0 - sims.amax(dim=-1))
    excluded = torch.as_tensor(excl, dtype=torch.bool, device=device)
    distances.masked_fill_(excluded[:, None, :], float("inf"))
    ranks = torch.topk(
        distances, min(k, len(r)), dim=-1, largest=False
    ).values[..., -1]
    return ranks.cpu().numpy()


def _pair_inputs(device: str, batch: int = 1):
    generator = torch.Generator(device="cpu").manual_seed(55)
    q = torch.randn(batch, 225, 896, generator=generator).to(device)
    refs = torch.randn(batch, 225, 8, 896, generator=generator).to(device)
    d = torch.rand(batch, 225, 8, generator=generator).to(device)
    dt = torch.randn(batch, 225, 8, generator=generator).to(device) * 600
    mask = torch.ones(batch, 225, 8, dtype=torch.bool, device=device)
    mask[:, :, 6:] = False
    refs[:, :, 6:] = 0
    d[:, :, 6:] = 0
    dt[:, :, 6:] = 0
    return q, refs, d, dt, mask


def _pref_z_fixture():
    groups = [f"g{i:02d}" for i in range(16)]
    condition_scores = {}
    anchors = {}
    for arm_i, arm in enumerate(PREF_ARMS):
        condition_scores[arm] = {}
        anchors[arm] = {}
        for condition in ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0"):
            condition_scores[arm][condition] = {
                group: 0.40 + 0.002 * gi + 0.003 * arm_i
                for gi, group in enumerate(groups)
            }
        for gi, group in enumerate(groups):
            anchors[arm][group] = (
                0.3 + gi * 0.001 + np.linspace(-0.03, 0.03, 11)
            ).tolist()
    return condition_scores, anchors


def _pref_z_effect_fixture():
    groups = [f"g{i:02d}" for i in range(16)]
    data = {}
    for arm, mask_effect, normal_repeat in (
        ("A", 0.0, 0.0),
        ("B", 0.0, 0.0),
        ("C", -1.0, 0.1),
        ("C-shuffle", 0.1, 0.0),
    ):
        data[arm] = {condition: {} for condition in ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0")}
        for group in groups:
            data[arm]["A"][group] = 0.0
            data[arm]["F5"][group] = -mask_effect
            data[arm]["E5"][group] = normal_repeat
            data[arm]["A0"][group] = 0.0
            for condition in ("B1", "C5", "D5", "DF5", "F8"):
                data[arm][condition][group] = 0.0
    return data


def test_selection_parity_and_strict_temporal_deduplication():
    q, refs = _normalized_fixture()
    exclusion = np.array([[False, False, True, False], [True, False, False, False]])
    result = knn_grid_selection_parity(
        q, refs, exclusion, _fixture_knn_grid, device=TEST_DEVICE
    )
    assert result["status"] == "PASS_KNN_GRID_PARITY"
    assert result["max_abs_difference"] <= PAIR_PARITY_ATOL

    one = np.zeros((1, 225, 896), dtype=np.float32)
    tied_refs = np.zeros((3, 225, 896), dtype=np.float32)
    selected = select_reference_pairs(
        one,
        tied_refs,
        [240, 300, 480],
        [0],
        device=TEST_DEVICE,
    )
    assert selected.reference_indices[0, 0, :2].tolist() == [0, 2]
    assert selected.mask[0, 0].sum() == 2
    assert selected.mask[0, 0, 2:].sum() == 0
    assert selected.patch_indices[0, 0, :2].tolist() == [0, 0]

    empty = select_reference_pairs(
        one, tied_refs, [0, 60, 120], [0], device=TEST_DEVICE
    )
    assert not empty.mask.any()


def test_cached_indices_gather_and_cpu_cuda_selection_match():
    q, refs = _normalized_fixture(seed=24)
    starts = np.array([240, 480, 720, 960], dtype=np.int64)
    qstarts = np.array([0, 60], dtype=np.int64)
    cpu = select_reference_pairs(q, refs, starts, qstarts, device="cpu")
    gathered = gather_selected_reference_tokens(cpu, refs)
    assert gathered.shape == (2, 225, 8, 896)
    gathered_fp16 = gather_selected_reference_tokens(
        cpu, refs.astype(np.float16)
    )
    assert np.array_equal(
        gathered_fp16,
        gathered.astype(np.float16).astype(np.float32),
    )
    packed = pack_selection_cache(cpu)
    assert set(packed) == {"reference_index", "argmax_patch_index", "distance"}
    restored = unpack_selection_cache(packed, starts, qstarts)
    assert np.array_equal(restored.mask, cpu.mask)
    assert np.array_equal(restored.reference_indices, cpu.reference_indices)
    assert np.array_equal(restored.patch_indices, cpu.patch_indices)
    assert np.allclose(restored.delta_t, cpu.delta_t)
    corrupt = {key: value.copy() for key, value in packed.items()}
    corrupt["argmax_patch_index"][~cpu.mask] = np.uint8(0)
    with pytest.raises(ValueError):
        unpack_selection_cache(corrupt, starts, qstarts)

    if TEST_DEVICE == "cuda" and torch.cuda.is_available():
        gpu = select_reference_pairs(q, refs, starts, qstarts, device="cuda")
        assert np.allclose(gpu.distances, cpu.distances, atol=PAIR_PARITY_ATOL, rtol=0)
        assert np.array_equal(gpu.reference_indices, cpu.reference_indices)
        assert np.array_equal(gpu.patch_indices, cpu.patch_indices)


def test_natural_and_pref_shuffle_contracts_and_diagnostics():
    permutation, receipt = natural_shuffle_permutation([True] * 20, 9)
    assert receipt["status"] == "WITHIN_SEQUENCE_DERANGEMENT"
    assert np.all(permutation != np.arange(20))
    assert np.all(np.abs(permutation - np.arange(20)) >= 4)
    small, small_receipt = natural_shuffle_permutation([True] * 7, 9)
    assert np.array_equal(small, np.arange(7))
    assert small_receipt["status"] == "CROSS_SEQUENCE_FALLBACK"
    assert cross_sequence_source_indices(7, 11).tolist() == [0, 1, 3, 4, 6, 7, 9]
    assert descriptive_label_agreement([1, 0, 2], [0, 0, 1]) == pytest.approx(1.0)

    q, refs = _normalized_fixture(seed=25)
    selection = select_reference_pairs(
        q, refs, [240, 480, 720, 960], [0, 60], device=TEST_DEVICE
    )
    shuffled, report = shuffle_selection_blocks(
        selection, [1, 0], [0, 60]
    )
    assert report["valid_entries_after"] <= report["valid_entries_before"]
    assert np.all(
        np.abs(
            shuffled.reference_starts[shuffled.mask]
            - np.repeat(np.array([0, 60])[:, None, None], 225, axis=1).repeat(8, axis=2)[shuffled.mask]
        ) >= 240
    )
    diagnostics = shuffle_marginal_diagnostics(selection, shuffled, q, refs)
    assert diagnostics["post_overlap_masking"] is True
    assert set(diagnostics["marginals"]) == {
        "distance",
        "delta_t_points",
        "mask",
        "cos_q_r",
    }

    transferred, transfer_report = transfer_selection_block(
        selection, 0, 600
    )
    assert transfer_report["masked_entries"] >= 0
    assert transferred.n_queries == 1
    sources = pref_shuffle_sources([0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21])
    assert len(sources["query_sources"]) == 11
    assert sources["anchor_sources"][21] == 0
    common_slots = np.array([0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21])
    empty_selection = PairSelection(
        np.full((len(common_slots), 225, 8), -1, dtype=np.int32),
        np.full((len(common_slots), 225, 8), -1, dtype=np.int64),
        np.full((len(common_slots), 225, 8), -1, dtype=np.int16),
        np.zeros((len(common_slots), 225, 8), dtype=np.float32),
        np.zeros((len(common_slots), 225, 8), dtype=np.float32),
        np.zeros((len(common_slots), 225, 8), dtype=bool),
    )
    pref_interventions = build_pref_shuffle_interventions(
        empty_selection, common_slots * 60
    )
    assert len(pref_interventions["query_selection_by_anchor"]) == 11
    assert len(pref_interventions["anchor_selection_by_anchor"]) == 11
    assert pref_interventions["source_receipt"]["anchor_sources"][0] == 2


def test_optional_real_knn_grid_parity_on_configured_host(
    monkeypatch, tmp_path
):
    lab_path = os.environ.get("S6_W2R_KNN_GRID_PATH")
    if not lab_path:
        pytest.skip("S6_W2R_KNN_GRID_PATH is not configured")
    path = Path(lab_path)
    assert path.is_file()
    monkeypatch.setenv("S4LAB_SP", str(tmp_path / "s4lab_sp"))
    monkeypatch.setenv("S4LAB_DEVICE", "cpu")
    spec = importlib.util.spec_from_file_location("w2r_lab_parity", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DEVICE = TEST_DEVICE
    q, refs = _normalized_fixture(seed=31)
    excluded = np.array([[False, True, False, False], [True, False, False, False]])
    result = knn_grid_selection_parity(
        q, refs, excluded, module.knn_grid, device=TEST_DEVICE
    )
    assert result["status"] == "PASS_KNN_GRID_PARITY"


def test_uniform_model_capacity_pathway_and_query_only_invariance():
    models = [create_w2r_model(arm).eval() for arm in ARM_NAMES]
    counts = {count_parameters(model) for model in models}
    assert len(counts) == 1
    device = TEST_DEVICE
    q, _, _, _, _ = _pair_inputs(device)
    e1 = torch.randn(1, 15, E_DIM, device=device)
    e2 = torch.randn_like(e1)
    p1 = torch.randn(1, 15, 128, device=device)
    p2 = torch.randn_like(p1)
    a = create_w2r_model("A").to(device).eval()
    with torch.no_grad():
        output1 = a(q, e1, p1)
        output2 = a(q, e2, p2)
        output_with_nan_aux = a(
            q,
            torch.full_like(e1, float("nan")),
            torch.full_like(p1, float("nan")),
        )
        output_without_aux = a(q)
    assert torch.equal(output1, output2)
    assert torch.equal(output1, output_with_nan_aux)
    assert torch.equal(output1, output_without_aux)
    assert output1.shape == (1, 240)

    model = create_w2r_model("B").to(device).eval()
    captured = {}
    h1 = model.rr_projection.register_forward_pre_hook(
        lambda _module, args: captured.setdefault("e", args[0].detach().clone())
    )
    h2 = model.pair_projection.register_forward_pre_hook(
        lambda _module, args: captured.setdefault("p", args[0].detach().clone())
    )
    with torch.no_grad():
        model(q, e1, p1)
        b_output = model(
            q,
            e1,
            torch.full_like(p1, float("nan")),
        )
    h1.remove()
    h2.remove()
    assert torch.equal(captured["e"], e1)
    assert torch.count_nonzero(captured["p"]) == 0
    assert torch.isfinite(b_output).all()
    with pytest.raises(ValueError):
        model(q, pair_columns=p1)
    with pytest.raises(ValueError):
        create_w2r_model("C").to(device)(q, e1)


def test_all_arm_paths_and_scalar_pair_content_ablation():
    device = TEST_DEVICE
    q, refs, d, dt, mask = _pair_inputs(device)
    refs_changed = torch.randn_like(refs)
    refs_changed[~mask] = 0
    scalar = create_w2r_model("C-scalar").to(device).eval()
    with torch.no_grad():
        scalar_one, _ = scalar.encode_pair(q, refs, d, dt, mask)
        scalar_two, _ = scalar.encode_pair(q, refs_changed, d, dt, mask)
    assert torch.equal(scalar_one, scalar_two)

    e = torch.zeros(1, 15, E_DIM, device=device)
    p = torch.zeros(1, 15, 128, device=device)
    for arm in ARM_NAMES:
        model = create_w2r_model(arm).to(device).eval()
        with torch.no_grad():
            output = model(q, e, p)
        assert output.shape == (1, 240)
        assert torch.isfinite(output).all()


def test_real_shape_pair_encoder_forward_and_gradient_health():
    q, refs, d, dt, mask = _pair_inputs(TEST_DEVICE)
    model = create_w2r_model("C").to(TEST_DEVICE).train()
    e = torch.randn(1, 15, E_DIM, device=TEST_DEVICE)
    pair, weights = model.encode_pair(q, refs, d, dt, mask)
    logits = model(q, e, pair)
    loss = logits.square().mean()
    loss.backward()
    assert logits.shape == (1, 240)
    assert pair.shape == (1, 15, 128)
    assert weights.shape == (1, 225, 8)
    assert torch.isfinite(logits).all() and torch.isfinite(pair).all()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    assert all(torch.linalg.vector_norm(grad) > 0 for grad in gradients)


def test_pref_geometry_and_real_fold_inventory():
    bounds = pref_geometry_bounds()
    assert bounds["conditions"]["C5"]["copy_positions_retained_max_geometry"] == 5
    assert bounds["conditions"]["F5"]["copy_positions_retained_max_geometry"] == 2
    assert bounds["conditions"]["F5"]["copy_slot_count"] == len(PREF_COPY_SLOTS["F5"])
    assert bounds["conditions"]["F5"]["pair_block_valid_count_min_geometry"] == 4
    p5 = HERE.parents[2] / "stage5" / "agents" / "S5_P5" / "results_final" / "artifacts"
    import pandas as pd

    pref = pd.read_csv(p5 / "p_ref_group_shape_arm_scores_scales.csv")
    pref = pref[
        pref.method.eq("APP")
        & pref.arm.eq("A")
        & pref["shape"].eq("spike")
        & pref.copy_mode.eq("perturbed")
    ]
    pool = pd.read_csv(p5 / "sequence_group_fold.csv")
    receipt = validate_pref_fold_membership(pref, pool)
    assert receipt["status"] == "PASS_PREF_FOLD_MEMBERSHIP"
    assert receipt["group_count"] == 16
    assert all(row["training_fold_excludes_group"] for row in receipt["groups"])
    cost = estimate_w2r_cost(pool, total_windows=100_000)
    assert cost["model_fits"] == 90
    assert cost["optimizer_steps_total"] == 274_320


def test_exact_pref_selection_count_requires_all_condition_selections():
    q = np.zeros((1, 225, 896), dtype=np.float32)
    refs = np.repeat(q[:1], len(PREF_REFERENCE_STARTS), axis=0)
    selections = {
        condition: select_reference_pairs(
            q[:1],
            refs,
            PREF_REFERENCE_STARTS,
            [1500],
            device=TEST_DEVICE,
        )
        for condition in PREF_COPY_SLOTS
    }
    counts = pref_selection_counts(selections)
    assert counts["F5"]["mean_copy_positions_per_patch_block"] == pytest.approx(2.0)
    assert counts["F5"]["mean_masked_slots_per_patch_block"] == pytest.approx(2.0)
    assert counts["F5"]["k_references"] == 8
    assert counts["F5"]["available_copy_slot_count"] == 5
    assert counts["F5"]["deduplicated_selected_copy_slot_count"] == 2
    assert counts["F5"]["deduplicated_copy_slot_support_fraction"] == pytest.approx(0.4)
    assert counts["F5"]["mean_deduplicated_copy_slots_per_query"] == pytest.approx(2.0)
    assert counts["A"]["deduplicated_selected_copy_slot_count"] == 0
    assert counts["A"]["deduplicated_copy_slot_support_fraction"] is None
    assert counts["C5"]["max_copy_positions"] <= 5
    aggregated = select_reference_pairs(
        np.repeat(q, 2, axis=0),
        refs,
        PREF_REFERENCE_STARTS,
        [1500, 1500],
        device=TEST_DEVICE,
    )
    aggregated_counts = pref_selection_counts(
        {condition: aggregated for condition in PREF_COPY_SLOTS}
    )
    assert aggregated_counts["F5"]["query_count"] == 2
    with pytest.raises(ValueError):
        pref_selection_counts({"A": selections["A"]})
    empty = PairSelection(
        np.full((1, 225, 8), -1, dtype=np.int32),
        np.full((1, 225, 8), -1, dtype=np.int64),
        np.full((1, 225, 8), -1, dtype=np.int16),
        np.zeros((1, 225, 8), dtype=np.float32),
        np.zeros((1, 225, 8), dtype=np.float32),
        np.zeros((1, 225, 8), dtype=bool),
    )
    empty_count = pref_selection_counts(
        {"A": empty},
        condition_copy_slots={"A": ()},
        allow_empty_patch=True,
        allow_empty_query=True,
    )
    assert empty_count["A"]["mean_masked_slots_per_patch_block"] == 8.0


def test_common_group_receipt_fails_closed_on_arm_specific_valid_sets():
    receipt = _common_group_set_receipt(
        {"C": {"g1": 0.1, "g2": 0.2}, "B": {"g1": 0.3, "g2": 0.4}},
        name="test",
        expected_count=2,
    )
    assert receipt["status"] == "PASS_COMMON_VALID_GROUP_SET"
    assert receipt["n_groups"] == 2
    with pytest.raises(ValueError, match="common valid group set"):
        _common_group_set_receipt(
            {"C": {"g1": 0.1}, "B": {"g1": 0.2, "g2": 0.3}},
            name="test",
        )


def test_pref_effective_support_requires_deduplicated_k8_counts(tmp_path):
    def count_row():
        return {
            "k_references": 8,
            "available_copy_slot_count": 2,
            "deduplicated_selected_copy_slot_count": 1,
            "deduplicated_selected_copy_slots": [480],
            "deduplicated_copy_slot_support_fraction": 0.5,
            "mean_deduplicated_copy_slots_per_query": 1.0,
        }

    counts = {
        "status": "PASS_PREF_SELECTION_COUNTS_CACHE_ONLY",
        "encoder_invocations": 0,
        "label_or_metric_reads": False,
        "perturbed_copy_mode": {"F5": count_row()},
        "exact_copy_mode_supplement": {"F5": count_row()},
        "p_ref_c_shuffle": {
            "query_selection_counts": {"F5": count_row()},
            "a_condition_cyclic_anchor_selection_counts": count_row(),
            "post_masking_diagnostics_by_group": {"g1": {}},
            "a_condition_anchor_diagnostics_by_group": {"g1": {}},
        },
    }
    path = tmp_path / "selection_counts.json"
    path.write_text(json.dumps(counts))
    receipt = _summarize_pref_effective_support(path)
    assert receipt["deduplicated_K8_copy_support"]["perturbed_copy_mode"]["F5"][
        "deduplicated_selected_copy_slot_count"
    ] == 1

    del counts["perturbed_copy_mode"]["F5"]["k_references"]
    path.write_text(json.dumps(counts))
    with pytest.raises(ValueError, match="deduplicated K=8 copy support"):
        _summarize_pref_effective_support(path)


def test_store_hash_closure_binds_both_dtypes_and_conversion_receipt(tmp_path):
    import hashlib
    import json
    from types import SimpleNamespace

    run_root = tmp_path / "run"
    store_root = run_root / "feature_store"
    store_root.mkdir(parents=True)
    source_token = store_root / "pcw_tokens.float32"
    active_token = store_root / "pcw_tokens.float16"
    with source_token.open("wb") as stream:
        stream.truncate(225 * 896 * 4)
    with active_token.open("wb") as stream:
        stream.truncate(225 * 896 * 2)
    sequence_names = [f"seq-{index:03d}" for index in range(511)]
    per_sequence_hashes = {
        name: hashlib.sha256(f"f16-{name}".encode()).hexdigest()
        for name in sequence_names
    }
    source_per_sequence_hashes = {
        name: hashlib.sha256(f"f32-{name}".encode()).hexdigest()
        for name in sequence_names
    }
    raw_hashes = {
        name: hashlib.sha256(f"raw-{name}".encode()).hexdigest()
        for name in sequence_names
    }
    sequence_rows = [
        {
            "sequence": name,
            "group": f"group-{index}",
            "fold": index % 5 + 1,
            "windows": 1,
            "token_sha256": raw_hashes[name],
        }
        for index, name in enumerate(sequence_names)
    ]
    sequence_index_rows = {
        name: {
            "group": f"group-{index}",
            "fold": index % 5 + 1,
            "window_count": 1,
        }
        for index, name in enumerate(sequence_names)
    }
    source_index_path = store_root / "index.float32.json"
    source_receipt_path = run_root / "feature_store_receipt.float32.json"
    source_index = {
        "status": "PASS_FLOAT32_MEMMAP_STORE",
        "format": "S6_W2R_PCW_TOKEN_MEMMAP_V1",
        "token_dtype": "float32",
        "sequence_count": 511,
        "total_windows": 1,
        "sequences": sequence_index_rows,
    }
    source_receipt = {
        "status": source_index["status"],
        "root": str(store_root.resolve()),
        "sequence_count": 511,
        "total_windows": 1,
        "token_hash_receipts": raw_hashes,
        "sequence_receipts": sequence_rows,
    }
    source_index_path.write_text(json.dumps(source_index))
    source_receipt_path.write_text(json.dumps(source_receipt))
    source_index_sha = hashlib.sha256(source_index_path.read_bytes()).hexdigest()
    source_receipt_sha = hashlib.sha256(source_receipt_path.read_bytes()).hexdigest()
    index = {
        "status": "PASS_FLOAT16_MEMMAP_STORE",
        "format": "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1",
        "token_dtype": "float16",
        "token_file": active_token.name,
        "source_float32_token_file": source_token.name,
        "source_float32_index_sha256": source_index_sha,
        "source_float32_receipt_sha256": source_receipt_sha,
        "sequence_count": 511,
        "total_windows": 1,
        "sequences": sequence_index_rows,
        "stored_pcw_token_hash_receipts_float32": source_per_sequence_hashes,
        "stored_pcw_token_hash_receipts_float16": per_sequence_hashes,
    }
    receipt = {
        "status": index["status"],
        "token_dtype": "float16",
        "root": str(store_root.resolve()),
        "sequence_count": 511,
        "total_windows": 1,
        "source_float32_index_sha256": source_index_sha,
        "source_float32_receipt_sha256": source_receipt_sha,
        "token_file": active_token.name,
        "source_float32_token_file": source_token.name,
        "stored_pcw_token_hash_receipts_float32": source_per_sequence_hashes,
        "stored_pcw_token_hash_receipts_float16": per_sequence_hashes,
        "token_hash_receipts": raw_hashes,
        "sequence_receipts": sequence_rows,
    }
    (store_root / "index.json").write_text(json.dumps(index))
    (run_root / "feature_store_receipt.json").write_text(json.dumps(receipt))
    conversion = {
        "status": "PASS_FLOAT16_TOKEN_STORE_CONVERSION",
        "active_status": index["status"],
        "converted_token_dtype": "float16",
        "converted_token_file": str(active_token),
        "source_token_file": str(source_token),
        "sequence_count": 511,
        "total_windows": 1,
        "converted_token_file_bytes": active_token.stat().st_size,
        "source_token_file_bytes": source_token.stat().st_size,
        "converted_token_file_sha256": hashlib.sha256(b"prior f16 hash").hexdigest(),
        "source_float32_token_sha256": hashlib.sha256(b"prior f32 hash").hexdigest(),
        "index_sha256_before": source_index_sha,
        "receipt_sha256_before": source_receipt_sha,
    }
    (run_root / "feature_store_fp16_conversion.json").write_text(
        json.dumps(conversion)
    )

    result = _audit_store_provenance(SimpleNamespace(root=store_root))
    assert result["status"] == "PASS_W2R_STORE_HASH_CLOSURE"
    assert result["fit_store_binding_by_dtype"]["float32"]["token_dtype"] == "float32"
    assert result["fit_store_binding_by_dtype"]["float16"]["token_dtype"] == "float16"
    assert result["full_token_files_rehashed_during_analysis"] is False

    conversion["index_sha256_before"] = "0" * 64
    (run_root / "feature_store_fp16_conversion.json").write_text(
        json.dumps(conversion)
    )
    with pytest.raises(ValueError, match="hash chain"):
        _audit_store_provenance(SimpleNamespace(root=store_root))


def test_n1_label_only_applicability_and_replay_fail_closed():
    length = 5_000
    labels = np.zeros(length, dtype=np.uint8)
    labels[600:700] = 1
    labels[2_000:2_100] = 1
    starts = np.arange(0, length - 240 + 1, 60, dtype=np.int64)
    count = count_n1_sequence(
        labels,
        starts,
        sequence="s",
        group="g",
        stratum="MULTI",
        fold=1,
    )
    summary = summarize_n1_counts([count])
    assert summary["applicable_event_count"] == len(count.applicable_events)
    assert summary["applicable_group_count"] <= 1

    long_event_labels = np.zeros(6_000, dtype=np.uint8)
    long_event_labels[1_000:2_500] = 1
    long_event_labels[4_000:4_300] = 1
    long_starts = np.arange(0, 6_000 - 240 + 1, 60, dtype=np.int64)
    long_count = count_n1_sequence(
        long_event_labels,
        long_starts,
        sequence="long",
        group="long-g",
        stratum="MULTI",
        fold=1,
    )
    first_event = long_count.applicable_events[0]
    query_starts = long_starts[
        (long_starts < 2_500) & (long_starts + 240 > 1_000)
    ]
    legal_union = np.any(
        np.abs(long_starts[:, None] - query_starts[None, :]) >= 240, axis=1
    )
    overlaps_other_event = (
        (long_starts < 4_300) & (long_starts + 240 > 4_000)
    )
    assert first_event["eligible_event_reference_count"] == int(
        np.count_nonzero(legal_union & overlaps_other_event)
    )
    assert first_event["eligible_event_reference_count"] < int(
        np.count_nonzero(legal_union & (long_starts < 2_500) & (long_starts + 240 > 1_000))
    )

    q, refs = _normalized_fixture(seed=71)
    selection = select_reference_pairs(q[:1], refs, [240, 480, 720, 960], [0])
    labels2 = np.zeros(1_500, dtype=np.uint8)
    labels2[300:360] = 1
    labels2[900:920] = 1
    full = np.zeros(1_500, dtype=np.float32)

    def score(removed):
        output = full.copy()
        output[900:920] = (
            0.8 if set(np.asarray(removed).tolist()) == {2, 3, 4, 5} else 0.4
        )
        return output

    replay = n1_replay_event(
        labels=labels2,
        event_span=(900, 920),
        reference_starts=np.arange(22, dtype=np.int64) * 60,
        query_starts=np.arange(0, 1261, 60),
        event_reference_indices=[2, 3, 4, 5],
        random_reference_pool_indices=[0, 1, 6, 7, 8, 19, 20, 21],
        sequence_index=3,
        event_index=1,
        score_with_removed_references=score,
        full_scores=full,
        covering_selection=selection,
    )
    assert replay["pcw_state_reestimated"] is False
    assert replay["N1"] == pytest.approx(0.4)
    agg = aggregate_n1_by_group([{"group": "g1", "N1": replay["N1"]}])
    assert agg["status"] == "COUNTS_ONLY_LT_8_GROUPS"
    with pytest.raises(ValueError):
        count_n1_sequence([0, 1, 2], [0], sequence="bad", group="g", stratum="UCR", fold=1)


def test_z_scales_r1_to_r4_decisions_and_nan_rejection():
    scores, anchors = _pref_z_fixture()
    calibrated = calculate_pref_z(scores, anchors)
    assert calibrated["anchor_count"] == 11
    assert calibrated["seed_average_before_s"] is True
    assert calibrated["epsilon_m_by_arm"]["C"] > 0
    assert set(calibrated["primary"]) == set(PREF_ARMS)

    groups = [f"g{i:03d}" for i in range(381)]
    values = {group: 0.5 for group in groups}
    shuffle = {group: 0.4 for group in groups}
    per_seed_c = {seed: values for seed in (20261208, 20261209, 20261210)}
    per_seed_shuffle = {seed: shuffle for seed in per_seed_c}
    r1 = evaluate_r1(values, shuffle, per_seed_c, per_seed_shuffle)
    assert r1["passed"]
    with pytest.raises(ValueError):
        evaluate_r1(
            {key: values[key] for key in list(values)[:-1]},
            {key: shuffle[key] for key in list(shuffle)[:-1]},
            per_seed_c,
            per_seed_shuffle,
        )

    z = _pref_z_effect_fixture()
    zfixed = _pref_z_effect_fixture()
    per_seed_z = {seed: z for seed in (20261208, 20261209, 20261210)}
    r2 = evaluate_r2(z, zfixed, per_seed_primary_z=per_seed_z)
    assert r2["passed"]
    r3 = evaluate_r3(values, values, z, zfixed)
    assert r3["passed"]
    r4 = evaluate_r4(z, zfixed)
    assert r4["passed"]
    assert decide_w2r(r1, r2, r3, r4)["outcome"] == "W2R_CONTENT_SUPPORTED"

    with pytest.raises(ValueError):
        group_bootstrap({})
    with pytest.raises(ValueError):
        group_bootstrap({"g": float("nan")})
    with pytest.raises(ValueError):
        decide_w2r({"passed": None}, r2, r3, r4)


def test_fold_scaler_sampling_targets_and_fixed_budget_secondary():
    rng = np.random.default_rng(2)
    first = rng.normal(size=(3, 15, 42)).astype(np.float32)
    second = rng.normal(loc=3, size=(2, 15, 42)).astype(np.float32)
    scaler = W2RFoldStandardizer().fit(
        [first, second],
        [np.array([True, True, False]), np.array([True, True])],
        ["g1", "g2"],
    )
    transformed = scaler.transform(first, np.array([True, True, False]))
    assert np.isfinite(transformed).all()
    assert scaler.state_dict()["weighting"] == "equal total mass per training source group"
    groups = {"g1": [("s1", i) for i in range(3)], "g2": [("s2", i) for i in range(5)]}
    samples, weights = sample_group_epoch(groups, np.random.default_rng(5))
    assert len(samples) == 512
    assert weights.sum() == pytest.approx(1.0)
    assert np.allclose(column_targets(np.ones((2, 240), dtype=np.float32)), 1.0)
    batches = group_epoch_batches(
        groups,
        np.random.default_rng(5),
        lambda batch, weight: {"samples": batch, "weights": weight},
    )
    assert len(batches) == 2
    assert [len(row["weights"]) for row in batches] == [256, 256]

    labels = np.zeros(1_000, dtype=np.uint8)
    labels[500:540] = 1
    scores = np.linspace(0, 1, len(labels), dtype=np.float64)
    starts = np.arange(0, 761, 60)
    recall = nms_event_recall(scores, labels, starts)
    assert recall["events"] == 1
    assert recall["candidate_budget"] == max(1, int(np.ceil(0.01 * len(starts))))


def test_data_feature_shapes_column_targets_stitching_and_seed_average():
    rr = np.zeros((2, 15, 40), dtype=np.float32)
    k3 = np.ones((2, 225), dtype=np.float32)
    x30 = np.full((2, 225), 2.0, dtype=np.float32)
    e = assemble_e_features(rr, k3, x30)
    assert e.shape == (2, 15, 42)
    assert np.all(e[..., -2] == 1) and np.all(e[..., -1] == 2)
    assert reference_pool_indices(401).shape == (400,)
    assert np.array_equal(
        window_column_targets(np.ones(480, dtype=np.uint8), [0, 240]),
        np.ones((2, 15), dtype=np.float32),
    )
    windows = np.stack(
        (
            np.full(240, 0.2, dtype=np.float32),
            np.full(240, 0.8, dtype=np.float32),
        )
    )
    stitched = stitch_window_probabilities(windows, [0, 120], 360)
    assert stitched[0] == pytest.approx(0.2)
    assert stitched[120] == pytest.approx(0.5)
    assert stitched[359] == pytest.approx(0.8)
    seed_scores = [
        {"point_probabilities": np.full(5, value, dtype=np.float32)}
        for value in (0.2, 0.4, 0.6)
    ]
    averaged = average_seed_probabilities(seed_scores)
    assert averaged["point_probabilities"].mean() == pytest.approx(0.4)
    assert averaged["average_before_metric"] is True


def test_fold_batch_source_supports_correct_natural_and_cross_sequence_pairs():
    starts = np.array([0, 60], dtype=np.int32)
    ref_starts = np.array([240, 480, 720, 960], dtype=np.int32)
    features = {}
    for name in ("s1", "s2"):
        query = np.zeros((2, 225, 896), dtype=np.float32)
        reference = np.zeros((4, 225, 896), dtype=np.float32)
        selection = select_reference_pairs(
            query, reference, ref_starts, starts, device="cpu"
        )
        features[name] = W2RSequenceFeatures(
            sequence=name,
            starts=starts,
            query_tokens=query,
            reference_tokens=reference,
            reference_starts=ref_starts,
            selection=selection,
            e_features=np.zeros((2, 15, 42), dtype=np.float32),
            valid_windows=np.ones(2, dtype=bool),
            pcw_state=(
                np.zeros((1, 225, 896), dtype=np.float64),
                np.zeros(896, dtype=np.float64),
                np.eye(896, dtype=np.float64),
            ),
        )
    donors = cyclic_sequence_donors(list(features))
    assert donors == {"s1": "s2", "s2": "s1"}
    with pytest.raises(ValueError):
        build_selection_interventions(
            features, "C-shuffle", donor_by_sequence=donors
        )
    natural, banks, receipts = build_selection_interventions(
        features,
        "C-shuffle",
        # Training uses the frozen global P5 index, so other-fold entries
        # must be ignored when building this fold's intervention.
        sequence_indices={"s1": 0, "s2": 1, "other-fold-sequence": 510},
        donor_by_sequence=donors,
    )
    assert receipts["s1"]["status"] == "CROSS_SEQUENCE_FALLBACK"
    assert receipts["s1"]["fallback_to"] == "C-xshuffle"
    assert banks["s1"] is features["s2"].reference_tokens
    assert natural["s1"].n_queries == 2

    source_kwargs = {
        "feature_by_sequence": features,
        "labels_by_sequence": {
            "s1": np.zeros(480, dtype=np.uint8),
            "s2": np.zeros(480, dtype=np.uint8),
        },
        "group_by_sequence": {"s1": "g1", "s2": "g2"},
        "arm": "C-xshuffle",
        "donor_by_sequence": donors,
    }
    with pytest.raises(ValueError):
        W2RBatchSource(**source_kwargs)
    source_scaler = W2RFoldStandardizer().fit(
        [features["s1"].e_features, features["s2"].e_features],
        [features["s1"].valid_windows, features["s2"].valid_windows],
        ["g1", "g2"],
    )
    source = W2RBatchSource(
        **source_kwargs,
        standardizer=source_scaler,
    )
    batch = source._build_batch(
        [("s1", 0), ("s2", 1)], np.array([0.5, 0.5], dtype=np.float32)
    )
    assert batch["query_tokens"].shape == (2, 225, 896)
    assert batch["reference_candidate_tokens"].ndim == 2
    assert batch["reference_candidate_tokens"].shape[1] == 896
    assert batch["reference_candidate_indices"].shape == (2, 225, 8)
    assert batch["targets"].shape == (2, 15)
    moved_batch = _move_batch(batch, torch.device("cpu"), need_pairs=True)
    for batch_index, (sequence, query_index) in enumerate(
        (("s1", 0), ("s2", 1))
    ):
        expected = gather_selected_reference_tokens(
            slice_pair_selection(natural[sequence], [query_index]),
            banks[sequence],
            features[donors[sequence]].reference_window_indices,
        )[0]
        assert np.array_equal(
            moved_batch["reference_tokens"][batch_index].numpy(), expected
        )
    epoch_factory = source.batches_for_seed(20261208)
    assert len(epoch_factory(0)) == 2

    pos_weight = group_equal_positive_weight(
        {"s1": [1, 0], "s2": [0, 0], "s3": [1, 1]},
        {"s1": "g1", "s2": "g1", "s3": "g2"},
    )
    # Mean sequence prevalence is .25 for g1 and 1 for g2.
    assert pos_weight == pytest.approx(0.6)


def test_float32_disk_store_and_batch_reads_from_memmap(tmp_path):
    rng = np.random.default_rng(12062026)
    starts = np.arange(8, dtype=np.int32) * 60
    query_tokens = rng.normal(size=(8, 225, 896)).astype(np.float32)
    query_tokens /= np.maximum(
        np.linalg.norm(query_tokens, axis=-1, keepdims=True), 1e-12
    )
    ref_indices = reference_pool_indices(len(starts))
    reference_tokens = query_tokens[ref_indices].copy()
    reference_starts = starts[ref_indices].copy()

    shape = (8, 225, 8)
    ref_index = np.full(shape, -1, dtype=np.int32)
    patch_index = np.full(shape, -1, dtype=np.int16)
    distances = np.zeros(shape, dtype=np.float32)
    delta_t = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    for qi, qstart in enumerate(starts):
        legal = np.flatnonzero(np.abs(reference_starts - qstart) >= 240)
        for patch in range(225):
            count = min(8, len(legal))
            chosen = legal[:count]
            ref_index[qi, patch, :count] = chosen
            patch_index[qi, patch, :count] = 0
            distances[qi, patch, :count] = 0.1
            delta_t[qi, patch, :count] = reference_starts[chosen] - qstart
            mask[qi, patch, :count] = True
    selected_starts = np.where(
        mask, reference_starts[np.maximum(ref_index, 0)], -1
    ).astype(np.int64)
    selection = PairSelection(
        ref_index,
        selected_starts,
        patch_index,
        distances,
        delta_t,
        mask,
    )
    feature = W2RSequenceFeatures(
        sequence="synthetic_train",
        starts=starts,
        query_tokens=query_tokens,
        reference_tokens=reference_tokens,
        reference_starts=reference_starts,
        selection=selection,
        e_features=rng.normal(size=(8, 15, 42)).astype(np.float32),
        valid_windows=np.ones(8, dtype=bool),
        pcw_state=(
            np.zeros((1, 225, 896), dtype=np.float64),
            np.zeros(896, dtype=np.float64),
            np.eye(896, dtype=np.float64),
        ),
    )
    root = tmp_path / "w2r-f32-store"
    receipt = DiskBackedW2RStore.build(
        root,
        [(feature, "synthetic-group", 1)],
        total_windows=8,
        expected_sequences=1,
        disk_reserve_fraction=0,
    )
    assert receipt["status"] == "PASS_FLOAT32_MEMMAP_STORE"
    store = DiskBackedW2RStore(root)
    loaded = store.load_sequence("synthetic_train")
    assert isinstance(loaded.query_tokens, np.memmap)
    assert loaded.query_tokens.dtype == np.float32
    assert len(loaded.pcw_state) == 3
    assert all(value.dtype == np.float64 for value in loaded.pcw_state)
    assert loaded.reference_window_indices.tolist() == ref_indices.tolist()
    pair_batch = selected_pair_batch(loaded, [0])
    assert pair_batch["query_tokens"].dtype == np.float32
    assert pair_batch["reference_tokens"].shape == (1, 225, 8, 896)
    assert np.array_equal(pair_batch["query_tokens"][0], query_tokens[0])
    expected_refs = gather_selected_reference_tokens(selection, reference_tokens)[0]
    assert np.array_equal(pair_batch["reference_tokens"][0], expected_refs)
    scaler = W2RFoldStandardizer().fit(
        [loaded.e_features], [loaded.valid_windows], ["synthetic-group"]
    )
    source = W2RBatchSource(
        {"synthetic_train": loaded},
        {"synthetic_train": np.zeros(660, dtype=np.uint8)},
        {"synthetic_train": "synthetic-group"},
        "C",
        standardizer=scaler,
    )
    train_batch = source._build_batch(
        [("synthetic_train", 0)], np.asarray([1.0], dtype=np.float32)
    )
    assert train_batch["query_tokens"].shape == (1, 225, 896)
    moved_train_batch = _move_batch(
        train_batch, torch.device("cpu"), need_pairs=True
    )
    assert np.array_equal(
        moved_train_batch["reference_tokens"][0].numpy(), expected_refs
    )
    optimized_source = W2RBatchSource(
        {"synthetic_train": loaded},
        {"synthetic_train": np.zeros(660, dtype=np.uint8)},
        {"synthetic_train": "synthetic-group"},
        "C",
        standardizer=scaler,
        token_bank=store.maps["tokens"],
        token_window_offsets={
            "synthetic_train": int(
                store.records["synthetic_train"]["window_offset"]
            )
        },
    )
    optimized_batch = optimized_source._build_batch(
        [("synthetic_train", 0)], np.asarray([1.0], dtype=np.float32)
    )
    moved_optimized_batch = _move_batch(
        optimized_batch, torch.device("cpu"), need_pairs=True
    )
    assert optimized_batch["_pair_io_mode"] == (
        "global-sorted-deduplicated-memmap"
    )
    assert optimized_batch["_pair_unique_file_row_count"] <= (
        optimized_batch["_pair_selected_row_count"]
    )
    assert np.array_equal(
        moved_optimized_batch["reference_tokens"][0].numpy(), expected_refs
    )
    fold_index = json.loads((root / "folds/fold_1.json").read_text())
    assert fold_index["heldout_sequences"] == ["synthetic_train"]
    assert fold_index["training_sequences"] == []
    resumed = DiskBackedW2RStore.build(
        root,
        [(feature, "synthetic-group", 1)],
        total_windows=8,
        expected_sequences=1,
        disk_reserve_fraction=0,
        resume_existing=True,
    )
    assert resumed["status"] == "PASS_FLOAT32_MEMMAP_STORE"
    assert DiskBackedW2RStore(root).index["sequence_count"] == 1

    fp16_path = root / "pcw_tokens.float16"
    fp16_tokens = np.memmap(
        fp16_path,
        dtype=np.float16,
        mode="w+",
        shape=(len(query_tokens), 225, 896),
    )
    fp16_tokens[:] = query_tokens.astype(np.float16)
    fp16_tokens.flush()
    del fp16_tokens
    index_path = root / "index.json"
    index = json.loads(index_path.read_text())
    index.update(
        {
            "format": "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1",
            "status": "PASS_FLOAT16_MEMMAP_STORE",
            "token_dtype": "float16",
            "token_file": fp16_path.name,
        }
    )
    index_path.write_text(json.dumps(index))
    fp16_store = DiskBackedW2RStore(root)
    fp16_loaded = fp16_store.load_sequence("synthetic_train")
    assert fp16_loaded.query_tokens.dtype == np.float16
    fp16_batch = selected_pair_batch(fp16_loaded, [0])
    assert fp16_batch["query_tokens"].dtype == np.float32
    assert np.array_equal(
        fp16_batch["query_tokens"][0],
        query_tokens[0].astype(np.float16).astype(np.float32),
    )
    expected_fp16_refs = gather_selected_reference_tokens(
        selection, query_tokens.astype(np.float16), ref_indices
    )[0]
    packed_fp16, packed_indices = pack_selected_reference_candidates(
        selection, query_tokens.astype(np.float16), ref_indices
    )
    unpacked_fp16 = packed_fp16[packed_indices[0]].astype(np.float32)
    unpacked_fp16[~selection.mask[0]] = 0.0
    assert packed_fp16.dtype == np.float16
    assert np.array_equal(unpacked_fp16, expected_fp16_refs)
    assert np.array_equal(
        fp16_batch["reference_tokens"][0],
        expected_fp16_refs,
    )
    fp16_source = W2RBatchSource(
        {"synthetic_train": fp16_loaded},
        {"synthetic_train": np.zeros(660, dtype=np.uint8)},
        {"synthetic_train": "synthetic-group"},
        "C",
        standardizer=scaler,
    )
    fp16_train_batch = fp16_source._build_batch(
        [("synthetic_train", 0)], np.asarray([1.0], dtype=np.float32)
    )
    moved_fp16_train_batch = _move_batch(
        fp16_train_batch, torch.device("cpu"), need_pairs=True
    )
    assert fp16_train_batch["reference_candidate_tokens"].dtype == np.float16
    assert np.array_equal(
        moved_fp16_train_batch["reference_tokens"][0].numpy(), expected_fp16_refs
    )
    optimized_fp16_source = W2RBatchSource(
        {"synthetic_train": fp16_loaded},
        {"synthetic_train": np.zeros(660, dtype=np.uint8)},
        {"synthetic_train": "synthetic-group"},
        "C",
        standardizer=scaler,
        token_bank=fp16_store.maps["tokens"],
        token_window_offsets={
            "synthetic_train": int(
                fp16_store.records["synthetic_train"]["window_offset"]
            )
        },
    )
    optimized_fp16_batch = optimized_fp16_source._build_batch(
        [("synthetic_train", 0)], np.asarray([1.0], dtype=np.float32)
    )
    moved_optimized_fp16 = _move_batch(
        optimized_fp16_batch, torch.device("cpu"), need_pairs=True
    )
    assert np.array_equal(
        moved_optimized_fp16["reference_tokens"][0].numpy(), expected_fp16_refs
    )


def test_n1_zero_applicable_events_is_counts_only():
    assert aggregate_n1_by_group([]) == {
        "status": "COUNTS_ONLY_LT_8_GROUPS",
        "applicable_events": 0,
        "applicable_groups": 0,
        "group_means": {},
    }


def test_pcw_x30_baseline_accepts_nonfinite_invalid_windows(tmp_path):
    path = tmp_path / "sequence.npz"
    grid = np.ones((2, 225), dtype=np.float32)
    grid[1] = np.nan
    np.savez(path, PCW_x30=grid)

    class Readout:
        @staticmethod
        def readout(grid, starts, length, window):
            assert window == 240
            assert np.isnan(grid[1]).all()
            return np.zeros(length, dtype=np.float64)

    score = _read_pcw_x30_score(
        path,
        starts=np.asarray([0, 60], dtype=np.int64),
        valid_windows=np.asarray([True, False]),
        length=300,
        lab=Readout(),
    )
    assert score.shape == (300,)
    assert np.isfinite(score).all()


def test_free_g_available_parser_uses_available_column(monkeypatch):
    class Result:
        stdout = (
            "               total        used        free      shared  buff/cache   available\n"
            "Mem:             121          16          92           0          12         105\n"
            "Swap:             15          11           4\n"
        )

    monkeypatch.setattr(w2r_resources.subprocess, "run", lambda *args, **kwargs: Result())
    assert w2r_resources.free_available_gib() == 105


def test_w2r_slot_reservation_is_visible_to_shared_fraction_gate(
    tmp_path, monkeypatch
):
    central_ledger = tmp_path / "stage4_ledger.jsonl"
    monkeypatch.setattr(w2r_resources, "_gpu_pids", lambda: set())
    monkeypatch.setattr(w2r_resources, "_pid_is_running", lambda pid: True)
    monkeypatch.setattr(w2r_resources, "free_available_gib", lambda: 100)

    lock_dir, reservation = w2r_resources.acquire_shared_gpu_slot(
        central_ledger,
        run_id="synthetic-run",
        requested_fraction=0.12,
        wait=False,
    )
    try:
        owner = json.loads((lock_dir / "owner.json").read_text())
        assert owner["agent"] == "S6_W2R"
        assert lock_dir.name == "gpu_slot6.lock"
        assert owner["pid"] == os.getpid()
        assert owner["memory_fraction"] == pytest.approx(0.12)
        assert reservation["total_fraction"] == 0.0

        snapshot = w2r_resources.gpu_resource_snapshot(central_ledger)
        assert snapshot["active_pids"] == [os.getpid()]
        assert snapshot["total_fraction"] == pytest.approx(0.12)
        assert snapshot["fractions_by_pid"][str(os.getpid())]["source"] == (
            "slot-owner:S6_W2R"
        )
    finally:
        w2r_resources.release_shared_gpu_slot(lock_dir, run_id="synthetic-run")
    assert not lock_dir.exists()


def test_shared_fraction_snapshot_reads_e1_owner_json_in_slots_six_to_nine(
    tmp_path, monkeypatch
):
    ledger = tmp_path / "stage4_ledger.jsonl"
    lock = tmp_path / "gpu_slot7.lock"
    lock.mkdir()
    (lock / "owner.json").write_text(
        json.dumps(
            {
                "agent": "S6_E1",
                "host": w2r_resources.socket.gethostname(),
                "pid": 707,
                "slot": 7,
                "memory_fraction": 0.05,
            }
        )
    )
    monkeypatch.setattr(w2r_resources, "_gpu_pids", lambda: {707})
    monkeypatch.setattr(w2r_resources, "_pid_is_running", lambda pid: True)
    snapshot = w2r_resources.gpu_resource_snapshot(ledger)
    assert snapshot["active_pids"] == [707]
    assert snapshot["fractions_by_pid"]["707"]["fraction"] == pytest.approx(0.05)
    assert snapshot["fractions_by_pid"]["707"]["source"] == "slot-owner:S6_E1"


def test_w2r_resource_gates_use_new_ram_and_gpu_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(w2r_resources, "_pid_is_running", lambda pid: True)
    monkeypatch.setattr(
        w2r_resources,
        "free_available_gib",
        lambda: next(available_to_launch),
    )
    waits = []
    monkeypatch.setattr(w2r_resources.time, "sleep", waits.append)
    # A new worker waits below 6 GiB, while a running worker only waits below 4.
    available_to_launch = iter([5, 6])
    assert w2r_resources.wait_for_launch_memory(poll_seconds=0) == 6
    assert waits == [0]

    waits.clear()
    available = iter([3, 5, 6])
    monkeypatch.setattr(
        w2r_resources, "free_available_gib", lambda: next(available)
    )
    assert w2r_resources.pause_if_critical(poll_seconds=0) == 6
    assert waits == [0]

    central_ledger = tmp_path / "stage4_ledger.jsonl"
    monkeypatch.setattr(w2r_resources, "free_available_gib", lambda: 100)
    monkeypatch.setattr(w2r_resources, "_gpu_pids", lambda: {101, 102, 103})
    lock_dir, _ = w2r_resources.acquire_shared_gpu_slot(
        central_ledger,
        run_id="at-ceiling",
        requested_fraction=0.20,
        wait=False,
    )
    try:
        snapshot = w2r_resources.gpu_resource_snapshot(central_ledger)
        assert snapshot["total_fraction"] == pytest.approx(0.95)
    finally:
        w2r_resources.release_shared_gpu_slot(lock_dir, run_id="at-ceiling")

    monkeypatch.setattr(
        w2r_resources, "_gpu_pids", lambda: {101, 102, 103, 104}
    )
    with pytest.raises(RuntimeError, match="GPU_FRACTION"):
        w2r_resources.acquire_shared_gpu_slot(
            central_ledger,
            run_id="over-ceiling",
            requested_fraction=0.08,
            wait=False,
        )

