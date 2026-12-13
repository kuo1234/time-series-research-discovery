from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from alignment import (  # noqa: E402
    AlignmentConfig,
    MISALIGN_CONTROL_SEED,
    _control_center,
    build_pair_gather_plan,
    build_pair_view,
    build_pair_views,
    estimate_alignment,
)
from align_cost import estimate_arm_cost  # noqa: E402
from align_inference import predict_alignment_windows  # noqa: E402
from align_contract import (  # noqa: E402
    ALIGNMENT_ARMS,
    ARM_FEATURE_MODE,
    ARM_MATCH_MODE,
)
from raw_signal import load_raw_signal_column  # noqa: E402
from w2r_selection import (  # noqa: E402
    K_REFERENCES,
    PATCH_COUNT,
    TOKEN_DIM,
    PairSelection,
    gather_selected_reference_tokens,
)


def _unit_tokens(rng: np.random.Generator, n: int) -> np.ndarray:
    values = rng.normal(size=(n, PATCH_COUNT, TOKEN_DIM)).astype(np.float32)
    values /= np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)
    return values


def _selection(reference_starts: np.ndarray, query_start: int) -> PairSelection:
    q = 1
    refs = np.broadcast_to(
        np.arange(K_REFERENCES, dtype=np.int32)[None, None, :],
        (q, PATCH_COUNT, K_REFERENCES),
    ).copy()
    starts = np.broadcast_to(
        reference_starts.astype(np.int64)[None, None, :],
        (q, PATCH_COUNT, K_REFERENCES),
    ).copy()
    patch_ids = np.broadcast_to(
        np.arange(K_REFERENCES, dtype=np.int16)[None, None, :],
        (q, PATCH_COUNT, K_REFERENCES),
    ).copy()
    rng = np.random.default_rng(90210)
    distances = rng.uniform(0.01, 0.45, size=refs.shape).astype(np.float32)
    delta_t = (starts.astype(np.float32) - np.float32(query_start)).astype(np.float32)
    mask = np.ones(refs.shape, dtype=bool)
    result = PairSelection(refs, starts, patch_ids, distances, delta_t, mask)
    result.validate()
    return result


def _fixture(seed: int = 17):
    rng = np.random.default_rng(seed)
    query_tokens = _unit_tokens(rng, 1)
    reference_tokens = _unit_tokens(rng, K_REFERENCES)
    reference_starts = np.asarray(
        [0, 240, 480, 720, 1680, 1920, 2160, 2400], dtype=np.int64
    )
    query_start = 1200
    raw_signal = rng.normal(size=(3000, 1)).astype(np.float32)
    selection = _selection(reference_starts, query_start)
    return (
        query_tokens,
        reference_tokens,
        selection,
        np.asarray([query_start], dtype=np.int64),
        raw_signal,
    )


def test_raw_cross_correlation_recovers_known_three_column_shift():
    rng = np.random.default_rng(11)
    shared = rng.normal(size=(288, 2)).astype(np.float32)
    # query[t] == reference[t+48], hence the reference match is +3 columns.
    reference = shared[:240]
    query = shared[48:288]
    estimate = estimate_alignment(query, reference, max_lag_columns=7)
    assert estimate.shift_columns == 3
    assert estimate.lag_points == 48
    assert estimate.peak_correlation > 0.999
    assert estimate.confidence > 0.5


def test_exact_peak_ties_choose_the_most_negative_lag():
    zero_wave = np.zeros((240, 1), dtype=np.float32)
    first = estimate_alignment(zero_wave, zero_wave, max_lag_columns=7)
    second = estimate_alignment(zero_wave.copy(), zero_wave.copy(), max_lag_columns=7)
    assert first.shift_columns == -7
    assert first.lag_points == -112
    assert first == second
    assert first.confidence == 0.0


def test_three_matching_views_preserve_real_w2r_mask_and_reference_counts():
    q, refs, selection, starts, signal = _fixture()
    views = build_pair_views(
        q,
        refs,
        selection,
        starts,
        signal,
        config=AlignmentConfig(
            bandwidth=1,
            temperature=0.05,
            confidence_threshold=0.0,
        ),
    )
    for view in (views.global_argmax, views.aligned, views.misaligned):
        assert view.reference_tokens.shape == (1, 225, 8, 896)
        assert view.mask.shape == (1, 225, 8)
        assert np.array_equal(view.mask, selection.mask)
        assert np.array_equal(
            view.mask.sum(axis=-1), views.global_argmax.mask.sum(axis=-1)
        )
        assert np.isfinite(view.reference_tokens).all()
        assert np.isfinite(view.distances).all()
    assert views.aligned.match_mode == "estimated_alignment_band"
    assert views.misaligned.match_mode == "same_width_misaligned_band"
    assert views.diagnostics["bandwidth"] == 1
    assert views.diagnostics["band_candidate_count"] == 3
    assert views.diagnostics["candidate_width_fixed"] is True
    assert views.diagnostics["valid_entries"] == int(selection.mask.sum())
    assert views.diagnostics["reference_count_and_mask_multiplier"] == 1.0
    assert (
        views.diagnostics["alignment_band_overlap_comparable_entries"]
        == int(selection.mask.sum())
    )
    assert (
        0
        <= views.diagnostics["alignment_band_overlap_entries"]
        <= views.diagnostics["alignment_band_overlap_comparable_entries"]
    )
    assert (
        sum(views.diagnostics["alignment_valid_lag_column_counts"].values())
        == views.diagnostics["alignment_valid_lag_entries"]
    )
    assert views.misaligned.fallback_fraction == views.aligned.fallback_fraction
    assert not np.array_equal(
        views.aligned.reference_tokens, views.misaligned.reference_tokens
    )
    one_arm, estimates, diagnostics = build_pair_view(
        q,
        refs,
        selection,
        starts,
        signal,
        mode="aligned",
        config=AlignmentConfig(
            bandwidth=1,
            temperature=0.05,
            confidence_threshold=0.0,
        ),
    )
    assert np.array_equal(one_arm.reference_tokens, views.aligned.reference_tokens)
    assert len(estimates) == 1
    assert diagnostics["matching_mode"] == "aligned"


def test_soft_match_stays_in_the_query_patch_row():
    q, _refs, selection, starts, signal = _fixture(seed=21)
    refs = np.zeros((K_REFERENCES, PATCH_COUNT, TOKEN_DIM), dtype=np.float32)
    for row in range(15):
        refs[:, row * 15 : (row + 1) * 15, row] = 1.0
    views = build_pair_views(
        q,
        refs,
        selection,
        starts,
        signal,
        config=AlignmentConfig(bandwidth=1, confidence_threshold=0.0),
    )
    matched_grid = views.aligned.reference_tokens[0].reshape(15, 15, 8, TOKEN_DIM)
    for row in range(15):
        assert np.allclose(matched_grid[row, :, :, row], 1.0)
        other_row_dims = [index for index in range(15) if index != row]
        assert np.allclose(matched_grid[row, :, :, other_row_dims], 0.0)


def test_low_confidence_falls_back_exactly_to_global_argmax():
    q, refs, selection, starts, _signal = _fixture(seed=18)
    constant_signal = np.ones((3000, 1), dtype=np.float32)
    views = build_pair_views(
        q,
        refs,
        selection,
        starts,
        constant_signal,
        config=AlignmentConfig(
            bandwidth=2,
            temperature=0.05,
            confidence_threshold=0.01,
        ),
    )
    assert views.diagnostics["fallback_entries"] == int(selection.mask.sum())
    assert views.diagnostics["fallback_fraction"] == 1.0
    assert np.array_equal(views.aligned.fallback_mask, selection.mask)
    assert np.array_equal(views.misaligned.fallback_mask, selection.mask)
    frozen_c_full = gather_selected_reference_tokens(selection, refs)
    assert np.array_equal(
        views.aligned.reference_tokens, frozen_c_full
    )
    assert np.array_equal(views.misaligned.reference_tokens, frozen_c_full)
    assert np.array_equal(views.aligned.distances, views.global_argmax.distances)
    assert np.array_equal(
        views.misaligned.reference_tokens, views.global_argmax.reference_tokens
    )


def test_misalign_without_legal_control_center_falls_back_to_c_full(monkeypatch):
    import alignment as alignment_module

    q, refs, selection, starts, signal = _fixture(seed=28)
    monkeypatch.setattr(alignment_module, "_control_center", lambda *args: None)
    global_view, _, _ = build_pair_view(
        q, refs, selection, starts, signal, mode="global_argmax"
    )
    control_view, _, diagnostics = build_pair_view(
        q,
        refs,
        selection,
        starts,
        signal,
        mode="misaligned",
        config=AlignmentConfig(confidence_threshold=0.0),
    )
    valid = int(selection.mask.sum())
    assert diagnostics["fallback_no_control_candidate_entries"] == valid
    assert diagnostics["fallback_entries"] == valid
    assert diagnostics["selected_patch_same_as_global_entries"] == valid
    assert control_view.fallback_fraction == 1.0
    assert np.array_equal(control_view.reference_tokens, global_view.reference_tokens)
    assert np.array_equal(control_view.distances, global_view.distances)


@pytest.mark.parametrize("mode", ["aligned", "misaligned"])
def test_sorted_gather_plan_reconstructs_the_frozen_pair_view(mode):
    q, refs, selection, starts, signal = _fixture(seed=32)
    mapping = np.arange(K_REFERENCES, dtype=np.int64)[::-1].copy()
    global_bank = refs[::-1].copy()
    config = AlignmentConfig(
        bandwidth=1,
        temperature=0.05,
        confidence_threshold=0.0,
    )
    expected, _estimates, diagnostics = build_pair_view(
        q,
        global_bank,
        selection,
        starts,
        signal,
        mode=mode,
        reference_window_indices=mapping,
        config=config,
    )
    plan = build_pair_gather_plan(
        q,
        selection,
        int(starts[0]),
        signal,
        reference_window_indices=mapping,
        mode=mode,
        config=config,
    )
    candidates = global_bank[
        plan.reference_window_rows, plan.candidate_patch_ids
    ].astype(np.float32)
    similarities = np.einsum(
        "pd,pkcd->pkc", q[0], candidates, optimize=True
    )
    logits = similarities / np.float32(config.temperature)
    logits = np.where(plan.candidate_mask, logits, -np.inf)
    empty = ~plan.candidate_mask.any(axis=-1)
    logits[empty, 0] = 0.0
    logits -= np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-30)
    materialized = np.einsum(
        "pkc,pkcd->pkd", weights, candidates, optimize=True
    )
    distances = selection.distances.astype(np.float32, copy=True)
    band_pairs = selection.mask[0] & ~plan.fallback_mask
    expected_similarity = np.sum(similarities * weights, axis=-1)
    distances[0, band_pairs] = np.clip(
        0.5 * (1.0 - expected_similarity[band_pairs]), 0.0, 1.0
    )
    fallback_rows, fallback_ranks = np.nonzero(plan.fallback_mask)
    materialized[fallback_rows, fallback_ranks] = global_bank[
        mapping[selection.reference_indices[0, fallback_rows, fallback_ranks]],
        selection.patch_indices[0, fallback_rows, fallback_ranks],
    ]
    materialized[~selection.mask[0]] = 0.0

    assert np.array_equal(plan.fallback_mask, expected.fallback_mask[0])
    assert np.array_equal(plan.candidate_mask.any(axis=-1), selection.mask[0])
    assert np.allclose(
        materialized, expected.reference_tokens[0], rtol=1e-6, atol=1e-6
    )
    assert np.allclose(distances, expected.distances, rtol=1e-6, atol=1e-6)
    assert plan.diagnostics["valid_entries"] == diagnostics["valid_entries"]
    assert plan.diagnostics["fallback_entries"] == diagnostics["fallback_entries"]


def test_pair_api_and_raw_loader_are_label_free(tmp_path):
    q, refs, selection, starts, signal = _fixture(seed=19)
    signature = inspect.signature(build_pair_views)
    for label_free_signature in (
        signature,
        inspect.signature(predict_alignment_windows),
    ):
        assert not any(
            token in name.lower()
            for name in label_free_signature.parameters
            for token in ("label", "event", "copy")
        )
    syntax = ast.parse((HERE / "alignment.py").read_text(encoding="utf-8"))
    forbidden_names = {
        "label",
        "labels",
        "event",
        "events",
        "event_count",
        "copy_id",
        "copy_identity",
    }
    assert not any(
        isinstance(node, ast.Name) and node.id.lower() in forbidden_names
        for node in ast.walk(syntax)
    )
    assert not any(
        isinstance(node, ast.Attribute) and node.attr.lower() in forbidden_names
        for node in ast.walk(syntax)
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "series_a.csv").write_text(
        "Data,Label\n0.25,0\n-0.5,1\n1.0,0\n", encoding="utf-8"
    )
    loaded_signal = load_raw_signal_column(data_dir, "series_a")
    assert np.array_equal(loaded_signal, np.asarray([0.25, -0.5, 1.0], np.float32))


def test_raw_signal_loader_applies_registered_first_40k_crop(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    values = np.arange(40_005, dtype=np.int32)
    np.savetxt(
        data_dir / "series_crop.csv",
        values,
        delimiter=",",
        header="Data",
        comments="",
        fmt="%d",
    )

    cropped = load_raw_signal_column(
        data_dir,
        "series_crop",
        expected_length=40_000,
        crop=True,
    )
    assert cropped.shape == (40_000,)
    assert cropped[0] == 0
    assert cropped[-1] == 39_999

    with pytest.raises(ValueError, match="uncropped manifest length"):
        load_raw_signal_column(
            data_dir,
            "series_crop",
            expected_length=40_000,
            crop=False,
        )


def test_label_permutation_does_not_change_frozen_selection_or_alignment_candidates():
    pytest.importorskip("torch")
    from align_data import AlignmentBatchSource
    from w2r_data import W2RSequenceFeatures
    from w2r_training import W2RFoldStandardizer

    q, refs, selection, starts, signal = _fixture(seed=191)
    feature = W2RSequenceFeatures(
        sequence="series_a",
        starts=starts.astype(np.int32),
        query_tokens=q,
        reference_tokens=refs,
        reference_starts=selection.reference_starts[0, 0].copy(),
        selection=selection,
        e_features=np.zeros((1, 15, 42), dtype=np.float32),
        valid_windows=np.ones(1, dtype=bool),
        pcw_state=(),
        reference_window_indices=np.arange(K_REFERENCES, dtype=np.int64),
    )
    feature.validate()
    group_map = {"series_a": "group_a"}
    labels = np.zeros(len(signal), dtype=np.uint8)
    permuted_labels = np.random.default_rng(20).integers(
        0, 2, size=len(signal), dtype=np.uint8
    )
    scaler = W2RFoldStandardizer().fit(
        [feature.e_features], [feature.valid_windows], ["group_a"]
    )
    sources = [
        AlignmentBatchSource(
            {"series_a": feature},
            {"series_a": current_labels},
            group_map,
            {"series_a": signal},
            "C-align",
            alignment_config=AlignmentConfig(confidence_threshold=0.0),
            standardizer=scaler,
            max_rss_gib=None,
        )
        for current_labels in (labels, permuted_labels)
    ]
    assert not np.array_equal(labels, permuted_labels)
    batch_a, batch_b = (
        source._build_batch([("series_a", 0)], np.ones(1, dtype=np.float32))
        for source in sources
    )
    for name in (
        "reference_indices",
        "reference_starts",
        "patch_indices",
        "distances",
        "delta_t",
        "mask",
    ):
        assert np.array_equal(
            getattr(sources[0].selection_by_sequence["series_a"], name),
            getattr(sources[1].selection_by_sequence["series_a"], name),
        )
    for name in (
        "reference_candidate_indices",
        "reference_candidate_mask",
        "fallback_mask",
        "reference_candidate_tokens",
        "distances",
        "delta_t_points",
        "mask",
    ):
        assert np.array_equal(batch_a[name], batch_b[name])


def test_lag_estimation_receives_only_original_raw_signal_windows(monkeypatch):
    import alignment as alignment_module

    q, refs, selection, starts, signal = _fixture(seed=192)
    labels = np.random.default_rng(21).integers(
        0, 2, size=len(signal), dtype=np.uint8
    )
    observed = []
    original_estimator = alignment_module.estimate_alignment

    def spy(query_waveform, reference_waveform, **kwargs):
        observed.append((query_waveform.copy(), reference_waveform.copy(), kwargs))
        return original_estimator(query_waveform, reference_waveform, **kwargs)

    monkeypatch.setattr(alignment_module, "estimate_alignment", spy)
    build_pair_view(
        q,
        refs,
        selection,
        starts,
        signal,
        mode="aligned",
        config=AlignmentConfig(confidence_threshold=0.0),
    )
    assert len(observed) == K_REFERENCES
    expected_query = signal[int(starts[0]) : int(starts[0]) + 240]
    expected_references = {
        int(start): signal[int(start) : int(start) + 240]
        for start in selection.reference_starts[0, 0]
    }
    for query_waveform, reference_waveform, kwargs in observed:
        assert np.array_equal(query_waveform, expected_query)
        assert any(
            np.array_equal(reference_waveform, expected)
            for expected in expected_references.values()
        )
        assert set(kwargs) == {"max_lag_columns"}
    assert labels.ndim == 1 and len(labels) == len(signal)


def test_alignment_model_arms_keep_w2r_parameter_budget_and_same_dimensions():
    torch = pytest.importorskip("torch")
    from align_model import ALIGNMENT_ARMS, count_parameters, create_alignment_model
    from w2r_model import create_w2r_model

    expected = count_parameters(create_w2r_model("C"))
    models = [create_alignment_model(arm) for arm in ALIGNMENT_ARMS]
    assert all(count_parameters(model) == expected for model in models)
    assert len({count_parameters(model) for model in models}) == 1

    w2r_model = create_w2r_model("C").eval()
    model = create_alignment_model("C-align").eval()
    model.load_state_dict(w2r_model.state_dict(), strict=True)
    query = torch.randn(1, 225, 896)
    references = torch.randn(1, 225, 8, 896)
    distances = torch.full((1, 225, 8), 0.2)
    delta_t = torch.full((1, 225, 8), -240.0)
    mask = torch.ones((1, 225, 8), dtype=torch.bool)
    e_features = torch.randn(1, 15, 42)
    with torch.no_grad():
        pair_columns, attention = model.encode_pair(
            query, references, distances, delta_t, mask
        )
        w2r_pair_columns, w2r_attention = w2r_model.encode_pair(
            query, references, distances, delta_t, mask
        )
        logits = model(query, e_features, pair_columns)
        w2r_logits = w2r_model(query, e_features, w2r_pair_columns)
    assert pair_columns.shape == (1, 15, 128)
    assert attention.shape == (1, 225, 8)
    assert logits.shape == (1, 240)
    torch.testing.assert_close(pair_columns, w2r_pair_columns, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(attention, w2r_attention, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(logits, w2r_logits, rtol=1e-6, atol=1e-6)


def test_bandwidth_is_limited_to_preregisterable_candidates():
    assert ALIGNMENT_ARMS == ("B", "C-full", "C-align", "C-misalign")
    assert ARM_MATCH_MODE == {
        "B": "none",
        "C-full": "global_argmax",
        "C-align": "aligned",
        "C-misalign": "misaligned",
    }
    assert ARM_FEATURE_MODE["B"] == "summary"
    assert all(ARM_FEATURE_MODE[arm] == "full" for arm in ALIGNMENT_ARMS[1:])
    assert MISALIGN_CONTROL_SEED == 20261221
    center = _control_center(7, 1500, 600, MISALIGN_CONTROL_SEED, 1, 42, 3)
    assert center is not None
    assert abs(center - 7) > 1
    assert center == _control_center(7, 1500, 600, MISALIGN_CONTROL_SEED, 1, 42, 3)
    for bandwidth in (0, 1, 2):
        cost = estimate_arm_cost(bandwidth)
        assert cost["candidate_positions_per_pair"] == 2 * bandwidth + 1
        assert cost["reference_count_and_mask_multiplier"] == 1.0
    for bandwidth in (-1, 3, True):
        with pytest.raises(ValueError):
            AlignmentConfig(bandwidth=bandwidth).validate()
    with pytest.raises(ValueError, match="fixed by PREREG_ALIGN"):
        AlignmentConfig(control_seed=20261216).validate()


def test_four_registered_arms_keep_w2r_parameter_budget_and_forward_contract():
    torch = pytest.importorskip("torch")
    from align_model import count_parameters, create_alignment_model
    from w2r_model import create_w2r_model

    expected = count_parameters(create_w2r_model("C"))
    models = [create_alignment_model(arm) for arm in ALIGNMENT_ARMS]
    assert {count_parameters(model) for model in models} == {expected}

    query = torch.randn(2, 225, 896)
    e_features = torch.randn(2, 15, 42)
    pair_columns = torch.randn(2, 15, 128)
    for arm in ("B", "C-full"):
        baseline_arm = "B" if arm == "B" else "C"
        aligned_model = create_alignment_model(arm).eval()
        w2r_model = create_w2r_model(baseline_arm).eval()
        aligned_model.load_state_dict(w2r_model.state_dict(), strict=True)
        used_pairs = (
            torch.zeros_like(pair_columns) if arm == "B" else pair_columns
        )
        with torch.no_grad():
            actual = aligned_model(query, e_features, used_pairs)
            expected_logits = w2r_model(query, e_features, used_pairs)
        torch.testing.assert_close(actual, expected_logits, rtol=1e-6, atol=1e-6)

