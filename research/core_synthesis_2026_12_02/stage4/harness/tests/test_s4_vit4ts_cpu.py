"""CPU-only regression checks for the ViT4TS scoring helpers."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s4_vit4ts as s4  # noqa: E402


class FakeModelUtils:
    @staticmethod
    def few_shot(memory, query, class_names):
        import torch

        return torch.full(
            (query.shape[0], query.shape[1]), 0.5,
            dtype=query.dtype, device=query.device,
        )

    @staticmethod
    def harmonic_aggregation(score_size, similarity, mask):
        import torch

        return torch.ones(score_size, dtype=similarity.dtype, device=similarity.device)


def test_free_available_parser_uses_available_column() -> None:
    output = (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:             121          80          21           0          20          28\n"
        "Swap:             15           2          13\n"
    )
    assert s4.parse_free_available_gib(output) == 28


def test_runtime_policy_uses_new_limits_and_reverts_when_vllm_returns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        proc_root = Path(tmp)
        (proc_root / "101").mkdir()
        (proc_root / "101" / "cmdline").write_bytes(
            b"/venv/bin/python3\0/home/user/core2612/S4_BENCH/s4_vit4ts.py"
        )
        (proc_root / "202").mkdir()
        (proc_root / "202" / "cmdline").write_bytes(b"vllm::EngineCore")
        (proc_root / "303").mkdir()
        (proc_root / "303" / "cmdline").write_bytes(b"nvidia-cuda-mps-server")
        (proc_root / "404").mkdir()
        (proc_root / "404" / "cmdline").write_bytes(
            b"/venv/bin/python3\0/home/user/core2612/S4_BENCH/s4_baselines.py"
        )
        ps = (
            "101 python3 /venv/bin/python3 /home/user/core2612/S4_BENCH/s4_vit4ts.py\n"
            "404 python3 /venv/bin/python3 /home/user/core2612/S4_BENCH/s4_baselines.py\n"
        )
        new = s4.runtime_policy_snapshot(
            "101, /venv/bin/python3\n303, nvidia-cuda-mps-server\n",
            ps, proc_root=proc_root, current_pid=999,
        )
        assert new["name"] == "owner_updated_vllm_released"
        assert new["memory_fraction"] == 0.08
        assert new["min_available_gib"] == 20
        assert new["max_total_gpu_processes"] == 6
        assert new["total_gpu_processes_before_start"] == 1
        assert new["s4_bench_processes_before_start"] == 1
        assert s4.scoring_blocks_for_policy(new, 48, 512) == (48, 512)
        s4.validate_runtime_start(new, 20)

        legacy = s4.runtime_policy_snapshot(
            "101, /venv/bin/python3\n202, VLLM::EngineCore\n",
            ps, proc_root=proc_root, current_pid=999,
        )
        assert legacy["name"] == "legacy_vllm_present"
        assert legacy["memory_fraction"] == 0.05
        assert legacy["min_available_gib"] == 10
        assert legacy["max_total_gpu_processes"] is None
        assert s4.scoring_blocks_for_policy(legacy, 48, 512) == (32, 320)
        try:
            s4.validate_runtime_start(legacy, 9)
        except RuntimeError as exc:
            assert "<10 GiB" in str(exc)
        else:
            raise AssertionError("legacy available-memory gate was not enforced")


def test_view_count_matches_stride_contract() -> None:
    assert s4.views_for_length(239) == 0
    assert s4.views_for_length(240) == 1
    assert s4.views_for_length(300) == 2
    assert s4.views_for_length(240 + 60 * 3000) == 3001


def test_all_plus_rarity_keeps_full_arms_and_enables_rarity() -> None:
    assert s4.arm_profile_flags("all") == (False, False)
    assert s4.arm_profile_flags("prereg_plus_rarity") == (True, True)
    assert s4.arm_profile_flags("all_plus_rarity") == (False, True)
    assert s4.arm_profile_flags("dev_core") == (False, False)
    try:
        s4.arm_profile_flags("unsupported")
    except ValueError as exc:
        assert "unknown arm profile" in str(exc)
    else:
        raise AssertionError("unsupported arm profile was accepted")


def test_dev_series_loader_does_not_materialize_labels_or_event_metadata() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "series.npz"
        np.savez_compressed(
            path,
            id=np.asarray("DEV::one"),
            x=np.arange(240, dtype=np.float64),
            sha256=np.asarray("raw-hash"),
            z_sha256=np.asarray("normalized-hash"),
            label=np.ones(240, dtype=np.uint8),
            meta_json=np.asarray(json.dumps({"event_start": 10, "event_end": 20})),
        )
        loaded = s4.load_series(
            path,
            include_all=False,
            metadata={"source_dataset": "DEV", "source_file": "one.csv"},
        )
        assert set(loaded) == {"id", "x", "sha256", "z_sha256", "meta"}
        assert loaded["meta"] == {
            "source_dataset": "DEV", "source_file": "one.csv",
        }


def test_score_m0_returns_p_only_without_empty_concatenate() -> None:
    import torch

    rng = np.random.default_rng(202712060001)
    tokens = {
        "L": rng.normal(size=(3, 169, 8)).astype(np.float32),
        "M": rng.normal(size=(3, 196, 8)).astype(np.float32),
        "P": rng.normal(size=(3, 225, 8)).astype(np.float32),
    }
    lmask = torch.arange(225).repeat(169, 1).T
    mmask = torch.arange(225).repeat(196, 1).T

    result = s4.score_m0(
        FakeModelUtils(), tokens, (lmask, mmask), "S4:TOY:score-m0",
        batch_size=2, device="cpu",
    )

    assert set(result["score_views"]) == {"ORIG", "FIXED", "PONLY"}
    for scores in result["score_views"].values():
        assert scores.shape == (3, 240)
        assert np.isfinite(scores).all()
    fixed = s4.score_m0(
        FakeModelUtils(), tokens, (lmask, mmask), "S4:TOY:score-m0",
        batch_size=2, device="cpu", fixed_only=True,
    )
    assert set(fixed["score_views"]) == {"FIXED", "PONLY"}
    assert set(fixed["grid"]) == {"FIXED"}
    np.testing.assert_array_equal(
        fixed["score_views"]["FIXED"], result["score_views"]["FIXED"]
    )
    np.testing.assert_array_equal(
        fixed["score_views"]["PONLY"], result["score_views"]["PONLY"]
    )


def _naive_knn(tokens, starts, refs, ks):
    import torch
    import torch.nn.functional as F

    q = F.normalize(torch.as_tensor(np.array(tokens, copy=True)), dim=-1)
    r = q[torch.as_tensor(refs)]
    similarity = torch.einsum("qpd,rkd->qprk", q, r).amax(dim=-1)
    distances = 0.5 * (1.0 - similarity)
    overlap = (
        torch.as_tensor(starts)[:, None] -
        torch.as_tensor(starts)[torch.as_tensor(refs)][None, :]
    ).abs() < s4.W
    distances.masked_fill_(overlap[:, None, :], float("inf"))
    valid_count = (~overlap).sum(dim=1)
    result = {}
    for k in ks:
        order = torch.sort(distances, dim=-1).values
        rank = (valid_count.clamp(min=1, max=k) - 1)[:, None, None]
        selected = order.gather(
            -1, rank.expand(-1, tokens.shape[1], 1)
        ).squeeze(-1)
        result[k] = torch.where(
            valid_count[:, None] > 0, selected, torch.zeros_like(selected)
        )
    return result


def test_oewk_k1_and_k3_share_correct_patch_reference_distances() -> None:
    import torch

    rng = np.random.default_rng(20261206)
    n, patches, dim = 9, 17, 8
    tokens = rng.normal(size=(n, patches, dim)).astype(np.float32)
    starts = np.arange(n, dtype=np.int64) * 60
    refs = np.arange(n, dtype=np.int64)
    expected = _naive_knn(tokens, starts, refs, (1, 3))
    small_blocks = s4.disjoint_knn_many(
        tokens, starts, refs, (1, 3), query_batch=2, ref_batch=3, device="cpu",
    )
    larger_blocks = s4.disjoint_knn_many(
        tokens, starts, refs, (1, 3), query_batch=4, ref_batch=5, device="cpu",
    )
    for k in (1, 3):
        torch.testing.assert_close(small_blocks[k], expected[k], rtol=0, atol=2e-7)
        torch.testing.assert_close(larger_blocks[k], expected[k], rtol=0, atol=2e-7)
    refined = s4.disjoint_knn_many(
        tokens, starts, refs, (1, 3), query_batch=3, ref_batch=4,
        refine_tf32=True, device="cpu",
    )
    for k in (1, 3):
        torch.testing.assert_close(refined[k], expected[k], rtol=0, atol=2e-7)

    p_tokens = rng.normal(size=(n, 225, dim)).astype(np.float32)
    p_only = s4.score_memory_geometry(
        {"P": p_tokens}, masks=(None, None), starts=starts, refs=refs,
        query_batch=3, ref_batch=4, ks=(1, 3), scales=("P",),
        readouts=("PONLY",), xs=(0.05, 0.10, 0.30), device="cpu",
    )
    assert set(p_only) == {1, 3, "x05", "x10", "x30"}
    assert np.isfinite(p_only[1][1]["PONLY"]).all()
    assert set(p_only[3][0]) == {"P"}
    assert set(p_only[3][1]) == {"PONLY"}
    assert p_only[3][1]["PONLY"].shape[0] == n
    for key in ("x05", "x10", "x30"):
        assert set(p_only[key][0]) == {"P"}
        assert set(p_only[key][1]) == {"PONLY"}
        assert np.isfinite(p_only[key][1]["PONLY"]).all()


def test_proportional_rarity_uses_ceil_counts_and_shared_distances() -> None:
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(20261207)
    n, patches, dim = 61, 9, 8
    tokens = rng.normal(size=(n, patches, dim)).astype(np.float32)
    # Each non-self reference is non-overlapping, so every query has m_q=60.
    starts = np.arange(n, dtype=np.int64) * s4.W
    refs = np.arange(n, dtype=np.int64)
    xs = (0.05, 0.10, 0.30)
    actual = s4.disjoint_knn_many(
        tokens, starts, refs, (3,), query_batch=4, ref_batch=11,
        xs=xs, device="cpu",
    )

    q = F.normalize(torch.from_numpy(tokens), dim=-1)
    ref = q[torch.as_tensor(refs)]
    distances = 0.5 - 0.5 * torch.einsum(
        "qpd,rkd->qprk", q, ref
    ).amax(dim=-1)
    overlap = (
        torch.as_tensor(starts)[:, None]
        - torch.as_tensor(starts)[torch.as_tensor(refs)][None, :]
    ).abs() < s4.W
    distances.masked_fill_(overlap[:, None, :], float("inf"))
    ordered = torch.sort(distances, dim=-1).values
    valid_counts = (~overlap).sum(dim=1)
    assert torch.all(valid_counts == 60)
    assert torch.all(
        s4.proportional_top_counts(valid_counts, 0.05, len(refs)) == 3
    )

    for x in xs:
        count = int(np.ceil(x * 60))
        expected = ordered[..., :count].mean(dim=-1)
        key = f"x{int(round(x * 100)):02d}"
        torch.testing.assert_close(
            actual[key], expected, rtol=0, atol=2e-7,
        )
        assert torch.isfinite(actual[key]).all()

    # x05 is the mean of ranks 1..3, whereas OEWK k=3 is rank 3.
    # They are only equal when those three distances tie.
    assert not torch.allclose(actual["x05"], actual[3])

    no_allowed_ref = s4.disjoint_knn_many(
        tokens[:1], starts[:1], refs[:1], (3,), query_batch=1,
        ref_batch=1, xs=xs, device="cpu",
    )
    assert all(torch.isfinite(value).all() for value in no_allowed_ref.values())
    assert torch.count_nonzero(no_allowed_ref["x05"]) == 0


def test_proportional_rarity_supports_lmp_and_p_only_readouts() -> None:
    import torch

    rng = np.random.default_rng(20261208)
    n, dim = 8, 7
    tokens = {
        "L": rng.normal(size=(n, 169, dim)).astype(np.float32),
        "M": rng.normal(size=(n, 196, dim)).astype(np.float32),
        "P": rng.normal(size=(n, 225, dim)).astype(np.float32),
    }
    starts = np.arange(n, dtype=np.int64) * s4.W
    refs = np.arange(n, dtype=np.int64)
    # Valid overlapping masks: every output P cell has at least one member.
    lmask = torch.as_tensor(
        np.tile(np.arange(225, dtype=np.int64)[:, None], (1, 169))
    )
    mmask = torch.as_tensor(
        np.tile(np.arange(225, dtype=np.int64)[:, None], (1, 196))
    )
    results = s4.score_memory_geometry(
        tokens, masks=(lmask, mmask), starts=starts, refs=refs,
        query_batch=3, ref_batch=4, ks=(3,),
        xs=(0.05, 0.10, 0.30), device="cpu",
    )
    chunked = s4.score_memory_geometry(
        tokens, masks=(lmask, mmask), starts=starts, refs=refs,
        query_batch=3, ref_batch=4, ks=(3,),
        xs=(0.05, 0.10, 0.30), device="cpu", interpolation_batch=2,
    )
    assert set(results) == {3, "x05", "x10", "x30"}
    for statistic, (grids, readouts) in results.items():
        assert set(grids) == {"L", "M", "P"}
        assert set(readouts) == {"LMP", "PONLY"}
        assert all(np.isfinite(value).all() for value in readouts.values())
        chunked_grids, chunked_readouts = chunked[statistic]
        for scale in grids:
            torch.testing.assert_close(grids[scale], chunked_grids[scale], rtol=0, atol=0)
        for readout in readouts:
            np.testing.assert_array_equal(readouts[readout], chunked_readouts[readout])


def test_tf32_refinement_candidates_cover_exact_topk_with_bounded_error() -> None:
    import torch

    rng = np.random.default_rng(20261207)
    exact = torch.as_tensor(rng.uniform(0.0, 0.8, size=(3, 7, 24)))
    error = torch.as_tensor(rng.uniform(-0.004, 0.004, size=exact.shape))
    approx = exact + error
    overlap = torch.zeros((3, 24), dtype=torch.bool)
    overlap[:, :3] = True
    candidates = s4.tf32_refinement_candidate_mask(
        approx, overlap, ks=(1, 3), margin=0.008,
    )
    valid_exact = exact.masked_fill(overlap[:, None, :], float("inf"))
    exact_topk = torch.topk(
        valid_exact, k=3, dim=-1, largest=False, sorted=True,
    ).indices
    for batch in range(exact.shape[0]):
        for patch in range(exact.shape[1]):
            assert candidates[batch, patch, exact_topk[batch, patch]].all()

    rarity_candidates = s4.tf32_refinement_candidate_mask(
        approx, overlap, ks=(1, 3), margin=0.008, xs=(0.30,),
    )
    exact_top7 = torch.topk(
        valid_exact, k=7, dim=-1, largest=False, sorted=True,
    ).indices
    for batch in range(exact.shape[0]):
        for patch in range(exact.shape[1]):
            assert rarity_candidates[batch, patch, exact_top7[batch, patch]].all()


def test_vectorized_fixed_harmonic_matches_reference_loop() -> None:
    import torch

    rng = np.random.default_rng(91)
    similarity = torch.as_tensor(
        rng.uniform(0.05, 1.0, size=(3, 169)).astype(np.float64)
    )
    mask = torch.as_tensor(
        rng.integers(0, 225, size=(225, 169), dtype=np.int64)
    )
    expected = torch.zeros((3, 225), dtype=torch.float64)
    rows = mask.T
    for idx in range(225):
        members_mask = torch.tensor(
            [bool(torch.isin(torch.tensor(idx), row)) for row in rows]
        )
        count = int(members_mask.sum())
        expected[:, idx] = count / torch.sum(
            1.0 / similarity[:, members_mask], dim=-1
        )
    actual = s4.fixed_harmonic_from_distance(similarity, mask).reshape(3, 225)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    test_free_available_parser_uses_available_column()
    test_runtime_policy_uses_new_limits_and_reverts_when_vllm_returns()
    test_view_count_matches_stride_contract()
    test_all_plus_rarity_keeps_full_arms_and_enables_rarity()
    test_dev_series_loader_does_not_materialize_labels_or_event_metadata()
    test_score_m0_returns_p_only_without_empty_concatenate()
    test_oewk_k1_and_k3_share_correct_patch_reference_distances()
    test_proportional_rarity_uses_ceil_counts_and_shared_distances()
    test_proportional_rarity_supports_lmp_and_p_only_readouts()
    test_tf32_refinement_candidates_cover_exact_topk_with_bounded_error()
    test_vectorized_fixed_harmonic_matches_reference_loop()
    print("ViT4TS CPU regressions: PASS")
