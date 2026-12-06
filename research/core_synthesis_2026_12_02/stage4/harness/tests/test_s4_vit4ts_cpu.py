"""CPU-only regression checks for the ViT4TS scoring helpers."""
from __future__ import annotations

import sys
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


def test_view_count_matches_stride_contract() -> None:
    assert s4.views_for_length(239) == 0
    assert s4.views_for_length(240) == 1
    assert s4.views_for_length(300) == 2
    assert s4.views_for_length(240 + 60 * 3000) == 3001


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
    test_view_count_matches_stride_contract()
    test_score_m0_returns_p_only_without_empty_concatenate()
    test_oewk_k1_and_k3_share_correct_patch_reference_distances()
    test_vectorized_fixed_harmonic_matches_reference_loop()
    print("ViT4TS CPU regressions: PASS")
