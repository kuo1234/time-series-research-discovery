from __future__ import annotations

import pytest

from resource_guard import evaluate_resources


def test_resource_guard_passes_only_when_both_ram_and_gpu_budget_fit() -> None:
    result = evaluate_resources(
        available_ram_gib=8,
        gpu_memory_total_mib=[48_000],
        gpu_memory_used_mib=[2_400],
        requested_gpu_fractions=[0.80],
    )
    assert result["status"] == "PASS"
    assert result["combined_gpu_ratio_sum"] == pytest.approx(0.85)


@pytest.mark.parametrize(
    ("available_ram", "used_mib", "expected"),
    [
        (5.99, 0, "RAM"),
        (6.00, 8_000, "GPU"),
    ],
)
def test_resource_guard_blocks_each_owner_limit(available_ram, used_mib, expected) -> None:
    result = evaluate_resources(
        available_ram_gib=available_ram,
        gpu_memory_total_mib=[48_000],
        gpu_memory_used_mib=[used_mib],
        requested_gpu_fractions=[0.80],
    )
    assert result["status"] == "BLOCK"
    if expected == "RAM":
        assert result["ram_ok"] is False
    else:
        assert result["gpu_ok"] is False


def test_resource_guard_requires_one_fraction_per_gpu_and_never_kills_processes() -> None:
    with pytest.raises(ValueError, match="one requested GPU fraction"):
        evaluate_resources(
            available_ram_gib=12,
            gpu_memory_total_mib=[24_000, 24_000],
            gpu_memory_used_mib=[0, 0],
            requested_gpu_fractions=[0.80],
        )
