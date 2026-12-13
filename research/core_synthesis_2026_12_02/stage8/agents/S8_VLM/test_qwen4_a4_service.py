from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SERVICE_PATH = Path(__file__).with_name("qwen4_a4_service_once.py")
SPEC = importlib.util.spec_from_file_location("qwen4_a4_service_once", SERVICE_PATH)
assert SPEC is not None and SPEC.loader is not None
service = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(service)


def test_live_monitor_sample_updates_telemetry_and_peak(tmp_path, monkeypatch):
    telemetry = tmp_path / "resource_samples.jsonl"
    monkeypatch.setattr(service, "RESOURCE_TELEMETRY_PATH", telemetry)
    monkeypatch.setattr(
        service,
        "resource_sample",
        lambda container_id: {
            "mem_available_gib": 42.5,
            "memory_gate_pass": True,
            "gpu_ratio_gate_pass": True,
        },
    )
    monkeypatch.setattr(service, "container_stats", lambda container_id: (3.25, 123456))
    service._STATE.clear()
    service._STATE.update(
        {
            "resource_samples": [{"mem_available_gib": 44.0}],
            "min_mem_available_gib": 44.0,
            "peak_container_memory_bytes": 120000,
        }
    )

    sample = service.collect_live_sample("owned-container-id")

    assert sample["container_cpu_percent"] == 3.25
    assert sample["container_memory_bytes"] == 123456
    assert service._STATE["min_mem_available_gib"] == 42.5
    assert service._STATE["peak_container_memory_bytes"] == 123456
    assert service._STATE["resource_samples"][-1] is sample
    rows = [json.loads(line) for line in telemetry.read_text().splitlines()]
    assert rows == [sample]


def test_live_monitor_path_uses_container_stats_without_legacy_name(
    tmp_path, monkeypatch
):
    telemetry = tmp_path / "resource_samples.jsonl"
    monkeypatch.setattr(service, "RESOURCE_TELEMETRY_PATH", telemetry)
    monkeypatch.setattr(
        service,
        "resource_sample",
        lambda container_id: {
            "mem_available_gib": 20.0,
            "memory_gate_pass": True,
            "gpu_ratio_gate_pass": True,
        },
    )
    observed = []

    def fake_container_stats(container_id):
        observed.append(container_id)
        return 0.0, 987654

    monkeypatch.setattr(service, "container_stats", fake_container_stats)
    service._STATE.clear()
    service._STATE.update({"resource_samples": []})

    result = service.collect_live_sample("test-id")

    assert observed == ["test-id"]
    assert result["container_memory_bytes"] == 987654
    assert service._STATE["peak_container_memory_bytes"] == 987654
