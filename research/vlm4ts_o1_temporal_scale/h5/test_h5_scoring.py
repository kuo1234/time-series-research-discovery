from __future__ import annotations

import hashlib
import importlib.util
import math
import pathlib
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import h5_scoring as scoring


H5_DIR = pathlib.Path(__file__).resolve().parent
H4_DIR = H5_DIR.parent / "h4"
P0_PATH = H5_DIR.parent / "g2" / "g2_p0_harness.py"
SERIES = (
    "A3Benchmark-TS2",
    "A3Benchmark-TS4",
    "A3Benchmark-TS5",
    "A3Benchmark-TS13",
    "A3Benchmark-TS23",
)


def _load_file(path: pathlib.Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _preflight_doubles(tmp_path: pathlib.Path):
    cache_root = tmp_path / "cache"
    upstream_root = tmp_path / "upstream"
    cache_root.mkdir()
    coarse_root = upstream_root / "results" / "YAHOOA3"
    coarse_root.mkdir(parents=True)
    inventory: dict[str, dict[str, Any]] = {}
    expected_hashes: dict[str, str] = {}
    events: list[tuple[str, str]] = []
    memory_inputs: list[dict[str, list[int]]] = []
    orion_sources = {
        "source_ref_not_repo_HEAD": "10b76ac4830af1750c67c85e002a0f36f4395807",
        "common_blob": "6d85c35e86fa4c2b617732a48d5a0e84c699b8b5",
        "contextual_blob": "e1f092a900b6468a9840b8fc9233aac67ea1d357",
        "empty_package_inits_verified": True,
    }

    for series in SERIES:
        blob = f"unit-cache:{series}".encode()
        (cache_root / f"{series}.pt").write_bytes(blob)
        digest = hashlib.sha256(blob).hexdigest()
        expected_hashes[series] = digest
        inventory[series] = {
            "cache": {"sha256": digest, "bytes": len(blob)},
            "tensors": {"large": {}, "mid": {}, "patch": {}},
        }

    def candidates(_fc: Any, coarse: np.ndarray, n_windows: int):
        events.append(("fc", str(len(coarse))))
        return [10 * idx for idx in range(10)], np.zeros(n_windows, dtype=np.float64)

    def inventory_rows():
        events.append(("inventory", "H3"))
        return inventory

    def check_fixed_upstream(_root):
        events.append(("source", "upstream"))
        return "0be0fc57112debc488b646202884547465d4a0fa"

    def check_fixed_orion(_root):
        events.append(("orion", "pinned"))
        return dict(orion_sources)

    def sha256_file(path, _deadline):
        events.append(("input_hash", path.name))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def memory_positions(n_windows: int, view_sets: dict[str, list[int]], series: str, count: int = 12):
        events.append(("memory", series))
        assert n_windows == 237 and count == 12
        memory_inputs.append(view_sets)
        return list(range(200, 212))

    h4 = SimpleNamespace(
        SERIES=SERIES,
        SERIES_SET=frozenset(SERIES),
        WINDOW_COUNT=237,
        TIME_WIDTH=28,
        TIME_STEP=7,
        PIXEL_WIDTH=240,
        PIXEL_STEP=60,
        MEMORY_COUNT=12,
        MEMORY_SEED=20261024,
        CANDIDATE_EXCLUSION=3,
        RunBlocked=RuntimeError,
        CACHE_ROOT=cache_root,
        UPSTREAM_ROOT=upstream_root,
        SOURCE_ROOT=tmp_path / "source",
        UPSTREAM_FULL_SHA="0be0fc57112debc488b646202884547465d4a0fa",
        _inventory_rows=inventory_rows,
        _check_fixed_upstream=check_fixed_upstream,
        _check_fixed_orion=check_fixed_orion,
        _load_pinned_fc=lambda: object(),
        _check_deadline=lambda _deadline: None,
        _sha256_file=sha256_file,
        _coarse_path=lambda series, root: root / "results" / "YAHOOA3" / series / f"{series}_agg.npy",
        fc_candidate_source_parity=candidates,
        memory_positions=memory_positions,
        memory_inputs=memory_inputs,
        events=events,
    )
    # The source paths mirror H4's fixed layout without opening any real inputs.
    for series in SERIES:
        target = upstream_root / "results" / "YAHOOA3" / series
        target.mkdir(parents=True)
        np.save(target / f"{series}_agg.npy", np.linspace(0.0, 1.0, 1680))

    def build_geometry(coarse: np.ndarray, n_windows: int, series: str, length: int):
        events.append(("geometry", series))
        assert coarse.shape == (1680,) and n_windows == 237 and length == 1680
        candidates_for_series = [10 * idx for idx in range(10)]
        view_sets = {
            "S10": candidates_for_series,
            "P5": [100, 110, 120, 130, 140],
            "UNIFORM10": [150, 155, 160, 165, 170, 175, 180, 185, 190, 195],
            "RANDOM10": [20, 30, 40, 50, 60, 70, 80, 90, 100, 110],
            "GREEDY": [25, 35, 45, 55, 65, 75, 85, 95, 105, 115],
        }
        possible = set(v for values in view_sets.values() for v in values)
        for anchor in candidates_for_series:
            possible.update(q for q in (anchor - 1, anchor + 1) if 0 <= q < n_windows)
        possible_sorted = sorted(possible)
        excluded = [i for i in range(n_windows) if any(abs(i - view) <= 3 for view in possible_sorted)]
        pool = [i for i in range(n_windows) if i not in set(excluded)]
        events.append(("policy_pool", series))
        return {
            "view_sets": view_sets,
            "possible_views": possible_sorted,
            "memory_exclusion": {
                "reference_union": possible_sorted,
                "excluded_indices": excluded,
                "eligible_pool": pool,
            },
        }

    policy = SimpleNamespace(build_geometry=build_geometry)
    return h4, policy, inventory, expected_hashes, events


def _seal(hashes: dict[str, str]) -> dict[str, Any]:
    source_hashes = {
        relative: hashlib.sha256((scoring.REPO_ROOT / relative).read_bytes()).hexdigest()
        for relative in scoring.SOURCE_PIN_PATHS
    }
    return {"expected_cache_sha256": hashes, "files": source_hashes}


def test_preflight_selects_common_m12_from_all_fixed_and_neighbor_views_after_all_geometry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4, policy, _inventory, hashes, events = _preflight_doubles(tmp_path)
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_get_h5_policy", lambda: policy)
    persisted: list[tuple[str, dict[str, Any]]] = []

    records = scoring.load_preflight(
        time.monotonic() + 30,
        _seal(hashes),
        on_record=lambda series, payload: persisted.append((series, payload)),
    )

    assert tuple(records) == SERIES
    assert all(record["memory"] == list(range(200, 212)) for record in records.values())
    assert all(record["upstream_revision"] == "0be0fc57112debc488b646202884547465d4a0fa" for record in records.values())
    assert all(record["orion_sources"] == h4._check_fixed_orion(h4.SOURCE_ROOT) for record in records.values())
    assert all(record["geometry"]["possible_views"] == record["geometry"]["memory_exclusion"]["reference_union"] for record in records.values())
    assert len(persisted) == len(SERIES)
    assert len(h4.memory_inputs) == len(SERIES)
    for series, view_set in zip(SERIES, h4.memory_inputs):
        assert list(view_set) == ["H5_all_fixed_and_K10_neighbors"]
        assert view_set["H5_all_fixed_and_K10_neighbors"] == records[series]["geometry"]["possible_views"]
    fc_positions = [i for i, event in enumerate(events) if event[0] == "fc"]
    pool_positions = [i for i, event in enumerate(events) if event[0] in {"policy_pool", "memory"}]
    geometry_positions = [i for i, event in enumerate(events) if event[0] == "geometry"]
    memory_positions = [i for i, event in enumerate(events) if event[0] == "memory"]
    assert len(fc_positions) == len(SERIES)
    assert max(fc_positions) < min(pool_positions)
    assert max(geometry_positions) < min(memory_positions)


def test_preflight_rejects_cache_hash_disagreement_before_geometry_or_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4, policy, _inventory, hashes, events = _preflight_doubles(tmp_path)
    hashes = dict(hashes)
    hashes[SERIES[0]] = "0" * 64
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_get_h5_policy", lambda: policy)
    persisted: list[Any] = []

    with pytest.raises(RuntimeError, match="cache"):
        scoring.load_preflight(
            time.monotonic() + 30,
            _seal(hashes),
            on_record=lambda *args: persisted.append(args),
        )

    assert persisted == []
    assert all(event[0] not in {"geometry", "memory"} for event in events)


def test_preflight_rejects_a_source_hash_mismatch_before_upstream_or_cache_reads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4, policy, _inventory, hashes, events = _preflight_doubles(tmp_path)
    seal = _seal(hashes)
    seal["files"] = dict(seal["files"])
    seal["files"][scoring.SOURCE_PIN_PATHS[0]] = "0" * 64
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_get_h5_policy", lambda: policy)
    persisted: list[Any] = []

    with pytest.raises(RuntimeError, match="source hash"):
        scoring.load_preflight(
            time.monotonic() + 30,
            seal,
            on_record=lambda *args: persisted.append(args),
        )

    assert events == []
    assert persisted == []


def test_preflight_rejects_corrupted_orion_source_before_inventory_or_private_input_reads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4, policy, _inventory, hashes, events = _preflight_doubles(tmp_path)

    def corrupted_orion(_root):
        events.append(("orion", "corrupt"))
        raise RuntimeError("pinned Orion source hash mismatch")

    h4._check_fixed_orion = corrupted_orion
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_get_h5_policy", lambda: policy)

    with pytest.raises(RuntimeError, match="Orion source hash mismatch"):
        scoring.load_preflight(time.monotonic() + 30, _seal(hashes))

    assert events == [("source", "upstream"), ("orion", "corrupt")]


def test_preflight_integrates_real_geometry_and_h4_memory_with_only_mock_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4 = _load_file(H4_DIR / "h4_cpu_harness.py", "h5_scoring_real_geometry_h4")
    cache_root = tmp_path / "cache"
    upstream_root = tmp_path / "VLM4TS"
    cache_root.mkdir()
    inventory: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for series in SERIES:
        cache_bytes = f"mock cache fixture only:{series}".encode()
        (cache_root / f"{series}.pt").write_bytes(cache_bytes)
        digest = hashlib.sha256(cache_bytes).hexdigest()
        hashes[series] = digest
        inventory[series] = {
            "cache": {"sha256": digest, "bytes": len(cache_bytes)},
            "tensors": {"large": {}, "mid": {}, "patch": {}},
        }
        coarse_path = upstream_root / "results" / "YAHOOA3" / series / f"{series}_agg.npy"
        coarse_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(coarse_path, np.linspace(0.0, 1.0, 1680, dtype=np.float64))

    h4.CACHE_ROOT = cache_root
    h4.UPSTREAM_ROOT = upstream_root
    h4._inventory_rows = lambda: inventory
    h4._check_fixed_upstream = lambda _root: h4.UPSTREAM_FULL_SHA
    h4.SOURCE_ROOT = tmp_path / "source"
    h4._check_fixed_orion = lambda _root: {
        "source_ref_not_repo_HEAD": "10b76ac4830af1750c67c85e002a0f36f4395807",
        "common_blob": "6d85c35e86fa4c2b617732a48d5a0e84c699b8b5",
        "contextual_blob": "e1f092a900b6468a9840b8fc9233aac67ea1d357",
        "empty_package_inits_verified": True,
    }
    h4._coarse_path = lambda series, root: root / "results" / "YAHOOA3" / series / f"{series}_agg.npy"
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)

    records = scoring.load_preflight(time.monotonic() + 30, _seal(hashes))

    assert tuple(records) == SERIES
    for series, record in records.items():
        assert record["geometry"]["memory_exclusion"]["memory_positions"] == record["memory"]
        assert len(record["memory"]) == 12
        assert record["nA"] == 25 and record["nB"] == 237 and record["T"] == 1680
    assert h4.MEMORY_SEED == 20261024


def test_runtime_checks_fixed_upstream_before_loading_h4_cpu_runtime(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    runtime = (object(), object(), object(), pathlib.Path("/unit/source"))
    h4 = SimpleNamespace(
        UPSTREAM_ROOT=pathlib.Path("/unit/upstream"),
        _check_fixed_upstream=lambda root: calls.append(f"check:{root}"),
        _load_cpu_scoring=lambda root: (calls.append(f"load:{root}") or runtime),
    )
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)

    assert scoring.load_runtime() == runtime
    assert calls == ["check:/unit/upstream", "load:/unit/upstream"]


def test_cache_validation_delegates_h4_shape_dtype_and_mask_contract(monkeypatch: pytest.MonkeyPatch):
    records = {series: {"series": series} for series in SERIES}
    runtime = ("torch", "model_utils", "evaluation", "src")
    deadline = 123.0
    expected = {series: {"cache_keys": ["large", "mid", "patch"]} for series in SERIES}
    calls: list[Any] = []
    h4 = SimpleNamespace(
        SERIES_SET=frozenset(SERIES),
        CACHE_ROOT=pathlib.Path("/mock/cache"),
        _validate_all_cache_tensors=lambda *args, **kwargs: (calls.append((args, kwargs)) or expected),
    )
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    callback = lambda series, payload: None

    assert scoring.validate_caches(records, runtime, deadline, callback) == expected
    args, kwargs = calls[0]
    assert args == (records, "torch", "model_utils", deadline)
    assert kwargs == {"cache_root": h4.CACHE_ROOT, "on_record": callback}


class _Tensor:
    def __init__(self, values: Any):
        self.values = np.asarray(values)

    @property
    def shape(self):
        return self.values.shape

    @property
    def dtype(self):
        return self.values.dtype

    def __array__(self, dtype=None):
        return np.asarray(self.values, dtype=dtype)

    def __getitem__(self, key):
        return _Tensor(self.values[key])

    def __add__(self, other):
        return _Tensor(self.values + np.asarray(other))

    def __truediv__(self, other):
        return _Tensor(self.values / other)

    def reshape(self, shape):
        return _Tensor(self.values.reshape(shape))

    def unsqueeze(self, axis: int):
        return _Tensor(np.expand_dims(self.values, axis))

    def squeeze(self, axis=None):
        return _Tensor(np.squeeze(self.values, axis=axis))

    def cpu(self):
        return self

    def numpy(self):
        return self.values.copy()

    def detach(self):
        return self

    def clone(self):
        return _Tensor(self.values.copy())


class _Functional:
    def interpolate(self, tensor: _Tensor, size: tuple[int, int], mode: str):
        assert mode == "bilinear"
        values = np.asarray(tensor)
        row_factor = size[0] // values.shape[-2]
        col_factor = size[1] // values.shape[-1]
        return _Tensor(np.repeat(np.repeat(values, row_factor, axis=-2), col_factor, axis=-1))


class _Torch:
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        self.loads: list[tuple[Any, Any]] = []
        self.nn = SimpleNamespace(functional=_Functional())

    def load(self, path, map_location: str, weights_only: bool):
        self.loads.append((map_location, weights_only))
        return self.payload

    def cat(self, tensors, dim: int):
        return _Tensor(np.concatenate([np.asarray(item) for item in tensors], axis=dim))

    def from_numpy(self, values):
        return _Tensor(values)

    def nan_to_num(self, tensor: _Tensor, nan: float, posinf: float, neginf: float):
        return _Tensor(np.nan_to_num(np.asarray(tensor), nan=nan, posinf=posinf, neginf=neginf))


class _ModelUtils:
    def few_shot(self, memory, query, names):
        assert len(names) == 1
        return query

    def harmonic_aggregation(self, shape, values, mask):
        return values.reshape(shape)

    def aggregate_anomaly_map(self, anomaly_map, percent: float):
        values = np.asarray(anomaly_map)
        count = math.ceil(percent * values.shape[0])
        return np.sort(values, axis=0)[-count:].mean(axis=0)


class _DriftingModelUtils(_ModelUtils):
    def __init__(self):
        self.calls = 0

    def few_shot(self, memory, query, names):
        self.calls += 1
        if self.calls > 3:
            return query + 1.0
        return query


def _score_payload() -> dict[str, Any]:
    def map_values(rows: list[int]) -> _Tensor:
        values = np.zeros((237, 225), dtype=np.float32)
        for row in rows:
            values[9, row * 15 : (row + 1) * 15] = 10.0
        return _Tensor(values)

    return {
        "cache": {
            "large": map_values([0, 1, 2]),
            "mid": map_values([0, 1, 2]),
            "patch": map_values([3, 4, 5]),
        },
        "lm": object(),
        "mm": object(),
    }


def test_scorer_scores_one_requested_view_and_keeps_map_first_fine_separate_from_branch_diagnostics(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4 = _load_file(H4_DIR / "h4_cpu_harness.py", "h5_scoring_test_h4")
    p0 = _load_file(P0_PATH, "h5_scoring_test_p0")
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_load_p0", lambda _h4: p0)
    blob = b"mock-only cache bytes; no private data"
    cache_path = tmp_path / f"{SERIES[0]}.pt"
    cache_path.write_bytes(blob)
    h4.CACHE_ROOT = tmp_path
    h4.UPSTREAM_ROOT = tmp_path / "VLM4TS"
    torch = _Torch(_score_payload())
    runtime = (torch, _ModelUtils(), object(), h4.UPSTREAM_ROOT / "src")
    record = {
        "series": SERIES[0],
        "T": 1680,
        "nB": 237,
        "memory": list(range(200, 212)),
        "geometry": {"possible_views": [9]},
        "cache_sha256_verified": hashlib.sha256(blob).hexdigest(),
        "cache_bytes_verified": len(blob),
    }

    scorer_fn = scoring.make_scorer(record, runtime, time.monotonic() + 30)
    output = scorer_fn(9)
    next_output = scorer_fn(10)

    assert set(output) == {"vector", "fine", "branches", "mask", "edge", "parity"}
    assert set(output["branches"]) == {"large", "mid", "patch"}
    assert output["vector"].shape == (240,)
    assert output["vector"].dtype == np.float32
    assert np.allclose(output["vector"], 6.0)
    assert output["fine"].shape == output["mask"].shape == output["edge"].shape == (1680,)
    assert all(values.shape == (1680,) for values in output["branches"].values())
    assert output["mask"].any() and np.isnan(output["fine"][~output["mask"]]).all()
    # Literal expectations from the mock maps and 16x repeat resize: fusion gives
    # top-quarter row mean 6, while separately aggregated branches each give 8.
    assert np.allclose(output["fine"][output["mask"]], 6.0)
    assert all(np.allclose(values[output["mask"]], 8.0) for values in output["branches"].values())
    pixel_positions = np.linspace(0, 14399, 1680)
    local_positions = pixel_positions - (9 * 60)
    expected_edge = 1.0 - np.minimum(local_positions, 239 - local_positions) / 119.5
    assert np.allclose(output["edge"][output["mask"]], expected_edge[output["mask"]], rtol=0, atol=0)
    assert np.isnan(output["edge"][~output["mask"]]).all()
    assert output["parity"]["view"] == 9
    assert output["parity"]["pass"] is True
    assert "vector" not in output["parity"]
    assert next_output["parity"]["view"] == 10
    assert next_output["parity"]["pass"] is True
    assert np.allclose(next_output["fine"][next_output["mask"]], 0.0)
    assert [item["view"] for item in scorer_fn.parity_records] == [9, 10]
    assert all(item["pass"] is True for item in scorer_fn.parity_records)
    assert torch.loads == [("cpu", True)]
    assert not any(key in output for key in ("cache", "cache_blob", "tokens"))


def test_scorer_fails_closed_and_records_failed_parity_when_explicit_map_path_drifts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4 = _load_file(H4_DIR / "h4_cpu_harness.py", "h5_scoring_drift_h4")
    p0 = _load_file(P0_PATH, "h5_scoring_drift_p0")
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_load_p0", lambda _h4: p0)
    blob = b"mock-only cache bytes; no private data"
    (tmp_path / f"{SERIES[0]}.pt").write_bytes(blob)
    h4.CACHE_ROOT = tmp_path
    h4.UPSTREAM_ROOT = tmp_path / "VLM4TS"
    torch = _Torch(_score_payload())
    runtime = (torch, _DriftingModelUtils(), object(), h4.UPSTREAM_ROOT / "src")
    record = {
        "series": SERIES[0],
        "T": 1680,
        "nB": 237,
        "memory": list(range(200, 212)),
        "geometry": {"possible_views": [9]},
        "cache_sha256_verified": hashlib.sha256(blob).hexdigest(),
        "cache_bytes_verified": len(blob),
    }

    scorer_fn = scoring.make_scorer(record, runtime, time.monotonic() + 30)
    with pytest.raises(h4.RunBlocked, match="large map parity failed"):
        scorer_fn(9)

    assert len(scorer_fn.parity_records) == 1
    assert scorer_fn.parity_records[0]["view"] == 9
    assert scorer_fn.parity_records[0]["pass"] is False


def test_scorer_rejects_cache_bytes_changed_after_preflight_before_torch_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    h4 = _load_file(H4_DIR / "h4_cpu_harness.py", "h5_scoring_cache_change_h4")
    p0 = _load_file(P0_PATH, "h5_scoring_cache_change_p0")
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_load_p0", lambda _h4: p0)
    blob = b"mock-only cache bytes; no private data"
    cache_path = tmp_path / f"{SERIES[0]}.pt"
    cache_path.write_bytes(blob)
    h4.CACHE_ROOT = tmp_path
    h4.UPSTREAM_ROOT = tmp_path / "VLM4TS"
    torch = _Torch(_score_payload())
    runtime = (torch, _ModelUtils(), object(), h4.UPSTREAM_ROOT / "src")
    record = {
        "series": SERIES[0],
        "T": 1680,
        "nB": 237,
        "memory": list(range(200, 212)),
        "geometry": {"possible_views": [9]},
        "cache_sha256_verified": hashlib.sha256(blob).hexdigest(),
        "cache_bytes_verified": len(blob),
    }
    scorer_fn = scoring.make_scorer(record, runtime, time.monotonic() + 30)
    cache_path.write_bytes(blob + b" changed")

    with pytest.raises(h4.RunBlocked, match="byte count changed"):
        scorer_fn(9)

    assert torch.loads == []
    assert len(scorer_fn.parity_records) == 1
    assert scorer_fn.parity_records[0]["pass"] is False

