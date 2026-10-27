from __future__ import annotations

import importlib.util
import pathlib
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = _load(HERE / "h5_recovery_scoring.py", "h5_recovery_scoring_test")
numerics = _load(HERE / "h5_recovery_numerics.py", "h5_recovery_numerics_scoring_test")
p0 = _load(HERE.parent / "g2" / "g2_p0_harness.py", "h5_recovery_original_p0_test")
runner = _load(HERE / "h5_recovery_runner.py", "h5_recovery_runner_json_test")


class _Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def __getitem__(self, key):
        return _Tensor(self.values[key])

    def __add__(self, other):
        return _Tensor(self.values + _array(other))

    def __truediv__(self, other):
        return _Tensor(self.values / other)

    def reshape(self, shape):
        return _Tensor(self.values.reshape(shape))

    def unsqueeze(self, dim):
        return _Tensor(np.expand_dims(self.values, axis=dim))

    def squeeze(self, dim=None):
        return _Tensor(np.squeeze(self.values, axis=dim))

    def cpu(self):
        return self

    def numpy(self):
        return np.array(self.values, copy=True)


def _array(value):
    return value.values if isinstance(value, _Tensor) else np.asarray(value)


class _Functional:
    @staticmethod
    def interpolate(value, size, mode):
        assert mode == "bilinear"
        data = _array(value)
        return _Tensor(np.repeat(np.repeat(data, size[0] // data.shape[-2], axis=-2), size[1] // data.shape[-1], axis=-1))


class _Torch:
    nn = SimpleNamespace(functional=_Functional())

    @staticmethod
    def from_numpy(value):
        return _Tensor(value)

    @staticmethod
    def nan_to_num(value, nan, posinf, neginf):
        return _Tensor(np.nan_to_num(_array(value), nan=nan, posinf=posinf, neginf=neginf))

    @staticmethod
    def cat(values, dim):
        return _Tensor(np.concatenate([_array(value) for value in values], axis=dim))


class _ModelUtils:
    def few_shot(self, memory, query, names):
        assert len(names) == 1
        return _Tensor(np.ones_like(_array(query), dtype=np.float64))

    def harmonic_aggregation(self, shape, values, mask):
        support, _counts = numerics.mask_support(mask)
        branch = np.broadcast_to(support, shape).astype(np.float64).copy()
        branch[~np.broadcast_to(support, shape)] = np.nan
        return _Tensor(branch)

    def aggregate_anomaly_map(self, anomaly_map, top_percent):
        values = np.asarray(anomaly_map)
        count = int(np.ceil(top_percent * values.shape[0]))
        return np.sort(values, axis=0)[-count:].mean(axis=0)


def test_explicit_path_matches_original_p0_fuse_then_sanitize_with_expected_mask_nan():
    lm = _Tensor(np.array([[*range(169)]]))
    mm = _Tensor(np.array([[*range(196)]]))
    cache = {key: _Tensor(np.ones((2, 225), dtype=np.float64)) for key in ("large", "mid", "patch")}
    model_utils = _ModelUtils()
    torch = _Torch()

    original = p0.score_windows(
        {key: value for key, value in cache.items()}, lm, mm, [0], [1], torch, model_utils, cls="A3Benchmark-TS2",
    )
    branches, before_resize, explicit = scoring._explicit_p0_path(
        cache, {"lm": lm, "mm": mm}, [0], 1, "A3Benchmark-TS2", torch, model_utils,
    )

    assert np.isfinite(original).all()
    assert np.array_equal(original, explicit)
    assert np.isfinite(before_resize).all()
    expected_lm, _ = numerics.mask_support(lm)
    expected_mm, _ = numerics.mask_support(mm)
    assert np.array_equal(np.isfinite(branches["large"][0]), expected_lm)
    assert np.array_equal(np.isfinite(branches["mid"][0]), expected_mm)
    assert not expected_lm[14, 14]
    assert before_resize[0, 0, 14, 14] == 0.0


def test_diagnostic_support_evidence_is_aggregate_and_runner_json_safe():
    common_time = np.array([True, False, True, False], dtype=bool)
    columns = np.array([True, True, False, False], dtype=bool)
    evidence = {
        "common_time": scoring._support_summary(common_time),
        "branch_valid_columns": {"large": scoring._support_summary(columns)},
    }
    assert evidence["common_time"]["valid_count"] == 2
    assert evidence["branch_valid_columns"]["large"]["valid_count"] == 2
    assert len(evidence["common_time"]["mask_sha256"]) == 64
    assert runner._json_safe({"diagnostic_support": evidence}) == {"diagnostic_support": evidence}
