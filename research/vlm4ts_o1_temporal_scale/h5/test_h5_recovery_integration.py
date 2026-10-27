"""End-to-end pure-mock integration for the separately sealed H5 recovery scorer.

This uses the unchanged P0 harness and real H4 projection code with an in-memory
CPU tensor double. It does not load a private cache, labels, or a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import time
from types import SimpleNamespace

import numpy as np
import pytest


HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SERIES = "A3Benchmark-TS2"


def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = _load(HERE / "h5_recovery_scoring.py", "h5_recovery_integration_scoring")
policy = _load(HERE / "h5_recovery_policy.py", "h5_recovery_integration_policy")
runner = _load(HERE / "h5_recovery_runner.py", "h5_recovery_integration_runner")
h4 = _load(HERE.parent / "h4" / "h4_cpu_harness.py", "h5_recovery_integration_h4")
p0 = _load(HERE.parent / "g2" / "g2_p0_harness.py", "h5_recovery_integration_p0")
numerics = _load(HERE / "h5_recovery_numerics.py", "h5_recovery_integration_numerics")


class _Tensor:
    def __init__(self, values):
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

    def unsqueeze(self, axis):
        return _Tensor(np.expand_dims(self.values, axis))

    def squeeze(self, axis=None):
        return _Tensor(np.squeeze(self.values, axis=axis))

    def cpu(self):
        return self

    def numpy(self):
        return self.values.copy()

    def detach(self):
        return self


def _bilinear_align_corners_false(tensor, size):
    """NumPy implementation of torch bilinear interpolate, NCHW, no antialias."""
    source = np.asarray(tensor)
    sh, sw = source.shape[-2:]
    oh, ow = size
    y = np.maximum((np.arange(oh) + 0.5) * sh / oh - 0.5, 0.0)
    x = np.maximum((np.arange(ow) + 0.5) * sw / ow - 0.5, 0.0)
    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (y - y0).reshape(1, 1, oh, 1)
    wx = (x - x0).reshape(1, 1, 1, ow)
    top_left = source[..., y0[:, None], x0[None, :]]
    top_right = source[..., y0[:, None], x1[None, :]]
    bottom_left = source[..., y1[:, None], x0[None, :]]
    bottom_right = source[..., y1[:, None], x1[None, :]]
    out = (top_left * (1 - wx) + top_right * wx) * (1 - wy)
    out += (bottom_left * (1 - wx) + bottom_right * wx) * wy
    return _Tensor(out)


class _Functional:
    @staticmethod
    def interpolate(value, size, mode, **_kwargs):
        assert mode == "bilinear"
        return _bilinear_align_corners_false(value, size)


class _Torch:
    def __init__(self, payload):
        self.payload = payload
        self.nn = SimpleNamespace(functional=_Functional())

    def load(self, _path, map_location, weights_only):
        assert map_location == "cpu" and weights_only is True
        return self.payload

    @staticmethod
    def from_numpy(value):
        return _Tensor(value)

    @staticmethod
    def nan_to_num(value, nan, posinf, neginf):
        return _Tensor(np.nan_to_num(np.asarray(value), nan=nan, posinf=posinf, neginf=neginf))

    @staticmethod
    def cat(values, dim):
        return _Tensor(np.concatenate([np.asarray(value) for value in values], axis=dim))


class _ModelUtils:
    def __init__(self, bad_value=None):
        self.bad_value = bad_value

    @staticmethod
    def few_shot(memory, query, names):
        assert len(names) == 1 and len(memory) == 1
        return query

    def harmonic_aggregation(self, shape, similarity, mask):
        support, _counts = numerics.mask_support(mask)
        values = np.asarray(similarity).reshape(shape)
        result = np.broadcast_to(values[:, :1, :1], shape).astype(values.dtype, copy=True)
        result[~np.broadcast_to(support, shape)] = np.nan
        if self.bad_value == "unexpected_inf":
            result[0, 0, 0] = np.inf
        elif self.bad_value == "unexpected_nan":
            result[0, 0, 0] = np.nan
        return _Tensor(result)

    @staticmethod
    def aggregate_anomaly_map(anomaly_map, top_percent):
        values = np.asarray(anomaly_map)
        count = max(1, int(np.ceil(values.shape[0] * top_percent)))
        return np.sort(values, axis=0)[-count:].mean(axis=0)


def _fixture(tmp_path, monkeypatch, *, bad_value=None):
    # Retain the actual fixed H4 geometry, P0 scorer and source hash contract;
    # redirect only the cache byte lookup to a temporary mock file.
    monkeypatch.setattr(scoring, "_get_h4", lambda: h4)
    monkeypatch.setattr(scoring, "_load_p0", lambda _h4: p0)
    monkeypatch.setattr(scoring, "_get_recovery_numerics", lambda: numerics)
    h4.CACHE_ROOT = tmp_path
    h4.UPSTREAM_ROOT = tmp_path / "unused-pinned-upstream-path"
    cache_path = tmp_path / f"{SERIES}.pt"
    cache_path.write_bytes(b"temporary synthetic cache placeholder")
    token = np.empty((237, 225), dtype=np.float64)
    for view in range(237):
        token[view, :] = 1.0 + view / 237.0
    cache = {name: _Tensor(token.copy()) for name in ("large", "mid", "patch")}
    # The pinned implementation transposes this 0..224 token-ID list and
    # checks idx+1, so only the terminal output cell is unsupported.
    mask = _Tensor(np.arange(225, dtype=np.int64).reshape(225, 1))
    payload = {"cache": cache, "lm": mask, "mm": mask}
    torch = _Torch(payload)
    model_utils = _ModelUtils(bad_value)
    runtime = (torch, model_utils, object(), h4.UPSTREAM_ROOT / "src")
    record = {
        "series": SERIES,
        "T": 1680,
        "nB": 237,
        "memory": list(range(200, 212)),
        "geometry": {"possible_views": list(range(9, 17))},
        "cache_sha256_verified": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "cache_bytes_verified": cache_path.stat().st_size,
    }
    return cache_path, record, runtime


def test_full_recovery_scorer_payload_and_runner_parity_use_actual_p0_and_h4(
    tmp_path, monkeypatch,
):
    _cache_path, record, runtime = _fixture(tmp_path, monkeypatch)
    scorer = scoring.make_scorer(record, runtime, time.monotonic() + 60)
    checked_payloads = []
    views = list(range(9, 17))
    for view in views:
        raw = scorer(view)
        checked = policy._validate_payload(
            raw,
            view,
            {"masks": {view: raw["mask"]}, "n_windows": 237},
            1680,
        )
        checked_payloads.append(checked)
        assert np.isfinite(checked["vector"]).all()
        assert np.isfinite(checked["fine"][checked["mask"]]).all()
        assert checked["diagnostic_mask"].any()
        assert np.count_nonzero(checked["diagnostic_mask"]) < np.count_nonzero(checked["mask"])
        for branch in checked["branches"].values():
            assert np.isfinite(branch[checked["diagnostic_mask"]]).all()
            assert np.isnan(branch[~checked["diagnostic_mask"]]).all()

    parity = runner._check_scorer_parity(scorer, SERIES, views, views)
    assert parity["checks"] == 8
    assert [item["view"] for item in parity["records"]] == views
    for item in parity["records"]:
        assert item["pass"] is True
        assert len(item["checks"]) == 7
        assert all(check["pass"] is True for check in item["checks"].values())
        assert item["checks"]["branch_large_before_fusion"]["support_exact"] is True
        assert item["checks"]["branch_large_before_fusion"]["finite_count"] == 224
        assert item["diagnostic_support"]["common_time"]["valid_count"] < np.count_nonzero(
            checked_payloads[0]["mask"]
        )


@pytest.mark.parametrize("bad_value", ["unexpected_inf", "unexpected_nan"])
def test_full_recovery_scorer_blocks_unexpected_raw_nonfinite_before_policy(
    tmp_path, monkeypatch, bad_value,
):
    _cache_path, record, runtime = _fixture(tmp_path, monkeypatch, bad_value=bad_value)
    scorer = scoring.make_scorer(record, runtime, time.monotonic() + 60)
    with pytest.raises(h4.RunBlocked, match="raw map parity/support failed"):
        scorer(9)
    assert len(scorer.parity_records) == 1
    failed = scorer.parity_records[0]
    assert failed["pass"] is False
    assert failed["checks"]["branch_large_before_fusion"]["pass"] is False
