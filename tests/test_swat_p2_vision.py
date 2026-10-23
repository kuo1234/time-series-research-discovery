import json

import numpy as np
import pytest

from tools.swat_p2_vision import (
    _Ledger,
    normalize_feature,
    pool_patch_tokens,
    render_pair,
    score_joint,
    tensor_from_image,
)


def test_renderer_keeps_joint_channel_panels_and_full_height_geometry():
    pair = np.zeros((224, 2), dtype=np.float32)
    pair[:, 1] = 1.0
    center = np.array([0.0, 0.0])
    half = np.array([1.0, 1.0])

    joint = np.asarray(render_pair(pair, center, half, layout="joint"))
    # FIT101 stays in the upper panel; LIT101 stays in the lower panel.
    assert np.any(joint[56, :, :] <= 20)
    assert np.any(joint[125, :, :] <= 20)
    assert np.all(joint[112, :, :] == 255)

    full = np.asarray(render_pair(pair, center, half, layout="independent_full"))
    assert np.any(full[27, :, :] <= 20)
    assert np.any(full[112, :, :] <= 20)


def test_independent_half_draws_one_channel_and_tensor_is_rgb_float32_unit_range():
    pair = np.column_stack((np.zeros(224), np.ones(224)))
    image = render_pair(pair, [0, 0], [1, 1], layout="independent_half", channel=1)
    pixels = np.asarray(image)
    assert np.all(pixels[:112] == 255)
    assert np.any(pixels[112:] <= 20)
    tensor = tensor_from_image(image)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == np.float32
    assert tensor.min() == pytest.approx(20.0 / 255.0)
    assert tensor.max() == 1.0


def test_patch_pooling_requires_196_tokens_and_returns_unit_descriptor():
    tokens = np.ones((196, 8), dtype=np.float32)
    descriptors = pool_patch_tokens(tokens, layout="joint")
    assert len(descriptors) == 2
    assert all(np.linalg.norm(item) == pytest.approx(1.0) for item in descriptors)
    with pytest.raises(ValueError, match="196"):
        pool_patch_tokens(np.ones((197, 8)), layout="joint")
    with pytest.raises(ValueError, match="zero or nonfinite"):
        normalize_feature(np.zeros(8))


def test_joint_and_independent_scorers_use_the_frozen_reference_matching():
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    query = (e1, e1)
    refs = [(e1, e2), (e2, e1)]
    # Shared tuples each mismatch one channel; independent nearest neighbors
    # can match each channel against a different reference.
    assert score_joint(query, refs) == pytest.approx(0.5)
    assert score_joint(query, refs, independent=True) == pytest.approx(0.0)


def test_ledger_is_write_ahead_and_failed_attempts_remain_charged(tmp_path):
    path = tmp_path / "resources" / "ledger.json"
    ledger = _Ledger(path, cap=3)
    ledger.before_attempt("J-joint", 2, 20)
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    assert snapshot["image_equivalents"] == 2
    assert snapshot["attempts"][0]["status"] == "attempt_started"
    ledger.finish_attempt("failed")
    with pytest.raises(RuntimeError, match="cap"):
        ledger.before_attempt("J-joint", 2, 20)
    assert json.loads(path.read_text(encoding="utf-8"))["image_equivalents"] == 2
