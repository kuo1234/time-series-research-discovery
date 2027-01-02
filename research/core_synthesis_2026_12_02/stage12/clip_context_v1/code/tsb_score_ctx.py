"""Lab-only, one sealed series + method + seed + direction. See README.md."""
import json
from pathlib import Path

import numpy as np
from TSB_AD.evaluation.metrics import get_metrics, get_metrics_pred
from TSB_AD.utils.slidingWindows import find_length_rank

SPEC = json.loads(Path(__file__).with_name("tsb_protocol_ctx.json").read_text(encoding="utf-8"))


def _vector(values, length=None, *, binary=False):
    x = np.asarray(values)
    if (x.ndim != 1 or not x.size or (length is not None and x.size != length)
            or x.dtype.kind not in "biuf" or not np.isfinite(x).all()):
        raise ValueError("expected a nonempty, finite, aligned numeric vector")
    if binary and not np.isin(x, (0, 1)).all():
        raise ValueError("expected a binary mask")
    # The official range code expects signed differences at segment ends.
    out = np.asarray(x, dtype=np.int64 if binary else np.float64)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite after conversion")
    return out


def window_for(raw):
    """Compute once per sealed input, outside the detector."""
    x = _vector(raw)
    w = int(find_length_rank(x.reshape(-1, 1), rank=1))
    if w < 1:
        raise ValueError("invalid TSB-AD window")
    return w


def score_series(method, labels, window, curve, masks):
    """Return long-form rows. Supply three final binary masks keyed by float alpha.

    Use None for the FULL curve. The caller verifies score identity and alarm
    parity, attaches the series/model metadata and records any raised error.
    """
    method = SPEC["aliases"].get(method, method)
    if method not in SPEC["fixed_models"] + SPEC["learned_models"]:
        raise ValueError("unregistered method")
    if (curve is None) != (method in SPEC["no_continuous_score"]):
        raise ValueError("wrong curve availability for method")
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("invalid window")
    if set(masks) != set(SPEC["fixed_alphas"]):
        raise ValueError("incomplete or extra alpha")
    y = _vector(labels, binary=True)
    h = None if curve is None else _vector(curve, len(y))
    preds = {a: _vector(masks[a], len(y), binary=True) for a in SPEC["fixed_alphas"]}
    eligible = bool(y.min() != y.max())
    single = "NO_POSITIVE" if not y.any() else "NO_NEGATIVE"
    rows = []

    def emit(mode, values, *, alpha=None, skip=None):
        for metric in SPEC[mode]:
            value = None if skip else float(values[metric])
            status = skip or "OK"
            if value is not None and not np.isfinite(value):
                value = None
                status = "UNDEFINED"
            rows.append(dict(mode=mode, metric=metric, alpha=alpha, value=value, status=status))

    if h is None or not eligible:
        for mode in ("rank", "oracle"):
            emit(mode, None, skip="NO_CURVE" if h is None else single)
    else:
        result = get_metrics(h, y, slidingWindow=window, pred=None,
                             version=SPEC["version"], thre=SPEC["thre"])
        if set(result) != set(SPEC["rank"] + SPEC["oracle"]):
            raise ValueError("unexpected get_metrics keys")
        emit("rank", result)
        emit("oracle", result)

    for alpha, pred in preds.items():
        if not eligible:
            emit("fixed", None, alpha=alpha, skip=single)
            continue
        # With pred supplied, the official fixed API needs only score length.
        # A placeholder for FULL stays local to this call, never used for rank.
        size_ref = np.zeros(len(y), dtype=np.float64) if h is None else h
        with np.errstate(invalid="ignore", divide="ignore"):
            result = get_metrics_pred(size_ref, y, pred, slidingWindow=window)
        if set(result) != set(SPEC["fixed"]):
            raise ValueError("unexpected get_metrics_pred keys")
        emit("fixed", result, alpha=alpha)
    return rows
