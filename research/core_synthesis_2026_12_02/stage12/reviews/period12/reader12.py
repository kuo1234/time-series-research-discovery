"""Locked PERIOD12 predictions. Exactly one input, the ViT similarity array."""

import alternatives as alt
import numpy as np
import reader11 as old
from reader11 import REPS, check


def fill(a, b):
    return np.where(a > 0, a, b)


def predict(x):
    check(
        x.ndim == 4
        and x.shape[1:] == (len(REPS), 3, 144)
        and len(x) > 0
        and np.isfinite(x).all()
        and np.max(abs(x)) <= 1.0001,
        "curves",
    )
    curves = {r: x[:, i] for i, r in enumerate(REPS)}
    out = {}
    parts = {}
    for r, v in curves.items():
        # Exact earlier QR QD and the SVD-based exploratory reader on identical images.
        q = old.fit(v, 0.25)[0]
        out[r + ".QD"] = fill(q, old.dip(v))
        top = alt.gated(alt.harmonic(v), mode=True)
        period, strength = alt.common_peak(v, 0.9)
        peak = np.where(strength >= 0.55, period, 0.0)
        b = fill(top, peak)
        out[r + ".new"] = alt.switch(b, alt.odd(v, b), 6)
        parts[r] = (top, peak, b)
        if r in ("N6", "N12"):
            out[r + ".Q"] = q
            out[r + ".top"] = top
            out[r + ".base"] = b
    out["Nmix.QD"] = old.combine(
        out["N12.QD"], np.column_stack([out[r + ".QD"] for r in ("N3", "N6", "N9")])
    )
    top, _, b = parts["N6"]
    a = out["N6.new"]
    for r in ("N3", "N9", "N12"):
        # One role at a time. Always interrogate the assistant at the anchor's period.
        out["odd." + r] = alt.switch(b, alt.odd(curves[r], b), 6)
        joint = fill(top, parts[r][1])
        out["peak." + r] = alt.switch(joint, alt.odd(curves["N6"], joint), 6)
    for r in ("X4", "N3", "N9", "N12"):
        out["fill." + r] = fill(a, out[r + ".new"])
    c1, c2, c3 = alt.odd(curves["N6"], b, shape=True).T
    out["shape.N6"] = np.where((c2 > 0.10 * c1) & (abs(c3) < 0.10 * c1), a, b)
    # This second shape test deliberately uses the final N6 answer, as in reconcile.py.
    c1, c2, c3 = alt.odd(curves["N6"], a, shape=True).T
    other = out["N12.new"]
    longer = (a > 0) & (abs(other - 2 * a) <= 0.10 * a)
    out["long.N12"] = np.where(
        longer & (other >= 400) & (c2 > 0.10 * c1) & (abs(c3) < 0.10 * c1), other, a
    )
    check(
        len(out) == 51 and all(np.isfinite(p).all() for p in out.values()),
        "predictions",
    )
    check(np.array_equal(out["odd.N9"] > 0, a > 0), "N9 changed coverage")
    return out
