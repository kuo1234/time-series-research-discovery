"""Post hoc PERIOD11 diagnostics and optional exposed last-layer controls."""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np

import alternatives as alt
from independent import agrees, check, peaks
from portable import design
from study import Study, ci, hit, n, write

THRESHOLDS = (0.45, 0.50, 0.55, 0.60, 0.70)
CUTS = (4, 5, 6, 8, 10)


def fallback(primary, secondary):
    return np.where(primary > 0, primary, secondary)


def prepare(x):
    fit = alt.harmonic(x)
    q = alt.gated(fit)
    top = alt.gated(fit, mode=True)
    d = peaks(x)[0]
    peak, strength = alt.common_peak(x, 0.9)
    return q, top, d, peak, strength


def probe(x, parts, extended=False):
    q, top, d, peak, strength = parts
    orig = fallback(q, d)
    out = {"QD": orig, "Q": q, "top": top, "topD": fallback(top, d)}
    for threshold in THRESHOLDS:
        h = np.where(strength >= threshold, peak, 0.0)
        b = fallback(top, h)
        z = alt.odd(x, b)
        out[f"h{threshold}"] = h
        out[f"top_h{threshold}"] = b
        for cut in CUTS:
            out[f"top_h{threshold}_odd{cut}"] = alt.switch(b, z, cut)
        if threshold == 0.55:
            c1, c2, c3 = alt.odd(x, b, shape=True).T
            for cutoff in (0.05, 0.10, 0.15, 0.20):
                permit = (c2 > cutoff * c1) & (np.abs(c3) < cutoff * c1)
                out[f"shape{cutoff}"] = np.where(permit, alt.switch(b, z, 6), b)
            out["no_refine"] = alt.switch(fallback(q, h), alt.odd(x, fallback(q, h)), 6)
            out["reverse"] = alt.switch(
                fallback(h, top), alt.odd(x, fallback(h, top)), 6
            )
            out["keep_dip"] = fallback(alt.switch(b, z, 6), d)
            out["dip_before_peak"] = alt.switch(
                fallback(fallback(top, d), h),
                alt.odd(x, fallback(fallback(top, d), h)),
                6,
            )
            out["no_peak"] = alt.switch(top, alt.odd(x, top), 6)
    if extended:
        extra, _ = alt.variants(x)
        out.update(extra)
        for rho in [0, 0.5, 0.9, 1]:
            guess, s = alt.common_peak(x, rho)
            for thresh in [0.3, 0.4, 0.5, 0.55, 0.6, 0.7]:
                out[f"rho{rho}_{thresh}"] = fallback(
                    top, np.where(s >= thresh, guess, 0)
                )
    return out


def old_data(folder, packs, out):
    """LUDB 1.0.1, Kalyakulina et al., PhysioNet, https://doi.org/10.13026/eegm-h675, ODC-By 1.0."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "review10"))
    from period_audit import real, synthetic

    ecg, groups, rr, _ = real(packs)
    records = []
    for name, x, w, t, _ in [
        *synthetic(folder),
        ("LUDB", ecg, groups, np.where(groups == "stable", rr, np.nan), None),
    ]:
        pos = np.isfinite(t)
        neg = np.isin(w, design.NEG)
        systems = probe(x, prepare(x))
        base = hit(systems["QD"], t)
        for key, v in systems.items():
            good = hit(v, t)
            records.append(
                dict(
                    data=name,
                    method=key,
                    count=n(pos),
                    D10=n(good),
                    D5=n(hit(v, t, 20)),
                    D2=n(hit(v, t, 50)),
                    gain=n(good & ~base),
                    loss=n(base & ~good),
                    rejected=n(pos & (v == 0)),
                    near=n(good & (t <= 48)),
                    weak=n(good & (w == "weak")),
                    low=n(good & (w == "low")),
                    n_neg=n(neg),
                    neg=n(neg & (v > 0)),
                    other=n(~(pos | neg) & (v > 0)),
                    **{k: n((w == k) & (v > 0)) for k in design.NEG},
                )
            )
    write(out / "exposed.csv", records)


def stress(study, parts, systems):
    records = []
    z = study.D
    t = study.t
    layers = ["N6", "N12"]
    for r in layers:
        q, top, _d, peak, strength = parts[r]
        b = fallback(top, np.where(strength >= 0.55, peak, 0))
        value = systems[r]
        orig = study.layers[r]
        ix = study.reps.index(r)
        stat = alt.odd(study.x[:, ix], b).min(1)
        for i in np.where((z & ~hit(value, t)) | (study.neg & (value > 0)))[0]:
            records.append(
                {
                    "layer": r,
                    "index": i,
                    "wave": study.w[i],
                    "block": study.b[i],
                    "sigma": study.s[i],
                    "target": round(t[i], 5) if z[i] else "",
                    "QD": orig[i],
                    "q": q[i],
                    "top": top[i],
                    "peak": peak[i],
                    "support": round(strength[i], 6),
                    "odd_min": round(stat[i], 5),
                    "final": value[i],
                }
            )
    write(study.out / "errors.csv", records)
    details = []
    for r in layers:
        q, top, _d, peak, strength = parts[r]
        b = fallback(top, np.where(strength >= 0.55, peak, 0))
        for name, p in [
            ("QD", study.layers[r]),
            ("Q", q),
            ("top", top),
            ("peak", b),
            ("odd", systems[r]),
        ]:
            for key, mask in [
                ("all", z),
                ("near", study.near),
                ("long", z & (t >= 120)),
                ("weak_long", z & (t >= 120) & (study.w == "weak")),
                ("weak_short", z & (t < 64) & (study.w == "weak")),
                ("low_quiet", z & (study.s == 0.06) & (study.w == "low")),
                ("low_noisy", z & (study.s == 0.24) & (study.w == "low")),
                ("B0", study.B & (study.a == 0)),
                ("B015", study.B & (study.a == 0.15)),
            ]:
                details.append(
                    {
                        "layer": r,
                        "method": name,
                        "group": key,
                        "count": n(mask),
                        "hit": n(mask & hit(p, t)),
                        "wrong": n(mask & (p > 0) & ~hit(p, t)),
                        "reject": n(mask & (p == 0)),
                        "half": n(mask & hit(2 * p, t)),
                        "gain": n(mask & hit(p, t) & ~hit(study.layers[r], t)),
                        "loss": n(mask & ~hit(p, t) & hit(study.layers[r], t)),
                        "over_peak": n(mask & hit(p, t) & ~hit(b, t)),
                        "lost_vs_peak": n(mask & ~hit(p, t) & hit(b, t)),
                    }
                )
    write(study.out / "steps.csv", details)


def comparisons(study, systems, roles):
    ref = study.layers
    pairs = [
        ("Nmix-QD", "N12-QD", study.y["Nmix.QD"], ref["N12"]),
        ("N6-QD", "N12-QD", ref["N6"], ref["N12"]),
        ("N6-QD", "Nmix-QD", ref["N6"], study.y["Nmix.QD"]),
        ("N6-new", "N6-QD", systems["N6"], ref["N6"]),
        ("N6-new", "N12-new", systems["N6"], systems["N12"]),
        ("N6/N6/N9", "N6-new", roles["N6/N6/N9"], systems["N6"]),
        ("N6|N12", "N6-new", roles["N6|N12"], systems["N6"]),
        ("N6|X4", "N6-new", roles["N6|X4"], systems["N6"]),
        *[
            (r + "-Q", r + "-H", study.y[r + ".Q"], study.y[r + ".H"])
            for r in study.reps
        ],
    ]
    for left, right, v, u in pairs:
        a, b = hit(v, study.t), hit(u, study.t)
        for name, flag in [
            ("all", study.D),
            ("near", study.near),
            ("rest", study.D & ~study.near),
            *[(w, study.D & (study.w == w)) for w in design.WAVES],
        ]:
            plus = flag & a & ~b
            minus = flag & b & ~a
            delta = study.block_sum(plus) - study.block_sum(minus)
            lo, hi = ci(delta)
            yield {
                "left": left,
                "right": right,
                "group": name,
                "n": n(flag),
                "gain": n(plus),
                "loss": n(minus),
                "from_reject": n(plus & (u == 0)),
                "from_error": n(plus & (u > 0)),
                "new_wrong": n(flag & (u == 0) & (v > 0) & ~a),
                "lost_to_reject": n(minus & (v == 0)),
                "lost_to_error": n(minus & (v > 0)),
                "positive_blocks": n(delta > 0),
                "negative_blocks": n(delta < 0),
                "low_pp": lo if name == "all" else "",
                "high_pp": hi if name == "all" else "",
            }


def explore(study):
    systems, parts, probes, gate = {}, {}, {}, {}
    for i, r in enumerate(study.reps):
        x = study.x[:, i]
        parts[r] = prepare(x)
        q, top, d, p, s = parts[r]
        check(np.array_equal(fallback(q, d), study.layers[r]), "QD replay " + r)
        b = fallback(top, np.where(s >= 0.55, p, 0))
        systems[r] = alt.switch(b, alt.odd(x, b), 6)
        raw = study.diag["pq"][:, i]
        score = study.diag["sq"][:, i]
        for label, mask in [
            ("full_only", score[:, 0] >= 0.5),
            ("no_R2", agrees(raw)),
            ("no_agree", score.min(1) >= 0.5),
            ("none", np.ones(len(q), bool)),
        ]:
            gate[r + "." + label] = np.where(mask, raw[:, 0], 0)
        if r in ["N6", "N12", "N9", "X6", "X7", "X1", "N3"]:
            results = probe(x, parts[r], extended=r in ("N6", "N12"))
            check(np.array_equal(systems[r], results["top_h0.55_odd6"]), "proposal")
            probes.update({r + "." + k: v for k, v in results.items()})
    study.export("gate_relax.csv", gate)
    study.complement(systems, "new")
    study.export("new.csv", systems)
    study.export("sweep.csv", probes)
    stress(study, parts, systems)
    roles = {}
    for r, s in product(["N6", "N9", "N12"], repeat=2):
        top = parts[r][1]
        p, u = parts[s][-2:]
        b = fallback(top, np.where(u >= 0.55, p, 0))
        votes = []
        for a in ["N6", "N9", "N12"]:
            v = alt.odd(study.x[:, study.reps.index(a)], b)
            votes.append(v.min(1))
            roles[f"{r}/{s}/{a}"] = alt.switch(b, v, 6)
        for k in [1, 2, 3]:
            roles[f"{r}/{s}/votes{k}"] = np.where(
                (b <= 300) & ((np.array(votes) >= 6).sum(0) >= k), 2 * b, b
            )
    for r in ["N6", "N12"]:
        for s in study.reps:
            if s != r:
                roles[r + "|" + s] = fallback(systems[r], systems[s])
    study.export("roles.csv", roles)
    write(study.out / "comparisons.csv", comparisons(study, systems, roles))
    held = {}
    for r in ["N6", "N12"]:
        grid = {
            k: v
            for k, v in probes.items()
            if k.startswith(r + ".top_h") and "_odd" in k
        }
        # If the baseline has no false alarms on the training blocks, abstain
        # from this search and retain it when the entire grid exceeds the cap.
        grid["baseline"] = study.layers["N12"]
        held.update(study.folds(grid, "tune_" + r))
    held.update(study.folds({**systems, "baseline": study.layers["N12"]}, "layer"))
    study.export("selected.csv", held)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--history", nargs=2, type=Path, metavar=("S12_R", "LUDB_PACKS"))
    args = ap.parse_args()
    data = Study(args.pack, args.out)
    data.primary()
    data.votes()
    explore(data)
    if args.history:
        old_data(*args.history, data.out)
    print(data.official["primary"])
