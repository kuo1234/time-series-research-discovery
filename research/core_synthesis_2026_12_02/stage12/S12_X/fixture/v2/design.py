"""S12-X fixture v2 design. NumPy only; imports the unchanged v1 generator.

series(p, noise) -> list of (name, role, kind, meta, Sample). Roles:
  R / C   stable-normal reference bank (8) / threshold calibration (4) (regime S)
  RJ / CJ jittered-normal reference bank / calibration (regime J, sensitivity)
  E       evaluation on new seeds: normal, jitter, rotation, phasejump, swap.
Seeds are disjoint across roles. normal seeds 7000/7001 are the matched controls
of swap/rotation/phasejump (same seed, phase, noise realization).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fixture import Sample, generate, parts  # noqa: E402

PERIODS, NOISES, EVENTS, CYCLES = (120, 240), (.03, .15, .30), (4, 6, 8), 14


def phases(p):
    return 0, round(.37*p)


def phasejump(*, period, phase, noise, seed, event_cycle, cycles=CYCLES):
    """Permanent phase jump of one stage at the start of cycle e (ABCD|BCDA...).

    Seamless because every stage starts and ends on a flat zero band. In
    sequence terms this equals deleting one A stage once; labelled normal.
    """
    clean = generate("swap", period=period, cycles=cycles+1, phase=phase, noise=0,
                     seed=seed, event_cycle=event_cycle, control=True)
    t, b, a = cycles*period, event_cycle*period-phase, parts(period)[0]
    x = np.r_[clean.x[:b], clean.x[b+a:a+t]]
    x = x + np.random.default_rng(seed).normal(0, noise, t)
    e = clean.boundaries
    e = np.r_[e[e <= b], e[e > b+a]-a]
    return Sample(x, np.zeros(t, bool), period, e[e <= t], None)


def series(p, noise):
    out = []

    def add(role, kind, seed, phase, e=None):
        cfg = dict(period=p, noise=noise, seed=seed, phase=phase)
        if kind == "phasejump":
            s = phasejump(event_cycle=e, **cfg)
        else:
            s = generate("swap" if kind == "normal" else kind, control=kind == "normal",
                         event_cycle=e, **cfg)
        name = f"P{p}_n{noise:.2f}_{role}_{kind}_s{seed}_ph{phase}" + (f"_e{e}" if e else "")
        out.append((name, role, kind, dict(cfg, event_cycle=e), s))

    # Windows start every 60 points, so a series only shows the alignment
    # class phase mod 60. R covers 8 classes (every 7.5 points); C uses 4
    # other classes so calibration sees the same misalignment as new data.
    # (Attempt 1 gave C the same phases as R; see REPORT.)
    for k in range(8):
        ph = (round(7.5*k+3)+60*(k % (p//60))) % p
        add("R", "normal", 1000+k, ph)
        add("RJ", "jitter", 3000+k, ph)
    for k in range(4):
        ph = (7+15*k+60*(k % (p//60))) % p
        add("C", "normal", 2000+k, ph)
        add("CJ", "jitter", 4000+k, ph)
    for ph in phases(p):
        for seed in (7000, 7001, 5000, 5001, 5002, 5003):
            add("E", "normal", seed, ph)
        for seed in range(6000, 6006):
            add("E", "jitter", seed, ph)
        for seed in (7000, 7001):
            for e in EVENTS:
                for kind in ("swap", "rotation", "phasejump"):
                    add("E", kind, seed, ph, e)
    return out


def cycles(s):
    """Complete oracle cycles as (start, [A,B,C,D] spans)."""
    out = []
    for a, b in zip(s.boundaries, s.boundaries[1:]):
        n = np.cumsum([0]+parts(int(b-a)))+a
        out.append((int(a), [(int(n[i]), int(n[i+1])) for i in range(4)]))
    return out


if __name__ == "__main__":
    for p in PERIODS:
        for noise in NOISES:
            rows = series(p, noise)
            names = [r[0] for r in rows]
            assert len(names) == len(set(names)) == 84
            byname = {r[0]: r[4] for r in rows}
            for name, role, kind, cfg, s in rows:
                assert len(s.x) == CYCLES*p and np.isfinite(s.x).all()
                if kind in ("swap", "rotation", "phasejump"):
                    ctrl = byname[f"P{p}_n{noise:.2f}_E_normal_s{cfg['seed']}_ph{cfg['phase']}"]
                    b = cfg["event_cycle"]*p-cfg["phase"]
                    assert np.array_equal(s.x[:b], ctrl.x[:b])
                    if kind == "swap":
                        assert s.event[0] == b+parts(p)[0]
                        assert b in ctrl.boundaries
                    if kind == "phasejump":
                        a = parts(p)[0]
                        clean = generate("swap", control=True, noise=0, cycles=CYCLES+1,
                                         **{k: cfg[k] for k in ("period", "seed", "phase")})
                        noise_x = s.x-np.r_[clean.x[:b], clean.x[b+a:a+CYCLES*p]]
                        assert np.allclose(noise_x, ctrl.x-generate(
                            "swap", control=True, noise=0, **{k: cfg[k] for k in ("period", "seed", "phase")}).x)
                        # Seam: value and slope continuous in the clean signal.
                        z = np.r_[clean.x[:b], clean.x[b+a:a+CYCLES*p]]
                        assert abs(z[b]-z[b-1]) < 1e-12 and abs(z[b+1]-z[b]) < 1e-12
                for start, spans in cycles(s):
                    assert spans[0][0] == start and spans[-1][1] <= len(s.x)
    print("design ok")
