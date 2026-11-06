"""Synthetic data generator for CPD (Conditional Phase Density) P0 CPU pilot.
Strictly synthetic CPU-only: no real data, no GPU, no CLIP weights, no benchmark labels.
Generates 7 counterexample / scenario families:
1. pure_phase: identical shape, forbidden phase (shape dist ~ 0).
2. multimodal_normal: bimodal normal phases (0 and pi), including 50/50 and 95/5 modes.
3. phase_drift: normal series with gradual phase drift / period misestimation.
4. phase_independent: normal shapes uniformly distributed across phases.
5. sparse_correlated: few cycles, highly correlated overlapping windows.
6. contaminated_reference: reference bank containing repeated anomalous shapes.
7. point_vs_contextual: trade-off between point spikes and contextual phase anomalies.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class SyntheticSeries:
    scenario: str
    seed: int
    t: np.ndarray             # (T,)
    x: np.ndarray             # (T,) raw time series
    labels: np.ndarray        # (T,) 0 = normal, 1 = anomaly
    anomaly_type: np.ndarray  # (T,) string or int code
    period: float             # nominal ground truth period
    estimated_period: float   # estimated period (via ACF or intentionally misestimated)
    metadata: Dict            # additional scenario-specific attributes


def estimate_period_acf(x: np.ndarray, min_lag: int = 4, max_lag: int = 240) -> float:
    """Standard ACF peak detection on detrended signal."""
    y = x - np.mean(x)
    n = len(y)
    f = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:max_lag + 1]
    if ac[0] <= 1e-12:
        return float(min_lag)
    ac = ac / ac[0]
    cand = [l for l in range(min_lag, max_lag) if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > 0.15]
    if not cand:
        return float(min_lag)
    # pick lag with highest ACF
    best_lag = max(cand, key=lambda l: ac[l])
    return float(best_lag)


def make_pure_phase_scenario(seed: int, T: int = 1680, P: int = 48) -> SyntheticSeries:
    """Scenario 1: Pure Phase Anomaly.
    Identical periodic shape (e.g. asymmetrical shark-fin pulse) during normal and anomaly.
    Normal: pulse appears strictly at phase 0.
    Anomaly: exact same pulse appears at phase pi (impossible phase).
    Shape distance between query and reference is ~0, but phase is completely wrong.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    # base pulse function: asymmetric shark-fin
    phase = (2 * np.pi * t / P) % (2 * np.pi)
    pulse = np.exp(-10 * (phase / (2 * np.pi) - 0.2)**2) - 0.5 * np.exp(-20 * (phase / (2 * np.pi) - 0.4)**2)
    
    x = pulse.copy()
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    # Inject 2 pure phase anomalies by phase shifting pulse by pi over 1-2 periods
    n_anomalies = 2
    starts = [P * 8, P * 22]
    duration = P  # 1 full cycle
    for s in starts:
        if s + duration < T:
            t_seg = t[s:s + duration]
            # phase shifted by pi
            anom_phase = (2 * np.pi * t_seg / P + np.pi) % (2 * np.pi)
            anom_pulse = np.exp(-10 * (anom_phase / (2 * np.pi) - 0.2)**2) - 0.5 * np.exp(-20 * (anom_phase / (2 * np.pi) - 0.4)**2)
            x[s:s + duration] = anom_pulse
            labels[s:s + duration] = 1
            anomaly_type[s:s + duration] = "pure_phase"

    # Add mild Gaussian noise
    x += rng.normal(0, 0.05, T)
    p_hat = estimate_period_acf(x, min_lag=10, max_lag=100)

    return SyntheticSeries(
        scenario="pure_phase",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_hat,
        metadata={"num_anomalies": n_anomalies}
    )


def make_multimodal_scenario(seed: int, T: int = 1680, P: int = 48, rare_ratio: float = 0.05) -> SyntheticSeries:
    """Scenario 2: Multimodal Normal.
    The SAME shape z occurs normally at two phases separated by pi (e.g. 0 and pi).
    In unbalanced mode, 95% at phase 0, 5% at phase pi.
    Anomaly: shape occurs at phase pi/2 (quadrature - impossible for both modes).
    Tests whether circular KDE captures bimodal support without collapsing like single-mode R.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    x = np.zeros(T, dtype=float)
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    num_cycles = T // P
    for c in range(num_cycles):
        s = c * P
        # Decide mode for this cycle: 0 or pi
        is_rare = rng.random() < rare_ratio
        phase_offset = np.pi if is_rare else 0.0
        
        # Inject normal pulse at the selected phase
        t_cyc = np.arange(P)
        p_eval = (2 * np.pi * t_cyc / P + phase_offset) % (2 * np.pi)
        pulse = np.sin(p_eval) + 0.5 * np.cos(2 * p_eval)
        x[s:s + P] = pulse

    # Now inject 2 anomalies where pulse appears at quadrature phase pi/2
    anom_cycles = [7, 21]
    for c in anom_cycles:
        s = c * P
        t_cyc = np.arange(P)
        p_eval = (2 * np.pi * t_cyc / P + np.pi / 2.0) % (2 * np.pi)
        pulse = np.sin(p_eval) + 0.5 * np.cos(2 * p_eval)
        x[s:s + P] = pulse
        labels[s:s + P] = 1
        anomaly_type[s:s + P] = "quadrature_phase"

    x += rng.normal(0, 0.05, T)
    p_hat = estimate_period_acf(x, min_lag=10, max_lag=100)

    return SyntheticSeries(
        scenario="multimodal_normal",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_hat,
        metadata={"rare_ratio": rare_ratio}
    )


def make_phase_drift_scenario(seed: int, T: int = 1680, P: int = 48, drift_rate: float = 0.0005) -> SyntheticSeries:
    """Scenario 3: Normal Phase Drift & Period Misestimation.
    Normal series undergoes a continuous slow phase drift: phase(t) = 2*pi*t/P + drift_rate * t^1.2.
    Also period misestimation: estimated P has a 5% error.
    Anomalies are actual shape corruptions (amplitude collapse or inverted spikes).
    Tests whether phase penalty / density ratio generates excessive false alarms during normal drift.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    # Slow drift
    accumulated_drift = drift_rate * (t ** 1.15)
    phase = (2 * np.pi * t / P + accumulated_drift) % (2 * np.pi)
    x = np.sin(phase) + 0.3 * np.sin(3 * phase)
    
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    # Inject 2 shape anomalies (flatline / collapse)
    starts = [P * 10, P * 25]
    for s in starts:
        L = P // 2
        x[s:s + L] = 0.0
        labels[s:s + L] = 1
        anomaly_type[s:s + L] = "shape_collapse"

    x += rng.normal(0, 0.05, T)
    p_hat = estimate_period_acf(x, min_lag=10, max_lag=100)
    # Simulate a 5% misestimated period to test sensitivity
    p_misestimated = p_hat * 1.05

    return SyntheticSeries(
        scenario="phase_drift",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_misestimated,
        metadata={"drift_rate": drift_rate, "p_hat_raw": p_hat}
    )


def make_phase_independent_scenario(seed: int, T: int = 1680, P: int = 48) -> SyntheticSeries:
    """Scenario 4: Phase and Shape Independent.
    The normal shape is uniform noise or a feature that appears across all phases uniformly.
    Anomalies are distinct abnormal shapes (high frequency burst).
    Tests whether prior-corrected A_phase properly normalizes to ~0 for normal shapes,
    avoiding spurious false alarms caused by non-uniform sampling.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    # Background is white noise + low frequency drift
    x = rng.normal(0, 0.3, T) + 0.2 * np.sin(2 * np.pi * t / (4 * P))
    
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    # Inject 2 frequency bursts
    starts = [P * 8, P * 20]
    for s in starts:
        L = P
        t_seg = np.arange(L)
        x[s:s + L] = 1.5 * np.sin(2 * np.pi * t_seg / (P / 8))
        labels[s:s + L] = 1
        anomaly_type[s:s + L] = "frequency_burst"

    p_hat = float(P)
    return SyntheticSeries(
        scenario="phase_independent",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_hat,
        metadata={}
    )


def make_sparse_correlated_scenario(seed: int, T: int = 480, P: int = 96) -> SyntheticSeries:
    """Scenario 5: Sparse Reference and Correlated Neighbors.
    Short series (only 5 periods), large period P=96, overlapping windows.
    Tests finite-sample instability and overconfidence when K neighbors come from correlated cycles.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    phase = (2 * np.pi * t / P) % (2 * np.pi)
    x = np.sin(phase) + 0.5 * np.sin(2 * phase)
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    # 1 phase anomaly in cycle 3
    s = 3 * P + P // 4
    L = P // 2
    x[s:s + L] = -x[s:s + L]  # inverted half-cycle
    labels[s:s + L] = 1
    anomaly_type[s:s + L] = "inverted_phase"

    x += rng.normal(0, 0.05, T)
    p_hat = estimate_period_acf(x, min_lag=20, max_lag=150)

    return SyntheticSeries(
        scenario="sparse_correlated",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_hat,
        metadata={"num_cycles": T // P}
    )


def make_reference_contamination_scenario(seed: int, T: int = 1680, P: int = 48, contamination_rate: float = 0.10) -> SyntheticSeries:
    """Scenario 6: Reference Contamination.
    Anomalies recur repeatedly in the memory bank (e.g. 10% of time series).
    Tests whether memory-matching / phase density gets masked (false negative)
    because the anomaly forms its own coherent cluster in memory.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    phase = (2 * np.pi * t / P) % (2 * np.pi)
    x = np.sin(phase)
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    num_cycles = T // P
    num_contaminated = int(round(num_cycles * contamination_rate))
    anom_cycles = rng.choice(num_cycles, size=num_contaminated, replace=False)

    for c in anom_cycles:
        s = c * P
        # Repeated identical anomalous pattern: square wave pulse
        x[s:s + P] = np.where(np.sin(phase[s:s + P]) > 0, 1.2, -1.2)
        labels[s:s + P] = 1
        anomaly_type[s:s + P] = "repeated_contamination"

    x += rng.normal(0, 0.05, T)
    p_hat = estimate_period_acf(x, min_lag=10, max_lag=100)

    return SyntheticSeries(
        scenario="reference_contamination",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_hat,
        metadata={"contamination_rate": contamination_rate}
    )


def make_point_vs_contextual_scenario(seed: int, T: int = 1680, P: int = 48) -> SyntheticSeries:
    """Scenario 7: Point Spikes vs Contextual Phase Anomalies.
    Series contains both isolated sharp spikes (point anomalies)
    and subtle phase inversions (contextual anomalies).
    Tests whether phase density weighting hurts point anomaly detection.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    phase = (2 * np.pi * t / P) % (2 * np.pi)
    x = np.sin(phase) + 0.3 * np.cos(3 * phase)
    labels = np.zeros(T, dtype=int)
    anomaly_type = np.full(T, "normal", dtype=object)

    # 4 isolated point spikes
    spikes = [P * 4 + 10, P * 12 + 25, P * 18 + 5, P * 28 + 30]
    for sp in spikes:
        mag = rng.choice([4.0, 6.0, 8.0])
        sign = rng.choice([-1.0, 1.0])
        x[sp] += sign * mag
        labels[sp] = 1
        anomaly_type[sp] = "point_spike"

    # 2 contextual phase inversions
    ctx_starts = [P * 8, P * 22]
    for s in ctx_starts:
        x[s:s + P] = -x[s:s + P]
        labels[s:s + P] = 1
        anomaly_type[s:s + P] = "contextual_phase"

    x += rng.normal(0, 0.05, T)
    p_hat = estimate_period_acf(x, min_lag=10, max_lag=100)

    return SyntheticSeries(
        scenario="point_vs_contextual",
        seed=seed,
        t=t,
        x=x,
        labels=labels,
        anomaly_type=anomaly_type,
        period=float(P),
        estimated_period=p_hat,
        metadata={"num_spikes": len(spikes), "num_ctx": len(ctx_starts)}
    )


def generate_scenario_dataset(scenario_name: str, seeds: List[int]) -> List[SyntheticSeries]:
    """Generate all series for a given scenario across multiple seeds."""
    generators = {
        "pure_phase": make_pure_phase_scenario,
        "multimodal_normal": make_multimodal_scenario,
        "phase_drift": make_phase_drift_scenario,
        "phase_independent": make_phase_independent_scenario,
        "sparse_correlated": make_sparse_correlated_scenario,
        "reference_contamination": make_reference_contamination_scenario,
        "point_vs_contextual": make_point_vs_contextual_scenario,
    }
    gen = generators[scenario_name]
    return [gen(s) for s in seeds]
