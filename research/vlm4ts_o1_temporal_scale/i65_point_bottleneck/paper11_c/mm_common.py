"""MM-1 shared, label-free utilities (used identically on kuo and locally).
period_estimate(x): ACF-based period on the upstream-preprocessed series (detrend + min-max), fixed before any run.
phase_groups(n, step, P): for each window i, the window ids j whose start phase (60*j mod P) is within tol of i's."""
import math, numpy as np
from scipy.signal import detrend

def preprocess(x):                       # identical to upstream preprocess_time_series (detrend + min-max)
    d = detrend(np.asarray(x, dtype=float)); lo, hi = d.min(), d.max()
    return (d - lo) / (hi - lo) if hi > lo else np.zeros_like(d)

def acf(x, maxlag):
    x = np.asarray(x, float) - np.mean(x); n = len(x); f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:maxlag + 1]; return a / a[0] if a[0] > 0 else np.zeros(maxlag + 1)

def period_estimate(x, min_h=0.3, rel=0.8, minlag=2, maxlag_cap=600):
    """Returns (P_hat float or None, acf height at the base lag). Base lag P0 = smallest ACF local maximum (height >= min_h)
    whose height >= rel * (max candidate height). Refinement: local ACF maxima near m*P0 (m = 1, 2, ... while m*P0 <= maxlag)
    are fitted by least squares through the origin; P_hat = slope (float)."""
    x = preprocess(x); T = len(x); L = min(T // 3, maxlag_cap); a = acf(x, L)
    cand = [l for l in range(max(minlag, 1), L) if a[l] > a[l - 1] and a[l] >= a[l + 1] and a[l] >= min_h]
    if not cand: return None, float(np.max(a[minlag:L])) if L > minlag else 0.0
    hmax = max(a[l] for l in cand); P0 = min(l for l in cand if a[l] >= rel * hmax)
    ms, ls = [], []
    for m in range(1, L // P0 + 1):
        w = max(2, int(round(0.1 * P0))); lo, hi = max(1, m * P0 - w), min(L, m * P0 + w)
        l = lo + int(np.argmax(a[lo:hi + 1]))
        if lo < l < hi: ms.append(m); ls.append(l)
    P = float(np.dot(ms, ls) / np.dot(ms, ms)) if ms else float(P0)
    return P, float(a[P0])

def n_phases(P, step=60):
    if P is None: return None
    Pi = int(round(P)); return Pi // math.gcd(Pi, step)

def phase_groups(n, step, P, tol_frac=0.05):
    if P is None: return None
    tol = max(1.0, tol_frac * P); ph = [(step * j) % P for j in range(n)]
    def cd(a, b): d = abs(a - b) % P; return min(d, P - d)
    return [[j for j in range(n) if cd(ph[i], ph[j]) <= tol] for i in range(n)]
