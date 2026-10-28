"""SYN-1 background design sanity check (CPU only; no model forwards, no anomalies injected).
Shows that a truly seasonal background and a non-periodic persistent AR(1)+white background can be matched on EA-1's
acf_peak and rough while being separated by a seasonal-prominence statistic and periodogram peak share."""
import json, sys, numpy as np
from scipy.optimize import brentq
T, P, NSEED = 12000, 100, 20

def acf(x, L=2000):
    s = x.std(); z = (x - x.mean()) / s; z = z[:50000]; n = len(z); L = int(max(5, min(n // 4, L)))
    f = np.fft.rfft(z - z.mean(), 2 * n); ac = np.fft.irfft(f * np.conj(f))[:L + 1]; return ac / ac[0]

def feats(x):
    ac = acf(x); runmin = np.minimum.accumulate(ac[4:])
    prom = float(np.max(ac[8:] - runmin[4:4 + len(ac[8:])]))          # rise of ACF above its running minimum (0 for monotone decay)
    Pw = np.abs(np.fft.rfft(x - x.mean()))[1:] ** 2
    return dict(acf_peak=float(ac[4:].max()), rough=float(np.diff(x).std() / x.std()), seas_prom=prom, pgram_share=float(Pw.max() / Pw.sum()))

def ar1(n, phi, g):
    e = g.standard_normal(n) * np.sqrt(1 - phi ** 2); x = np.empty(n); x[0] = g.standard_normal()
    for t in range(1, n): x[t] = phi * x[t - 1] + e[t]
    return x

def seas(n, sig, phin, g): return np.sin(2 * np.pi * np.arange(n) / P + g.uniform(0, 2 * np.pi)) + sig * ar1(n, phin, g)
def pers(n, phi, s2, g): return ar1(n, phi, g) + np.sqrt(s2) * g.standard_normal(n)

def match(a, r):   # AR(1)+white: acf_peak = phi^4/(1+s2), rough^2 = (2(1-phi)+2 s2)/(1+s2)
    g = lambda phi: (2 * (1 - phi) + 2 * (phi ** 4 / a - 1)) / (phi ** 4 / a) - r ** 2
    phi = brentq(g, a ** 0.25 + 1e-9, 1 - 1e-9); return phi, phi ** 4 / a - 1

def main():
    out = {}
    for lvl, (sig, phin) in {"LOW_ROUGH": (0.3, 0.8), "HIGH_ROUGH": (0.7, 0.8)}.items():
        cal = np.mean([[feats(seas(T, sig, phin, np.random.default_rng(1000 + i)))[k] for k in ("acf_peak", "rough")] for i in range(NSEED)], axis=0)
        phi, s2 = match(*cal)
        out[lvl] = {"params": {"SEAS": dict(period=P, sig=sig, phin=phin), "PERS": dict(phi=round(phi, 5), s2=round(s2, 5))}}
        for arm in ("SEAS", "PERS"):
            R = [feats(seas(T, sig, phin, np.random.default_rng(2000 + i)) if arm == "SEAS" else pers(T, phi, s2, np.random.default_rng(2000 + i))) for i in range(NSEED)]
            out[lvl][arm] = {k: [round(float(np.mean([r[k] for r in R])), 4), round(float(np.std([r[k] for r in R])), 4)] for k in R[0]}
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "syn1_bg_sanity.json", "w"), indent=1); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
