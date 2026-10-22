"""Implementation checks on random synthetic arrays (NOT experimental data):
- M0 equals a literal numpy transcription of DUET Mahalanobis_mask einsums with A=I
- M1 equals scipy.signal.coherence (hann, constant detrend) averaged over non-DC bins
- M2 equals np.corrcoef brute force
- AUROC / AP equal sklearn
Run: python src/test_measures.py
"""
import numpy as np
from scipy.signal import coherence
from sklearn.metrics import roc_auc_score, average_precision_score
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import g0_measures as gm

rng = np.random.default_rng(0)
X = rng.standard_normal((6, 96)).cumsum(1)

# M0 vs DUET einsum transcription (batch of 1)
XF = np.abs(np.fft.rfft(X[None], axis=-1))
diff = XF[:, :, None, :] - XF[:, None, :, :]
A = np.eye(XF.shape[-1])
temp = np.einsum("dk,bxck->bxcd", A, diff)
dist = np.einsum("bxcd,bxcd->bxc", temp, temp)
ref = 1 / (dist[0] + 1e-10)
S0, _ = gm.m0_duet_style_amplitude_proxy(X)
off = ~np.eye(6, dtype=bool)
assert np.allclose(S0[off], ref[off], rtol=1e-12), "M0 mismatch"

for nps, nov in [(24, 12), (48, 24)]:
    S1, V1, K = gm.m1_welch_msc(X, nps, nov)
    for i in range(6):
        for j in range(i + 1, 6):
            f, c = coherence(X[i], X[j], fs=1.0, window="hann", nperseg=nps, noverlap=nov, detrend="constant")
            assert np.isclose(S1[i, j], c[1:].mean(), rtol=1e-9), ("M1 mismatch", nps, i, j)
    assert K == (96 - nps) // (nps - nov) + 1

S2, V2 = gm.m2_lagged_xcorr(X)
for i in range(6):
    for j in range(i + 1, 6):
        b = max(max(abs(np.corrcoef(X[i, :96 - l], X[j, l:])[0, 1]), abs(np.corrcoef(X[j, :96 - l], X[i, l:])[0, 1]))
                for l in range(1, 13))
        assert np.isclose(S2[i, j], b), "M2 mismatch"

Xc = X.copy(); Xc[2] = 5.0
_, V1c, _ = gm.m1_welch_msc(Xc); _, V2c = gm.m2_lagged_xcorr(Xc)
assert not V1c[2].any() and not V2c[2].any() and V1c[0, 1] and V2c[0, 1], "constant-channel validity"

for _ in range(200):
    y = rng.random(20) < 0.3
    if y.all() or (~y).all():
        continue
    s = np.round(rng.random(20), 1)  # with ties
    assert np.isclose(gm.auroc(y, s), roc_auc_score(y, s))
    assert np.isclose(gm.average_precision(y, s), average_precision_score(y, s))
print("all measure/metric checks passed")
