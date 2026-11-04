#!/usr/bin/env python3
"""Synthetic cost probe for AUDIT-2 L1: times one fit_predict at realistic sizes for both arms, then extrapolates
to (1 + K_NULL) x NFOLD x 2 fits.  usage: python cost_probe.py <n_train> <n_val> <n_pos_train> <workers>"""
import os, sys, time, json, resource
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import audit2_core as C2
ntr, nva, npos, wk = map(int, sys.argv[1:5]); out = {}
for arm, d in (("clip", 896), ("pix", 768)):
    rng = np.random.default_rng(0); X = rng.standard_normal((ntr + nva, d)).astype(np.float32); y = np.zeros(ntr, int); y[:npos] = 1
    t = time.time(); C2.fit_predict(X[:ntr], y, X[ntr:], 1); out[arm] = round(time.time() - t, 2)
fits = (1 + C2.K_NULL) * C2.NFOLD
out["est_total_s_serial"] = round(fits * (out["clip"] + out["pix"]), 1); out["est_total_s_parallel"] = round(out["est_total_s_serial"] / wk, 1)
out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1); print(json.dumps(out))
