"""Pure evaluator arithmetic check (no model, no data): E[ER] for iid continuous scores = k/(k+1), k = (span width + 16) search points.
This is NOT an empirical null for the (time-correlated) ViT4TS scores; it only shows that 0.5 is not the chance level of ER."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r3_erratum_1_ap import er_half
r = np.random.default_rng(20261127)
for name, span in (("SPIKE4 (span 4)", (700, 704)), ("REV16 (span 16)", (700, 716))):
    k = span[1] - span[0] + 16
    v = []
    for _ in range(20000):
        x = r.normal(size=1440)
        neg = np.ones(1440, bool); neg[span[0] - 16:span[1] + 16] = False
        v.append(er_half(x, span, neg))
    print(f"{name}: k={k}  k/(k+1)={k/(k+1):.4f}  Monte-Carlo mean ER over 20000 iid N(0,1) vectors = {np.mean(v):.4f} (se {np.std(v)/np.sqrt(len(v)):.4f})")
