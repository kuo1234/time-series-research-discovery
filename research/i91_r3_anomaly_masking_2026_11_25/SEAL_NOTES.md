# Seal notes (before any analysis-seed render/encode)

- Smoke seed 202611269001 (AR2 only; excluded from all analysis): gates R0 = 0 px (AR2/SEAS/RWS), G1 = 2.08e-17, G2 = 1.39e-17, G3 = pass.
- Smoke cost: 447 unique images per base (651 before dedupe); encode 49.2 s, scoring 12.3 s on local CPU (8 torch threads).
- No metric was computed in the smoke run; `r3_metrics.py` has never been executed.

## sha256
```
de1176a9ab3c46473561ed7deaf1c080b63522525ae22df55aa0cf28dade1b21  PROTOCOL.md
b7c39fd0dc5a596c884933a28a56a04aed5d598c2e0a1d2dd89c743cbef6f7cd  code/r3_common.py
9a5b93960e43cfda38a53bf215533696f98641e694ec9741523e6aadde1c9063  code/r3_run.py
10b2ef1272e2442a2d9bf1f1f777f0ae9f05b84951ce68b008cae2acd55c51b2  code/r3_metrics.py
```
