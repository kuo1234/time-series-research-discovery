# E-READ Addendum A — post-hoc positioning controls (declared before they are computed)

Date: 2026-11-14. Written after the one-time HOLD evaluation (files in `results/hold/`, HOLD CSV sha256
`83a62b16bfd9619fef2c89a79ef2b008ef9ac46466a3f6edf9946caa1d8db3c1`). The pre-registered verdicts of
`EREAD_PROTOCOL.md` §6 are computed from those files alone and are not affected by anything below.

## Why

1. On TARGET the numeric DIFF baseline (HOLD VUS-PR 0.803) remains far above every CLIP arm (best 0.533). A reader must
   be able to see whether the trivial hybrid "incumbent ⊕ DIFF" already dominates the CLIP-internal two-view arm.
2. The fusion rule used for DUAL (per-series robust z, then max or mean) is **the same rule** the previous discovery round
   used in DX-2 for a 4 px/pt second view (`research/discovery_2026-11-10/experiments/dx2.py`). The two-view fusion
   itself is therefore not new in this repository; what E-READ adds is a second view that costs no extra render or encode.
   The two second views must be compared on the same series.

## Controls (descriptive only; no gate, no selection, no claim)

* A1 — `DUAL_MAX` / `DUAL_MEAN` of robust-z(DIFF) and robust-z(incumbent); same for CHRONOS. DEV and HOLD, same script.
* A2 — DX-2 arms `ZMAX_T60_FULL`, `ZMEAN_T60_FULL`, `ZMAX_T60_PONLY`, `ZMEAN_T60_PONLY` versus `OEWK_FULL`, restricted to
  the E-READ HOLD (and DEV) series, read from the committed `dx2_per_series_arm.csv` (zero compute). DX-2 was run on
  all series with labels visible, so these arms were never selected under the DEV/HOLD discipline; the comparison is
  indicative only.

All Addendum-A numbers are to be labelled POST-HOC wherever they are quoted.
