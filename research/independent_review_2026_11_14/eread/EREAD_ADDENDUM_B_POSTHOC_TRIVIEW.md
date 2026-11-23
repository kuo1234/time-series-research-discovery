# E-READ Addendum B — post-hoc tri-view complementarity (declared before it is computed)

Date: 2026-11-14. Written after Addendum A was computed (`results/addendum_A/`). Descriptive only: no gate, no selection,
no claim. The pre-registered E-READ verdicts are unaffected.

Addendum A showed (POST-HOC) that the 4 px/pt second view of the previous round (DX-2 `ZMEAN_T60_PONLY`) is a stronger
second view than the mid-layer view frozen in E-READ, in particular on point AP. Question: next to the incumbent, are the
two local views (dense render; mid-layer patch scale) complementary or redundant?

Arms, all per-series robust-z fusions of aligned full-length vectors (`addB_metrics.py`):
`Z2_DENSE_MEAN/MAX` (incumbent + PXD-1 `T60_PONLY`), `Z2_DEPTH_MEAN/MAX` (incumbent + `B6|OEWK|P|TOP25|MEAN`),
`Z3_MEAN/MAX` (all three). Read-out: Δ(`Z3_MEAN` − `Z2_DENSE_MEAN`) and Δ(`Z3_MEAN` − `Z2_DEPTH_MEAN`) on TARGET / GUARD /
ALL11, VUS-PR and AP, DEV and HOLD separately. Parity: `Z2_DENSE_MEAN` must reproduce the committed DX-2
`ZMEAN_T60_PONLY` per-series values, `Z2_DEPTH_MEAN` the pre-registered `DUAL_MEAN` values.

Inputs: PXD-1 stitched vectors on kuo (job c0608753 output, 492 series, copied unchanged to
`~/eread_20261114/pxd1_scores/`); E-READ `run1/scores`. No new render, no new encode.
