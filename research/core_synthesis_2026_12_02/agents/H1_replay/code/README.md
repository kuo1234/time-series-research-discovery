# H1 adapter replay

`H1_replay.py` replays frozen #99 adapter checkpoints on the #97 P1 DEV token cache
and #103 renderer-held counterfactual token cache. It scores cached tokens only:
no image rendering, CLIP encoding, checkpoint training, or CONFIRM access.

## Fixed arms

- `P1_MOR`: MORLET-guide pilot checkpoints, seeds 0–2, α=1.
- `P2_A4_a1` and `P2_A4_a075`: A4 checkpoints, seeds 0–2, α=1 and 0.75.
- `P3_R4_a1` and `P3_C1_a075`: R4 checkpoints, seeds 0–2, α=1 and 0.75.
- `BASE`: archived #103 Phase-1 and I1 per-window scores.

The P1 guide is recomputed from each condition's OWN canvas. For `c̃`, the raw
partner series is transformed with `c`'s OWN fit, then its MORLET guide is
recomputed from that held-renderer series. P2/P3 are CLIP-only and use a zero
guide; all #99 GP arms apply `centre_views` to the residual before α scaling.

## Replay

On `kuo`, activate `~/vlm4ts_phase_r/venv`, then run:

```sh
python ~/core2612/H1_replay/code/H1_replay.py \
  --out ~/core2612/H1_replay/results \
  --factorial ~/core2612/H1_replay/factorial \
  --phase1 ~/core2612/H1_replay/phase1
```

`--preflight` performs P1 BASE parity, all raw-fixture hashes, and sampled
P2/P3 held-out score parity, then exits. `summarize_replay.py RESULTS` creates
the stratified base-level summaries, paired adapter-minus-BASE tables (including
LOBO halo exceedance, weak-event query-renderer contrasts, and weak-event
interactions), and checks the additive decomposition.
`verify_baseline.py RESULTS PATH_TO_I1_SUMMARY_CSV` checks the replayed BASE
decomposition against the archived #103 I1 summary.
`scale_basis_erratum.py RESULTS` adds each arm's own N0-IQR comparisons,
scale ratios, weak-query contrasts, and a dimensionless Q/W-local-contrast check.

All estimates treat the base sequence as the sampling unit; the bootstrap is
paired by base where comparing an adapter with BASE. CSVs retain case-level
rows and include both BASE-N0-IQR and arm-N0-IQR normalizations where relevant.
The remote cache/checkpoint input hashes and per-token hashes are recorded in
the results folder.
