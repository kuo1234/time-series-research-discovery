# Track B artifacts

- [V1](v1/) preserves the original [protocol](v1/TRACK_B_PROTOCOL_V1.md), [script](v1/track_b_probe_v1.py), [checkpoint parity](v1/checkpoint_parity.json), [geometry preflight](v1/geometry_preflight.json), [complete metrics](v1/synthetic_probe_results.json), and [interpretation](v1/TRACK_B_RESULT_V1.md). V1 is marked `INCONCLUSIVE` because the adjacent motif swap is within the ±1-column search band.
- [V2](v2/) is a separate, post-hoc exploratory amendment. Its [amendment](v2/V2_POSTHOC_AMENDMENT.md), [result](v2/V2_RESULT.md), and outputs are separate from V1; it uses a nonadjacent familiar-motif swap and a phase lag large enough to change the discrete band. The shared-threshold paired gain/no-harm gates failed, and the foreground collision diagnostic was below the OT eligibility threshold, so OT and monotone-path matching did not run.
- All model/renderer inputs are deterministic synthetic waveforms. No benchmark or holdout artifacts were read or used.
