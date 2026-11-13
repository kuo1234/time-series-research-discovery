# Paired waveform diagnosis: shallow locality survives, deep response spreads

Completed the preregistered 20-base, four-width diagnostic: 100 rendered images,
1040 layer/normalization response rows, no fitted detector. Exact B12 shared-LN
parity remains 0. Two generator tests pass. Complete remote archive (18 files,
1,052,586,768 bytes) verified against SHA-256 manifest; intermediate layer tensors
remain remotely archived, with inputs, response maps, metrics and hashes in Git.

| Perturbation width | Changed raster half-max width | B3 response half-max width | Final response half-max width | B3 mass in changed token columns | Final mass in changed token columns |
|---|---:|---:|---:|---:|---:|
| 1 | 3.0 | 16.00 | 23.75 | .9892 | .4368 |
| 4 | 4.8 | 16.00 | 24.55 | .9894 | .4160 |
| 16 | 12.5 | 16.05 | 27.80 | .9888 | .6941 |
| 64 | 33.2 | 41.90 | 49.05 | .9942 | .7807 |

Means over 20 base phases, using the same learned final LN on B3 and B12. Widths
of responses are pixel-column counts above half maximum, not estimated anomaly
durations. All raw/shared-LN/affine-free-LN results are retained; affine-free LN
shows the same localization trend (width1 support mass B3 .9875, B12 .4396).
No zero-response cases occurred. A single input point affects roughly three raster
columns here; a 16-pixel token grid already broadens the response before deeper
layers spread it further. This example does not show total erasure by rendering.

## What this supports

At this fixed rendering geometry and event location, earlier tokens retain more
localized sensitivity to a known local waveform edit than final tokens. The
normalization control reduces the risk of attributing a pure raw-vs-LN comparison
to depth. It provides a concrete #71/#74 motivation: distinguish local evidence
from contextual spread when proposing localization mechanisms.

## What this does not support

The response uses the pristine clean counterpart. That counterpart is unavailable
in deployment; these maps are **not anomaly scores**. Greater perturbation
locality does not prove specificity, better AUROC or novel detection. Ordinary
normal slope/phase changes can also produce shallow responses. Events are centered,
noise-free, additive and sinusoidal; neither slope-matched contextual anomalies
nor real-source confirmation has been tested. Fixed y-limits differ from some
production scaling. No layer was selected as a deployable winner.

The next detector experiment must test whether a mechanism can recover this local
information without the pristine waveform and without merely rewarding slope or
edit magnitude. Original ViT4TS, OEWK and numerical controls remain mandatory.
Generic cross-layer prediction/NCE and broad counterfactual repair are not novel
on current evidence. The overall thesis-method objective remains unachieved.
