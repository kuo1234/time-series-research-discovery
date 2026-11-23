# Layer extraction engineering gate

This gate verifies measurement machinery only, before the G1B waveform protocol.
Use the first four cached Yahoo A3 TS2 images (already exposed development source),
unaltered [0,1] inputs, existing frozen upstream checkpoint. No labels or anomaly
scores. One batch; B3/B6/B9/B12 residual patch tokens, plus returned final tokens.
Capture raw streams, shared learned final ln_post, and affine-free per-token LN
with the same epsilon. Shared final affine parameters are a control, not a claim
that early layers were trained with that transform. Per-layer transformations
must be stated in future comparisons.

Require shape [4,225,896], finite values, shared-ln(B12) vs returned final maximum
absolute difference <=1e-6, and identical final output with hooks removed.
Record source/code/input/checkpoint tensor hashes, package versions, dimensions,
feature norm summaries and parity errors. No learned detector, label analysis,
performance interpretation or novel method claim. Do not replace a full cached
score parity check required for later ViT4TS/OEWK comparisons with this token check.
Output path exclusive; preserve all artifacts and failures.
