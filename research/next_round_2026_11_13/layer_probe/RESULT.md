# Layer extraction engineering result

PASS on four already-exposed Yahoo A3 TS2 cached input images. Frozen GPU forward
returned [4,225,896] finite tokens at B3/B6/B9/B12. Applying the exact shared
`ln_post` to B12 reproduced returned final tokens with maximum absolute error 0;
removing all hooks and repeating the forward also gave error 0. Inputs remained
in [0,1]. Full tensor, input, source and code hashes are in the result manifest.

Raw mean token norms rose from B3 4.9253 through B6 7.6013, B9 13.0767 to
B12 22.3442; final learned LN gave 28.2766. Affine-free LN produced norms near
sqrt(896) at every layer. These observations verify the implementation exposes
distinct normalization controls. Norm differences alone do not explain cosine
anomaly-score changes; learned centering/affine transforms also change direction.

This is neither anomaly detection evidence nor complete legacy-score/cache
parity. It supplies a verified extractor for the pending waveform information
assay. No test labels were opened and no detector was fitted in this gate.

Artifacts: `../results/layer_probe_346e53f/` (manifest, report, token tensors).
