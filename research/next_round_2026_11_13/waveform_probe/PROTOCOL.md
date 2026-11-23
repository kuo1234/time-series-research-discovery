# G1B-D: paired waveform information diagnosis

Frozen before any generated waveform or feature result. This is a diagnostic,
not the previously deferred complete detector comparison or a method-selection
benchmark. It cannot establish OEWK/ViT4TS superiority or novel TSAD performance.

Use 20 independent base seeds 3001–3020. Each 240-point clean waveform is
sin(2*pi*t/60 + phase1) + 0.3*sin(2*pi*t/20 + phase2), with phases independently
uniform on [-pi,pi]. No observation noise in this initial information assay.
Create four paired local perturbations with widths 1,4,16,64, centered at sample
120, amplitude 0.5; width1 is a point impulse, other widths use the strictly
positive interior of a Hann window of length width+2, normalized to max1. All
variants share the same clean base and raw context. Constant location avoids
confounding this first depth comparison with positional shifts, but limits any
generalization claim. This is not a slope-matched contextual anomaly experiment.

Render through the pinned original draw_image function with production line
width1, star marker0.1, black, 240x240, no supplied anomaly intervals. Fix y-limits
[-2,2] for every image to prevent anomaly-induced autoscale changes. This is an
explicit experimental rendering control, not a claim of identical production
per-series scaling. Input [0,1], no CLIP channel normalization. Total100 images.

Capture B3/B6/B9/B12 raw, shared final ln_post and affine-free LN, plus returned
final. Use same frozen extractor semantics verified by layer_probe. Require B12
shared-ln/final parity <=1e-6. No model training, memory fitting or label-based
selection. Save all inputs, images and layer tokens, runtime and source/checkpoint
provenance. Never use paired clean counterpart as a deployable anomaly detector.

For each base/width compute raw RMS change, fraction and RMS of changed raster
pixels, and per-layer/token cosine distance between perturbed and paired clean
features under each normalization. Report mean token response and the fraction
of summed response inside token columns touched by changed raster pixels.
The support derives from exact image differences, not hand-assumed pixel alignment.
Also report uniform-mass expected fraction (support columns/15), and response
concentration minus this uniform fraction. Clamp tiny negative cosine roundoff
to zero; report all near-zero response cases instead of normalizing them silently.

Readout diagnosis reports changed-image column response and token-column response
upsampled linearly to240, with half-maximum response width. No baseline anomaly
score or ground-truth metric is inferred from this oracle paired response.
Per-seed paired depth comparisons describe information localization, not statistical
independence of patches. Report all widths/layers/normalizations; no best setting
selection. Subsequent detector protocol must still include original ViT4TS,
FIXED M0, OEWK k3/k1 and numerical controls with fair reference availability.
