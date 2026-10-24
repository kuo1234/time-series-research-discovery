# Phase 0B groupability and visibility results

2026-10-24. Source/split/permission and predeclared choices:
[DATA_MANIFEST.md](DATA_MANIFEST.md). Canonical raw results:
[groupability_results.json](artifacts/groupability_results.json.gz), compact
[readout.json](artifacts/readout.json), [acquisition.json](artifacts/acquisition.json).
All results are from unlabeled historical ECL forecasting data, **not certified
normal data and not anomaly-detection evidence**.
The full remote JSON is packaged losslessly with deterministic gzip to avoid a
69,902-line artifact diff; its decompressed SHA256 is preserved in execution.json.
The compact readout is directly readable. Reproduction emits the original JSON.

## Execution and custody

On `ssh kuo` / `spark-3994`, dedicated directory
`/home/p76141495/codex-research/o2-phase0b-20261024`:

```sh
CUDA_VISIBLE_DEVICES='' python3 -m pytest -q tests
CUDA_VISIBLE_DEVICES='' python3 tools/o2b_groupability.py \
  --csv data/ecl_prefix.csv --out artifacts \
  --assume-unit benchmark-load-unit --assume-rate 0.0002777777778
```

Remote focused tests: **13 passed**. No model imports, checkpoint downloads,
forward, GPU, profiling, training or API. There are 23 actual PNGs; the 24th
requested layout, SEP_C200 at 168, is explicitly unrenderable. The tools are
independent of #23; that historical branch remains unchanged. Execution hashes
and environment are recorded in [execution.json](artifacts/execution.json);
[sha256.json](artifacts/sha256.json) covers persisted evidence.

## Method and interpretation

The two fit-only 50-channel selections are frozen across all four configurations.
`diverse50` greedily minimizes maximum absolute Spearman correlation to previously
selected channels, starting at the lowest active index. `random50` is RNG seed 17.
Neither is the unknown official MLLM4TS channel selection. Constants are excluded
from the diverse proxy and kept singleton in full-pool grouping; random selection
samples all source IDs. There are no constants in this actual fit prefix, so both
actual selections use only active channels. Grouping uses positive rho, compatible
assumed benchmark-load units and verified hourly cadence, a fixed cap, deterministic
seed/tie order and complete-link admission. Negative/phase-displaced channels are
not aligned or forced together. Synthetic tests cover negative and incompatible
channels; no lag search or dynamic regrouping was performed on these data.

The historical holdout never selects channels, thresholds or final groups. It
measures correlation drift, unclipped fit-scaled pair MAE and separately refitted
co-membership Jaccard. Refit membership is diagnostic only. Rho and min/max scaling
do not validate physical units, temporal causality, normality or source-meter IDs.
Common schedules/zeros can explain redundancy. The snapshot is too short for a
seasonal or independent-episode stability claim.

## A. Fixed coverage: diverse 50 cannot compress to 40

| Fit rho | Cap | Diverse50 G/C | Random50 G/C | All321 G/C | All321 group sizes (size:count) |
|---:|---:|---:|---:|---:|---|
| .8 | 2 | 50/50 | 33/50 | 189/321 | 1:57, 2:132 |
| .8 | 4 | 50/50 | 26/50 | 133/321 | 1:57, 2:16, 3:8, 4:52 |
| .9 | 2 | 50/50 | 49/50 | 267/321 | 1:213, 2:54 |
| .9 | 4 | 50/50 | 49/50 | 256/321 | 1:213, 2:28, 3:8, 4:7 |

**Answer A: NO in this fixed snapshot/proxy.** The diverse set has 100% singleton
groups at both thresholds/caps. Its pairset Jaccard of 1 is an empty-pair-set
convention, not proof of stable useful groups. There is no natural diverse50
G≈40 example; none was manufactured. Random50 compressibility cannot be used to
claim that an already low-redundancy official selection is compressible. The
primary random50's actual G=26 is reported instead of forcing G=40.

At primary rho=.8/cap4, random50 holdout paired rho minimum/median are .767/.849,
14.63% of within-group pairs fall below .8, and refit pairset Jaccard is .367.

## B. Fixed panel budget: numerical coverage is feasible, information gain unproven

Groups are fitted on the **same full 321-channel mother set**. Sort whole natural
groups by descending size, then lowest channel ID; retain at most 50 groups.
This maximizes raw curve count under this fixed greedy partition, not independent
information or a globally optimal clustering. It intentionally favors redundancy.

| rho / cap | C at G=50 | Group-size distribution | Holdout pair rho min / median | Fraction below fit rho | Refit pairset Jaccard |
|---|---:|---|---:|---:|---:|
| .8 / 2 | 100 | 50 pairs | .737 / .869 | 16.00% | .146 |
| **.8 / 4, primary** | **200** | **50 groups of four** | **.676 / .857** | **11.00%** | **.103** |
| .9 / 2 | 100 | 50 pairs | .837 / .901 | 48.00% | .151 |
| .9 / 4 | 115 | 7 singletons, 28 pairs, 8 triples, 7 quadruples | .817 / .900 | 48.94% | .252 |

Primary full-pool groups have 57 singleton groups out of 133 (42.86% of groups).
Selecting the largest 50 hides those singletons from the coverage display; they
are **not deleted from the full-pool report**. This budget displays 200/321 original
channels, not all 321. Fit-only membership retains every contributor in JSON.

Primary coverage has 300 within-group pairs, min fit rho .800497. Holdout has
33/300 pairs below .8, median absolute rho drift .02019, and unclipped fit-scaled
mean absolute pair difference .10481 on fit versus .11110 on holdout. Small median
rho drift does not negate the low membership Jaccard (.10271): the greedy partition
is sensitive to which highly similar channels remain after earlier groups form.
Do not call these stable groups merely because most frozen pairs stay correlated.

Actual primary whole-group prefixes can display **C=52/G=13**, **60/15**, **80/20**
and **200/50**. The target of at least 50 first reaches 52; we did not split a
quadruple to manufacture exactly 50. The separate diverse/random C=50 cases above
use the same mother set but are different fit-only selections, not equivalent
coverage experiments.

## Visibility under fixed fit scale and time coordinates

Each case uses the first 168 holdout hours, the same ordered samples, fixed fit
min/max, viewport [-.5,1.5], opaque one-pixel lines and no antialiasing, at both
224 and 168 square canvases. Global-ID RGB is stable across cases and arms; colors
are distinct within each group, but 321 anonymous RGB identities are not asserted
human- or model-distinguishable. The renderer does not label all curves on-image;
identity is retained in the external mapping, not guaranteed recoverable from PNG.

For each source channel, remove that curve without changing panel geometry,
colors, order or scales and compare to the full image. Counts measure **drawing
presence**, including color, not preserved temporal structure or anomaly signal.
Patch counts use the full-canvas coordinate system, complete floor grids for both
14 and 16 pixels, plus separately counted unprocessed border pixels. At 168,
B/16 leaves an eight-pixel right/bottom border; L/14 covers the full canvas.

| Primary coverage C=200/G=50 | Canvas | Zero leave-one-out pixel change | Median changed pixels / channel | Multiply-covered / occupied pixels |
|---|---:|---:|---:|---:|
| Similarity overlay | 224 | 3/200 | 30 | 81.80% |
| Random overlay, same sizes | 224 | 3/200 | 55.5 | 73.52% |
| Similarity overlay | 168 | 6/200 | 18.5 | 83.50% |
| Random overlay, same sizes | 168 | 7/200 | 38 | 76.20% |

Compared with one representative per group, 150 extra original channels are
drawn. All 150 extras have a nonzero marginal pixel change at 224; 149 do at 168.
This is **not 150/149 new independent signals**: it does not distinguish shape from
color, recover temporal amplitude, quantify task information, or validate
anomaly detection. Group pair MAE shows some numerical divergence, but no labels
exist to establish its relevance. Random grouping is comparable or has larger
marginal pixel changes. Similarity-specific information superiority is **NOT_PROVEN**.

The 3/6 zero-delta channels are irrecoverably invisible to this leave-one-out
criterion in the rendered images. The criterion's positive cases may still lose
nearly all shape: SEP_C200 at 224 gives only 1–2 pixel rows per panel and can flatten
trajectories; all 200 are drawn, but a nonzero colored line is not a preserved
time series. SEP_C200 at 168 has more panels than pixel rows and is explicitly
`UNRENDERABLE_PANEL_BUDGET`, with no PNG, no manufactured pixels and no numerical
visibility verdict. Comparing that unsupported arm as if it were a valid 168
baseline would be invalid. Overlay50 panels get only 4–5 rows at 224 and 3–4 at 168.

Viewport-clipped values are zero in these rendered windows, as recorded by
`metadata.outside_fit_viewport`. This does not prove no quantization or occlusion.
The separate `visibility.saturated_pixels` field tests RGB component extrema
only; its zero is **not** a numerical signal-saturation measurement.

Representative examples:
[C50/G50 reference](artifacts/diverse50_224_SEP_C.png),
[diverse50 overlay (no compression)](artifacts/diverse50_224_OVERLAY_SIM_G.png),
[random50 natural G26](artifacts/random50_224_OVERLAY_SIM_G.png),
[C200/G50 at224](artifacts/coverage_max50_224_OVERLAY_SIM_G.png),
[same at168](artifacts/coverage_max50_168_OVERLAY_SIM_G.png),
[C200 random G50 at168](artifacts/coverage_max50_168_OVERLAY_RANDOM_G.png).
All mappings, omitted representative channels and per-channel sensitivity results
are in the raw JSON. PNG byte size is not used as a speedup metric. No renderer
variant or hyperparameter was selected to rescue the negative diverse50 result.
