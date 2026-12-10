# S6_ALIGN implementation note

## Scope

This directory implements the R11-8A pilot primitive and W2-R-compatible
training components. It does not edit W2-R, any `PREREG_*` file, or a plan.
No training, scoring, label-based analysis, or metric-producing experiment was
run for this implementation.

## Matching contract

`alignment.py` consumes the already-frozen W2-R `PairSelection` plus raw signal
and PCW token arrays. It does not accept labels, event coordinates, event
counts, or copy identities. For every query/reference-window pair used by the
selected set, it computes per-channel normalized cross-correlation on raw
`Data` at lags in multiples of 16 points, then maps the peak to a coarse
15-column shift. Confidence is positive peak correlation multiplied by the
peak-minus-best-non-neighbour gap, so a sharp anti-correlation is not trusted.

The three matching views use identical selected window indices, K=8, W2-R
deduplication and mask:

1. `global_argmax`: the exact frozen W2-R patch argmax.
2. `aligned`: cosine-softmax over the same-row columns within ±b of the
   estimated center.
3. `misaligned`: the same band width, with a deterministic pseudo-random
   nonzero column displacement independent of waveform values.

When confidence is below the configured threshold, both bounded views use the
original W2-R full-grid argmax for that query-patch/reference pair. The
`fallback_fraction` receipt is computed over valid selected pair entries.
Band centers are clamped to `[b,14-b]`, ensuring exactly `2b+1` distinct
candidate columns at grid edges. The misaligned control chooses a different
legal center using a stable hash of query/reference starts and the control seed.
The reference mask and `Δt` are never changed by matching.

## Arms and reuse

| Arm | Match view | Pair features |
|---|---|---|
| `C-global` | W2-R full-grid argmax | vectors + distance + `Δt` + rank |
| `C-aligned` | estimated alignment band | same full features |
| `C-misaligned` | same-width displaced band | same full features |
| `C-aligned-scalar` | estimated alignment band | scalar distance + `Δt` + rank |
| `C-time-distance` | W2-R global argmax selection | `Δt` only |

`AlignmentBatchSource` wraps W2-R's selected C references, group sampling,
targets, standardizer, and exact de-duplication. `AlignmentModel` retains the
W2-R dimensions and parameter count. `train_alignment_arm` delegates the
optimizer loop, seeds, batch/epoch settings, and gradient-clipping retry to
W2-R's implementation. `load_raw_signal_column` reads only CSV `Data` (the
signal column used by `lab.py`); it uses `usecols=["Data"]` and does not parse
`Label`. `predict_alignment_windows` builds one query's pair features at a time
and returns scores plus fallback receipts, stopping before metric calculation.

## Recommended preregistration candidates

The implementation permits only `b ∈ {0,1,2}`. Suggested primary settings:

- **b = 1 column:** gives the coarse raw-waveform shift a one-column tolerance
  on each side, while keeping the search local (at most 3 candidates).
- **τ = 0.05 cosine-similarity units:** smooths near ties without turning the
  band into a uniform average; b=0 is independent of τ.
- **confidence threshold = 0.05 scaled-correlation units:** requires a
  positively correlated, visible separation from a distinct peak;
  low-confidence/periodically ambiguous cases transparently revert to the exact
  W2-R argmax.

These are engineering recommendations, not frozen choices. The main model
should select the primary bandwidth, temperature, threshold, correlation lag
range, and misalignment seed before writing the preregistration. Report both
entry-weighted and unique-query/reference-pair fallback proportions.

## Cost estimate

All five arms have the same parameter count, batch shape, optimizer, 10 epochs,
and optimizer steps as W2-R C. With pre-materialized pair tensors, the
full-content model graph is **1.00× C**. Scalar/time controls retain the same
parameter budget, but intentionally mask vector branches and therefore have
less backward work. A soft-match candidate adds a similarity dot product and
weighted-vector accumulation per candidate:

| b | candidates | added MACs / valid pair | pair-encoder MAC ratio |
|---:|---:|---:|---:|
| 0 | 1 | 1,792 | 1.015× |
| 1 | 3 | 5,376 | 1.044× |
| 2 | 5 | 8,960 | 1.073× |

The ratios use the W2-R pair encoder's approximately 123,584 MACs per pair and
exclude raw-waveform correlation and CPU/mmap materialization. For planning,
budget **up to 1.20× W2-R C wall time per arm** for `C-aligned`,
`C-misaligned`, and `C-aligned-scalar`, including cache misses and data
preparation. Global and time-distance arms do not need the soft-match candidate
loop. The aligned scalar control still computes the band and its distances, but
adds no matching FLOPs inside the model. `align_cost.estimate_arm_cost()`
exposes the arithmetic estimate.

### Lab2 CPU microbenchmark

On 2026-12-11, a synthetic batch with W2-R's training microbatch size (B=32)
and shapes `[32,225,896]`, `[32,225,8,896]`, and `[32,15,42]` was timed on
lab2. The timed scope includes C reference gathering or aligned feature
materialization, pair encoding, model forward, and scalar-loss backward. Three
alternating timed batches per arm (after one warmup per arm) gave median times
of **0.905 s for W2-R C** and **0.984 s for C-aligned**, a ratio of
**1.087×**, within the 1.20× planning cap. All aligned pairs were active (0%
fallback), using b=1, τ=0.05, and confidence threshold 0.05.

This is a small CPU diagnostic using synthetic tokens and repeated synthetic
waveforms, not a full training or real-data profile. It used one CPU thread and
no GPU; it performed no optimizer update and computed no research metric.

## Verification

Run the implementation tests only:

```bash
python -m pytest research/core_synthesis_2026_12_02/stage6/agents/S6_ALIGN/test_s6_align.py -q
```

The tests use W2-R-real tensor shapes `[Q,225,896]` and `[Q,225,8,896]`,
synthetic known raw-waveform shifts, same-mask/reference-count checks,
low-confidence fallback, randomized-label invariance, Data-only CSV loading,
and W2-R parameter-count/forward-shape parity.

On the current local Python 3.14.6 environment, the test run completed
**6 passed, 1 skipped**. The skipped test is the Torch model/parameter parity
test because this interpreter has no `torch` installation. `compileall` passed.

The complete suite was also run on lab2 with Python 3.12.16, torch 2.13.0+cu130,
NumPy 1.26.4, and pytest 9.2.0: **7 passed, no skips**. The parameter test
confirmed exactly **603,521 parameters** for both `C-aligned` and W2-R C.
With identical weights and real-shape inputs, pair columns, attention, and
logits passed numerical parity (`rtol=atol=1e-6`). Peak RSS was 777,240 KiB for
pytest and 1,334,480 KiB for the microbenchmark. `CUDA_VISIBLE_DEVICES` was
empty and the benchmark asserted CPU execution. No optimizer update or
metric-producing experiment was executed.
