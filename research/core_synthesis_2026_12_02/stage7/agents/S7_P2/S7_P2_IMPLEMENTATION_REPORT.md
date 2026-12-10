# S7 Phase 2 implementation status

Date: 2026-12-11

## Added

- `encode_s7_p2_tokens.py`: frozen S4_BENCH renderer/encoder path; writes only
  layer-12 P-token column means `[n_windows, 15, 896]` (fp16 default), per-ID
  receipts, an aggregate receipt, and forward-batch rows to the central ledger.
  It is limited to slots 6–9, declares/applies fraction `0.25`, and refuses to
  start before either two active S7_P1 shards or a verified 589-ID completion
  receipt; it also checks the 10-process/0.95-fraction and 6-GiB RAM gates.
- `p2_data.py`: S7-A4 Phase-1 selection binding, B0/P1 score loading contract,
  P5-compatible per-column rank logits, token receipt checks, and train-only
  context scaling.
- `p2_model.py` / `p2_pipeline.py`: P5 APP-based APP, P2 gated, and gate-only
  arms; P5 A1-2 sampling/optimizer recipe; fold-local scaling; five outer folds;
  seed-mean probabilities; train-only final-model export; one retry on numeric
  failure.
- `p2_eval.py`: official S4 harness metrics, group bootstrap comparisons
  P2−P1 and P2−B0, the preregistered UCR/stratum decision guards, APP/gate-only,
  AP, per-seed, gate-weight, fixed-budget, and P5 D-B patient-bootstrap adapters.
- `test_s7_p2_synthetic.py`: synthetic rank/token contracts, fold-specific P1
  expert-source checks, B0 single-expert handling, scaler isolation, decision
  thresholds, and nested held-out-label isolation. No real label or score is
  loaded by these tests.

## Specification issue — real fitting remains fail-closed

`PREREG_S7_P2.md` §2 specifies a 12-value P5 sequence context and a 44-value
`ctx44`, but does not define how P5's 12 values (four fixed novelty arms ×
mean/std/skew) map to Phase 2's one-or-two fixed experts (outer-selected P1
combination and B0). It also does not state how the corresponding statistics
should be generated when the Phase-1 combination changes by outer fold.

I did not invent or silently freeze a mapping. Real nested/final training
requires a context receipt with an explicit definition and `main_model`
approval, bound to the Phase-1 result and exact IDs. Synthetic tests may bypass
this guard with synthetic-only arrays. This is recorded here for the Owner to
resolve; no preregistration file was changed.

For the score-to-column input, the implementation uses the maximum of each
16-point segment before applying P5's average-tie rank-logit transform, matching
P5's `grid_max` contract. This transformation has an exact synthetic test.

## Execution status

- No real Phase-2 training, real-data candidate metric, or INCART unsealing was
  run.
- Token encoding was **not started**. The latest read-only `kuo` check showed
  74 GiB available RAM and five active GPU processes. Existing declared
  fractions summed to `0.25`; adding S7-P2's `0.25` would project to `0.50`,
  within the `0.95` limit. However, there were zero active `S7_P1_STREAM`
  shards, slot 6 was occupied by S6_E1, and slots 7–9 were free. No verified
  full-pool Phase-1 completion receipt was supplied, so the schedule gate
  remained closed and no encode process or slot lock was started.
- Local synthetic suite: 15 passed and 2 model tests skipped because local
  Python lacks PyTorch. A temporary remote source mirror was tested on `kuo`
  with `CUDA_VISIBLE_DEVICES=""`: all 17 tests passed, including forward shapes,
  one-epoch CPU fits for P2/APP/gate-only, nested-label isolation, and synthetic
  OOF evaluation/report writing. The temporary mirror was removed afterward;
  no GPU model or token encoder was run.

