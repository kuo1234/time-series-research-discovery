# S6_ALIGN implementation and readiness report

## Scope and status

This follows `stage6/PREREG_ALIGN.md` v1 as amended by ALIGN-A1/A2
(`7e71a29`, `adf53f5`). The four arms and AL1–AL4 are unchanged. ALIGN-A1
reuses W2-R `B` and `C` as `B` and `C-full`; only `C-align` and `C-misalign`
are newly trained: **15 fits per arm, 30 total** (5 folds × 3 seeds × 2 arms).
No natural-data fit, OOF prediction, P-REF score, or research metric has been
produced.

The W2-R primary completion gate expects **15 `C` and 15 `C-shuffle` fits,
30 primary fits total**. It separately verifies 15 `B` fits for reuse. Each
fold must have both primary-arm fit receipts; the preflight also checks all
reused checkpoints and their fold scalers. The latest state recorded before
this A2 work was incomplete; formal ALIGN remains blocked until the gate passes.

## A2 implementation

- **Reuse binding:** the preflight now records one composite SHA-256 binding for
  all 30 reused W2-R `B`/`C` checkpoints, fit receipts and held-out OOF files;
  the five fold receipts and supervisor; per-fold scaler state; seeds and arm
  map; the pool manifest; and the verified fp16 store receipt, token file,
  selection arrays, masks and fold indexes. It also binds the registered
  `lab.vus_pr` implementation, its metric-vendor Python sources, and the
  S6_ALIGN analysis evaluator. Fold training, P-REF scoring and analysis
  validate that same binding; any changed W2-R/evaluator artifact fails closed
  and requires a new whole-set preflight/rebinding.
- **Diagnostics:** OOF receipts and analysis now report, overall and by
  `UCR`/`MULTI`/`NONUCR`, the confidence-valid lag histogram, fallback rate,
  clipping rate, realized C-align/C-misalign candidate-band overlap (including
  overlap fraction and Jaccard), and the rate at which C-align's top-cosine
  band candidate equals the frozen C-full patch. Seed-level summaries are also
  emitted. Pooled counts use one selected query-patch/reference pair per seed;
  a lag is valid at the frozen confidence threshold.
- **Tests and fixed rules:** confidence failure sends both alignment arms to
  the same frozen C-full patch. Equal correlation maxima deterministically
  choose the numerically smallest signed lag (the most-negative lag on the
  ascending lag grid). The lag estimator accepts only raw waveform windows;
  label permutation is tested against the frozen selection and candidate
  gather, while labels remain available only to the target builder.

## Interpretation limits (ALIGN-A2)

- **AL1 is not a single-factor alignment effect:** C-align versus C-full changes
  the search-range restriction, row constraint, and hard-versus-soft
  aggregation. AL2, using the same finite-band/soft pooling, tests whether the
  estimated center helps relative to the misaligned center.
- C-misalign is **not a strict no-signal negative control**: with bandwidth
  one, centers two columns apart share one candidate column.
- AL3 is a **point-estimate guard only**; passing it does not establish a
  positive increment over B.
- Even if every criterion passes, the maximum claim is: “Under this frozen
  pairing and supervision contract, estimated temporal alignment is more
  useful than the misaligned control.” No novelty claim over RegAD or InCTRL.

## Verification and gate

- Local S6_ALIGN tests: **24 passed, 3 skipped**; skips require PyTorch, which
  is absent in the local Python environment. `compileall`, pilot shell syntax,
  and `git diff --check` passed.
- The A2 CPU-only binding tests cover 15-per-arm/30-total counts and fail-closed
  detection of checkpoint, OOF, and evaluator changes. The full label-source
  permutation test requires the Kuo PyTorch environment and has not yet been
  rerun there for A2.
- No GPU was used for this A2 work. No formal ALIGN fit, real-data smoke, P-REF
  score, or AL1–AL4 result has been produced. No commit or push was made.

Before starting formal fits, wait for W2-R completion, regenerate the approved
read-only store receipt if needed, and run a new complete preflight with the
registered evaluator paths. The pilot then expects 30 new ALIGN fits total;
analysis must retain the A2 binding and diagnostic outputs.
