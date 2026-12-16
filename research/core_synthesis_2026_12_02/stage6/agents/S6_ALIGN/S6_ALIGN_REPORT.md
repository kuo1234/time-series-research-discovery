# S6_ALIGN implementation and readiness report

## Scope and status

This follows `stage6/PREREG_ALIGN.md` v1 as amended by ALIGN-A1/A2
(`7e71a29`, `adf53f5`). The four arms and AL1–AL4 are unchanged. ALIGN-A1
reuses W2-R `B` and `C` as `B` and `C-full`; only `C-align` and `C-misalign`
are newly trained: **15 fits per arm, 30 total** (5 folds × 3 seeds × 2 arms).
At 08:26 on 2026-12-16 all five folds passed training and OOF validation.

The W2-R primary completion gate expects **15 `C` and 15 `C-shuffle` fits,
30 primary fits total**. It separately verifies 15 `B` fits for reuse. The
current W2-R supervisor records all five C/C-shuffle folds as complete; B is
represented by its per-fit receipts rather than those fold receipts.

## 2026-12-16 — Step 6 recovery and source sensitivity

`logs/step_06_pref_scores.log` failed in `_condition_feature_bundle` because
`~/core2612/S5_P5/code/p5_probe.py` (legacy deployment, SHA-256
`310068e4c779a06f69aa14faf12e0defd84729fdd85597ccfb3e1db1e1a1b606`)
did not import `e21_k3_x30_grids`. Its sibling RR file matches the archived
`legacy/rr_features.py`. The original definition is in Stage 5 P5-7
(`15a64a1`, `stage5/agents/S5_P5/code_executed/rr_features.py:181`),
imported by `p5_probe.py:109`. Use `~/core2612/S5_P5/code_s1fix/`:
both files match `code_executed/SOURCE_SHA256SUMS` byte for byte
(`5591b428…` probe, `10fb3c36…` RR). The scorer checks both full hashes
and function identity and records them in the receipt. CPU cache-only smoke
returned one 240-point window per arm with no encoder calls. Step 6 resume
revalidates steps 1–5 and skips training. No AL results are inferred here.

Stage 7's 2026-12-15 source-isolated rerun (`stage7/STAGE7_LOG.md`) found
optimism in learned methods under groups_v1: SMD machines and Exathlon traces
could cross folds. This ALIGN pool includes SMD but no Exathlon. Step 8
uses the unchanged registered evaluator's per-sequence OOF metrics, excludes
7 OPPORTUNITY sequences, joins `stage4/data_manifests/groups_v2.csv` by
TSB-AD-U series ID and verifies group_v1. The remaining 504 sequences form
366 sources, four spanning v1 folds. `source_sensitivity.json` and
`analysis_report.md` report within-source means, equal source weighting and
paired source bootstrap alongside the registered analysis. This changes
scoring only; it cannot remove training leakage or establish generalization
to unseen sources. The separate P-REF probe and registered decision stand.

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

## W2-R receipt schema correction and resume gate

- **Original ALIGN assumption (incorrect):** every W2-R `fold_receipt.json`
  contains `run_phase == "primary"` and lists all reusable arms. This caused the
  2026-12-12 step-3 preflight failure; no W2-R receipt was changed to satisfy
  the assumption.
- **Observed W2-R schema:** `training/W2R_RUN.json` names `C` and `C-shuffle`
  as the executed training arms, with `C-xshuffle` and `C-scalar` deferred.
  Each of the five fold receipts has no `run_phase` key and lists six fit rows
  for `C`/`C-shuffle` only. The `B` arm is instead evidenced by its own
  `PASS_TRAINED` fit receipt per fold/seed; it is not inferred from
  `C-shuffle`, nor falsely expected in the C/C-shuffle fold roster.
- **New fail-closed decision:** verify manifest protocol/path/folds/arm rosters;
  exact fold/seed/status for every B, C, and C-shuffle fit receipt; fold and
  seed identities for the nested C/C-shuffle receipts; expected recipe fields
  and parameter count; and stable canonical SHA-256 hashes of the recipe
  settings actually present in receipts. W2-R does not serialize a recipe hash,
  so ALIGN computes that hash from the receipt fields and records the missing
  upstream hash explicitly. Dynamic GPU fraction and fold-derived `pos_weight`
  are validated and recorded separately, not mistaken for invariant recipe
  fields.
- **Artifact binding:** independently verify the read-only store inventory and
  copy-receipt SHA; hash all B/C/C-shuffle checkpoints and fit receipts; verify
  B/C OOF identity and geometry; hash the exact C/C-shuffle OOF file roster;
  and add the W2-R manifest, adjacent store receipt, and C-shuffle checkpoint,
  fit-receipt, and OOF hashes to the composite reuse binding. Preflight rejects
  any inventory, arm, seed, settings, or SHA mismatch.
- **Delayed-arm timing:** W2-R fit receipts have no JSON timestamp field.
  ALIGN records their filesystem `st_mtime_ns`; if deferred artifacts exist,
  their supervisor `started_unix` and receipt mtimes must prove they started
  after every primary receipt. In the observed run, no deferred supervisor,
  status file, or deferred output root exists, so the receipt records
  `DEFERRED_PHASE_NOT_STARTED`.
- **P5 crop correction:** the first corrected step-3 attempt then found an
  ALIGN raw-length assumption: a `crop=True` MITDB CSV contains the full source
  signal (650,000 points), while the frozen P5 sequence is its first 40,000
  points (`T=40,000`, 664 windows). P5's registered rule is first-40k cropping.
  ALIGN now reads only `Data`, applies that exact crop when the manifest says
  `crop=True`, and still requires an exact length match for uncropped series.
  Preflight, smoke, and fold input loading use the same rule; a regression test
  checks both the crop boundary and fail-closed uncropped behavior.
- **Shared resource guard:** the AL1–AL4 analyzer now checks the W2-R central GPU
  ledger and critical-memory pause guard at startup, every ten sequences, and
  before writing results. Its analysis receipt records each observed GPU
  fraction and memory check.
- **Negative tests:** wrong arm/fold/seed identity, missing recipe fields,
  changed checkpoint/OOF SHA, and deferred-start ordering violations must fail.
- **Safe continuation:** the unattended runner accepts
  `--resume-from-step 3`, `4`, or `5` for this exact FAILED run,
  or step 4 if durably waiting on a higher-priority gate. It revalidates durable
  PASS evidence and the preflight binding, rejects
  existing downstream outputs, active orchestrators, and active ALIGN workers.
  A step-4 process may also be safely restarted only when its durable progress
  proves it was waiting on higher-priority GPU work; the interrupted attempt is
  preserved in state history.
- **GPU priority update (2026-12-12):** the order is S7 four-ID re-encode,
  Stage 8 G1′/Qwen4, then ALIGN. Before any ALIGN GPU work, the scheduler waits
  for an explicit successful S7 repair status proving four IDs or a previously
  observed S7 encode process to end, and reads only
  `~/vlm4ts_stage8/g1prime_a4_20261212_r2/g1prime_waiter_status.json`.
  Stage 8 releases the gate only for exact `COMPLETE` or `FAILED_CLOSED` status
  with `service_closed: true`; missing, malformed, `FAILED_CLOSURE_UNVERIFIED`,
  `RUNNING`, `waiting_for_s7`, and all other values keep ALIGN waiting. The old
  `g1prime_a4_20261212/service_status.json` is not read. Wait reasons are
  written to orchestrator progress. ALIGN still uses at most two folds, slots
  6–9, and the shared 0.95 GPU-fraction ceiling.
- **Priority-gate observations:** S7's
  `s7_source_repair_closeout_20261212_retry3_gatefix.status.json` records
  `main_chain_status: COMPLETE`, all closeout steps `SUCCEEDED`, and the
  four-ID encode/verified-store receipts with the frozen-tree SHA. The actual
  deadlock came from two schema assumptions: a generic ID-list collector mixed
  per-ID comparison objects with target IDs, and the verifier looked for
  `verified_stores` under `.result` rather than at the encode-step level.
  Validation now checks the named re-encode step and its exact four target IDs,
  step-level verified stores, and frozen-tree SHA. Other S7 Phase 1 work may
  coexist under the shared GPU/slot/RAM guard instead of blocking on any S7
  process. The designated G1′ waiter status is `COMPLETE` with
  `service_closed: true`.
- **Smoke resume correction:** after preflight PASS, the first real-data smoke
  stopped before fitting because `run_align_smoke.py` did not import the raw
  signal loader. The import is fixed; the resumed real-data smoke now passes
  (`PASS_S6_ALIGN_REAL_DATA_SMOKE`), after which step 5 started formal fits.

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

- Local S6_ALIGN tests: **48 passed, 3 skipped**; skips require PyTorch, which
  is absent in the local Python environment. The new receipt tests cover arm
  identity, missing recipe fields, checkpoint/OOF SHA mismatch, B's actual
  base-receipt schema, and delayed-arm ordering. `py_compile`, pilot shell
  syntax, and `git diff --check` passed.
- The A2 CPU-only binding tests cover 15-per-arm/30-total counts and fail-closed
  detection of checkpoint, OOF, and evaluator changes. The remote S6_ALIGN
  suite passed **51 tests**, including the P2/P3 priority gate.
- **Step 5 failure, 2026-12-12:** both `pilot_20261212T164722_1096744`
  fold logs show `UnboundLocalError` at `run_align_fold.py:894`. The fresh-fit
  branch deleted `model` after saving but before OOF inference. Cleanup now
  occurs only after OOF. C-align seed 20261208 folds 1/2 have `PASS_TRAINED`
  receipts (3120/3020 optimizer steps); both checkpoints loaded strictly on
  CPU. Reuse them for OOF, then train the remaining 28 fits. An invalid or
  incomplete checkpoint pair stops the fold rather than being overwritten.
- **21:45 CST:** step-5 dry run revalidated steps 1–4 including the W2-R
  binding. Saved the failed state in `logs/step05_before_model_fix.state.json`.
  Detached `nohup` PID 1421746 (PPID 1, own session, SIGHUP ignored) logged
  `WAIT 5` in `logs/resume_step5_model_fix.nohup.log`: both Stage 7 P2/P3
  STATUS.json files were missing. The initial completion-only gate was
  superseded on 2026-12-13 (below). Keep at
  most two folds, slots 6–9 and total fraction ≤0.95. P-REF and AL1–AL4
  follow validation of all 30 fits and OOF outputs.
- **2026-12-13:** P2 `WAIT_PHASE1` and P3 `P3_WAITING_P2` allow ALIGN
  unless a pilot GPU PID is present. Recheck before each fit, yielding at
  fit boundaries. Recognize `P2_COMPLETE` and `P3_COMPLETE`. Remote tests:
  **52 passed**. Detached PID 2029775 resumed step 5. Both folds reused
  seed 20261208; `pilot_20261213T093357_2029778/fold_2.log` recorded
  `fit_start` and optimizer step 1/3020 for C-align seed 20261209.
