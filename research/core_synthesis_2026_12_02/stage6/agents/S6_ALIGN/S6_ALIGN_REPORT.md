# S6_ALIGN implementation and readiness report

## Scope and status

This follows `stage6/PREREG_ALIGN.md` v1 as amended by ALIGN-A1
(`7e71a29`). The comparison still has four arms: `B`, `C-full`, `C-align`,
and `C-misalign`. ALIGN-A1 reuses W2-R `B` and `C` fits/OOF as `B` and
`C-full`; only `C-align` and `C-misalign` are newly trained (5 folds × 3 seeds
× 2 arms = 30 fits). No natural-data fit, OOF prediction, P-REF score, or
research metric has been produced.

Formal ALIGN remains **blocked** until W2-R primary `C` and `C-shuffle` have
all five fold receipts and 30 fit receipts per arm. The latest Kuo supervisor
receipt observed is still `W2R_TRAINING_SLOTS_LAUNCHING`, with active workers
on folds 1–2 and no completion receipts; the sequence-index impact audit
reports `PASS_NO_COMPLETED_FIT_AFFECTED`.

## Implemented contract

- Training uses the common frozen W2-R `C` selection, fold scaler, targets,
  group sampling, optimizer, masks, and parameter budget. The ALIGN batch
  source plans candidates without token reads, deduplicates global file rows,
  gathers the fp16 memmap in sorted offset order, then performs candidate
  gathering/matching on the GPU per microbatch.
- `C-align` uses raw `Data` only for bounded shift estimates and same-row,
  ±1-column soft matching (`τ=.05`). `C-misalign` uses the same band width and
  fixed seed `20261221`; confidence failure and illegal controls fall back to
  the exact selected C-full patch. Labels/event metadata are never passed to
  alignment.
- Fold workers validate the frozen W2-R B/C checkpoint identities, fold
  standardizers, and held-out OOF geometry before writing ALIGN outputs.
  Analysis and P-REF scoring read W2-R B/C directly rather than copying or
  retraining those arms.
- The pilot launcher is capped at two folds, reserves slots 6–9 through the
  shared ledger, and uses a 0.05 GPU memory fraction. Preflight fails closed
  unless the W2-R primary supervisor and fold/fit receipts are complete.
- The real-data smoke mode is isolated: one fold, one training-only sequence,
  one epoch, 0.05 GPU fraction, and no metrics or OOF output. It refuses to run
  while W2-R or Stage 7 owns GPU processes. The approved W2-R fp16 store can be
  SHA-verified in place with a receipt written outside the protected source
  tree; no duplicate store copy is required.

## Verification performed

- Local `compileall` and shell syntax checks: passed.
- Local S6_ALIGN tests: **15 passed, 2 skipped** because local Python lacks
  PyTorch.
- Kuo isolated deployment at
  `~/core2612/S6_ALIGN_A1_VERIFY_20261211`: **17 passed**.
- Kuo synthetic four-arm one-step integration smoke: passed; each arm completed
  one optimizer step and eight-window inference, all with **603,521 parameters**.
  The C-align/C-misalign smoke additionally matched the deduplicated candidate
  gather against the frozen pair-view output. This was synthetic-only.
- No files under the W2-R store/training root or the Stage 7 staging tree were
  modified. No commit or push was made.

## Current blocker and next gate

At the latest Kuo check, GPU utilization was **95%** and the W2-R supervisor
still had active folds 1–2 with no completed fold receipts. The real-data GPU
smoke was therefore not started. Recheck protected GPU load and slot
availability before running it.

After the smoke passes, wait for W2-R primary completion; then rerun the
ALIGN preflight against the approved read-only Kuo store/copy receipt and P5
raw `Data`/training labels. Only after that preflight passes may the launcher
start the 30 new ALIGN fits. AL1–AL4 remain uncomputed; report all outcomes
without changing the preregistered criteria.
