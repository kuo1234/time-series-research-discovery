# S6_ALIGN implementation and readiness report

## Scope and status

This implementation follows `stage6/PREREG_ALIGN.md` v1: the four arms are
`B`, `C-full`, `C-align`, and `C-misalign`. The preregistration and
`S6_W2R` source directory were not edited. No natural-data fit, OOF prediction,
P-REF score, or research metric has been produced.

The code and synthetic path are verified. A formal pilot is **not ready to
start** until the approved fp16-store and P5 raw-signal/label staging locations
are available and the copied source files have been SHA-256 verified. The
preflight intentionally rejects a non-fp16 token store.

## Implemented contract

- All arms use the frozen W2-R selection, K=8, deduplication, masks, fold
  standardizer, group sampling, targets, optimizer and parameter inventory.
  `B` uses the W2-R summary path; the other arms use full pair features.
- `C-align` estimates a coarse shift from raw `Data` only, then soft-matches
  within the same row and ±1 column (`τ=.05`). `C-misalign` uses the same band
  width and fixed seed `20261221`, excluding centers within ±1 column of the
  estimate. Low confidence and a missing legal control center fall back to the
  exact C-full pair; receipts count both fallback and same-patch selection.
- Alignment code receives no labels or event/copy metadata. `raw_signal.py`
  reads only the CSV `Data` column.
- Training and P-REF inference preserve metric-free OOF outputs. Training logs
  epoch, step, materialization/step timing, and fit wall time.
- `run_align_pilot.sh` runs preflight first, then launches up to four fold
  workers by default. The fold workers reserve GPU capacity through the shared
  W2-R resource ledger, require the matching preflight receipt, and write to a
  separate output root.
- `verify_align_copy.py` creates a source-side manifest for only the fp16
  token store, compact selection arrays, fold indexes, and PCW-state files
  required by the unchanged W2-R store loader under the approved Kuo source.
  Its staged-side mode hashes every copy, rejects extra files, and creates the
  receipt required by preflight and the fold runner.
- `run_align_pref_scores.py` uses the frozen P-REF cache only; the analysis
  applies the preregistered group bootstrap, AL1–AL4, source-stratum guards,
  AP, 1% event recall, event-length terciles, fallback/match diagnostics, and
  fit timing summaries.

## Verification performed

- Local `compileall`: passed.
- Local S6_ALIGN pytest: **12 passed, 2 skipped**; the skips require Torch, which
  is not installed in the local Python environment.
- On `lab2`, S6_ALIGN pytest: **14 passed, no skips**. Pytest and pandas were
  installed only in a unique temporary verification directory because the
  selected base interpreter did not include them; no shared environment was
  changed.
- On `lab2`, synthetic four-arm, one-epoch integration smoke: passed in about
  2.05 seconds. Each arm completed one optimizer step and eight-window inference;
  all arms had **603,521 parameters**. This was synthetic-only and computed no
  metrics.

## Remaining gate

`lab2` has CUDA but the required `~/HDD` token store and P5 inputs are not
staged there. Confirm the approved destination for the read-only source
`kuo:~/HDD/S6_W2R_RUN_20261210/` and for P5 raw `Data` plus point labels. On
`kuo`, create a source SHA manifest with `verify_align_copy.py source-manifest`;
after copying only its listed files, verify them on the lab host with
`verify_align_copy.py verify-staged`. The resulting receipt is mandatory for
preflight and `run_align_pilot.sh`. Stop without fitting if the staged
token-store/index, fold membership, raw-signal geometry, labels, or parameter
checks fail.

No formal fits, OOF predictions, P-REF scores, AL decisions, or result claims
exist yet.
