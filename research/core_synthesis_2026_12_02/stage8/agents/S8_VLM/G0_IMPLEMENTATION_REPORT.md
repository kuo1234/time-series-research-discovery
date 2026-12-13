# Stage 8 G0 ledger: synthetic implementation report

**Status:** `IMPLEMENTED_SYNTHETIC_ONLY`
**Scope:** fixed-candidate event bridge, post-selection diagnostic ledger, and
synthetic packet/resource guards. No real DEV sequences were read or analyzed.

## Frozen selector and event bridge

`g0_ledger.py::select_fixed_candidates` is label-free and mirrors the selector
in `stage6/agents/S6_W0/s6_analysis.py::fixed_candidate_budget`:

- candidate window 240 samples; stride 60; append the terminal window if needed;
- candidate score is the mean point score in the window;
- budget is `ceil(1% × number of candidate windows)`, with minimum 1;
- ties use ascending start index; greedy NMS requires start distance ≥120;
- the selector API does not accept labels. Labels are used only afterward to
  form half-open events and measure candidate/event overlap.

This score-only adapter intentionally avoids the reference selector's
`NO_POSITIVES` early return on all-normal sequences. It transfers only the
candidate-selection behavior, not the reference function's label-based recall
output.

## Ledger contents and fixed classifications

For each selected H0 candidate, the ledger stores event overlap, unmatched/
near-event status (240-sample radius), reference-contamination and rare-normal
tags when supplied, and cheap-numeric reject decisions when available. These
annotations are multi-label diagnostics, not causal claims. A candidate's
off-event fraction is recorded only for matched-event candidates as a boundary
excess diagnostic; `>=0.50` is tagged `wide_boundary_candidate`. This is not a
deployable boundary edit. An explicit candidate override can preserve a truly
empty output from an upstream detector; the fixed 1% selector itself always
returns at least one window for a sequence of sufficient length.

The event bridge reports baseline capture and the HEADROOM-A1 mutually exclusive
H0-miss family in its fixed priority:

1. `R_can_rescue`
2. `Q_can_rescue`
3. `only_RQ_can_rescue`
4. `budget_or_NMS_failure` when an event point reaches the stable top-1% point
   threshold but no selected candidate overlaps it
5. `no_local_separable_signal`

Image time coverage is reported separately from rendered event width in pixels.
This applies to missed events as well as candidates, so it distinguishes an event
outside the displayed time support from one inside the chart but poorly
resolved. The `<2 rendered pixels` flag is a resolution warning only; it does
not assert whether a human or model can visually recognize an event. Numeric
decisions are counted only when supplied by a verifier; the ledger does not
invent or fit one.

## Synthetic verification

The tests check selector ties/NMS/terminal-window behavior, label independence
including an all-normal fixture, event matching, all five miss-family branches,
resolution diagnostics, packet schemas, empty-packet no-call handling,
repeat-ID determinism, the exact 216-call ceiling, and RAM/GPU resource guards.

In addition, three deterministic synthetic score vectors (lengths 500, 20,000,
and 20,001) were compared against the frozen Stage 6 selector and produced
exactly identical selected starts. The reference implementation requires at
least one positive label to avoid its `NO_POSITIVES` early return; a synthetic
sentinel was used only for that parity check, and only `selected_starts` were
compared. The Stage 8 selector itself receives no labels.

The tested inputs are synthetic Python arrays and generated PNGs. No VLM
inference or host service startup occurred. See the test run reported in the
session/final response for the current pass count.

## Interpretation and remaining gates

- This ledger is not a G0 result on exposed DEV, and it says nothing about the
  amount or causes of real natural-data errors.
- The prior `experiments/vlm4ts_g0/` verdict `G0_PROTOCOL_INVALID` is unchanged.
- `G0_SYNTHETIC` output must not be used as a G1 gate, P3 gate, EDB selection
  input, or S7 preregistration amendment.
- A real DEV run requires a separate, read-only data adapter, artifact/hash
  manifest, and an owner-approved information-state receipt. It is outside the
  synthetic-only work completed here.
- A zero-call compatibility check on lab/lab2 would still not validate model
  vision quality. At this time neither host has vLLM or the selected model
  cached, so this work did not install/download either.
