# Research status and continuation

Draft PR: https://github.com/kuo1234/time-series-research-discovery/pull/76
Branch: codex/tsad-next-round-71-75. Never merge main in this task.

Completed:
- Pinned architecture, previous failures, Fable branch and 2025–2026 literature reviews.
- G1A fixed compatibility assay: 14 tests; 20 reserved synthetic seeds, four scenarios,
  ten arms; all 800 heldout metric rows recomputed and manifests verified. NO-GO
  for this candidate; see G1A_RESULT.md. No model tuning after development.
- Layer extractor parity: exact B12 final-LN/final output match and repeat output.
- Preregistered paired waveform information diagnosis: 100 images, 1040 response
  rows; shallow locality/deep spreading observed, not detector-performance evidence.
- Complete code, numerical results, controls and review trail committed; 1.05 GB
  intermediate waveform layer tensors preserved remotely with manifest/pointer.

Outstanding before claiming task completion:
- A genuinely distinct deployable anomaly mechanism and concrete detector protocol.
- Full fair original ViT4TS/OEWK/simple baseline experiments, ablations and costs.
- Independent confirmation with appropriately scoped source/exposure audit.
- #72/#73/#75 remain reviewed hypotheses, not experimentally resolved methods.
- At least one verified incremental thesis method has NOT been found.

Do not revive this exact G1A NCE candidate by tuning/fusion. The new waveform
result justifies investigation of local evidence vs deep contextual spread,
but pristine paired-response maps are oracle diagnostics, never deployable scores.
Do not call this a completed G1B detector benchmark or a slope-matched experiment.

Remote root: kuo:~/tsad_next_round_20261113/
All currently launched runs completed (G1A handle59498, layer parity99442,
waveform57509); no live experiment to restart. Remote Python:
~/vlm4ts_phase_r/venv/bin/python. Historical ~/vlm4ts_phase_r inputs stay unmodified.
Follow-up architecture/PSM source agents hit service usage limits; no missing
reviews or source clearance may be inferred from their dispatch. Root continued
waveform implementation; its experiment has not received independent code review.

## Real-data continuation after explicit remote-data authorization

Existing remote data now used for actual exploratory experiments. See
`real_baselines/RESULT.md` and `real_probe/RESULT.md`.

- Ten fixed-selected series: five observed NAB realAdExchange and five synthetic
  Yahoo A3; original/FIXED/OEWK plus difference/median/seasonal controls. Sixty
  rows × four metrics independently recomputed from persisted aligned arrays.
- One observed NAB series: fixed-bank GPU interpolation interventions with exact
  untouched render parity and near-zero no-op score deltas. Initial invalid
  boundary/marker attempt preserved. Score-selected target turned out to be
  outside benchmark event; cannot infer true-anomaly repair failure from it.
- A separately labeled post-hoc oracle event-midpoint diagnostic was run with
  identical width and bank. P-only score drop is small and within sham ranges;
  no method increment or deployable selection has been established.

These runs supersede the earlier statement that no real-data exploration exists.
They do not complete the fair new-detector comparison or independent confirmation.

## Response to PR review 5893711004

The prospective [G2 scoring protocol](G2_DEPLOYABLE_SCORER_PROTOCOL.md) freezes the proposed offline score, reference policy, matched comparisons, ablations, effect threshold and source eligibility. The [independent waveform implementation review](reviews/WAVEFORM_IMPLEMENTATION_REVIEW.md) records the inspection scope and maintainer verification of upstream renderer defaults. G2 generator, scoring implementation, measured increment and independent replication remain outstanding. Keep PR #76 in draft.

## G2 executed

The second-review contract amendment, GPU scorer, mechanism tests, 26-arm comparisons, and MSL_P-10 exposed-data feasibility run are delivered. [G2 results](g2/RESULT.md) records a NO-GO for the current masked-context B3 scorer. The original 33-window design failed bank eligibility. The separate 117-window sensitivity ran all five pilot seeds and missed each numerical/fusion increment criterion. The single real trace also fell below strong controls and experienced 63.54% test clipping. Reserved synthetic replication seeds remain unopened. The pull request remains draft and the thesis-method objective remains open.
