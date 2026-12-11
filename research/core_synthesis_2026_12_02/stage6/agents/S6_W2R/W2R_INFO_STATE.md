# W2-R information-state ledger

## Scope and freeze

- Governing amendment: W2-A2 in `PREREG_W2.md`, written before any C-series evaluation metrics.
- This ledger records the implementation/monitoring agent's contact with intermediate outputs. It does not establish what the principal or other people saw.
- No W2-R evaluation analysis was launched by this agent during the contacts below. Training diagnostics are distinguished from OOF scores and evaluation metrics.

## Contact history

| Time (+08:00) | Role / action | Outputs contacted | Information exposed |
|---|---|---|---|
| About 13:36, 2026-12-11 | Execution monitor; status-only check (per session checkpoint) | Store completion, fit counters, coordinator/watchdog/supervisor liveness, resource snapshot | Store 511/511; A/B 30/30; C 6/15; C-shuffle 4/15. No analysis had started. No OOF predictions or evaluation metrics were opened in that check. |
| After about 13:36 and before 13:51, 2026-12-11 | Implementation/monitoring agent; investigated slow fits | Fold 1/2 training logs, completed fit receipts, recovery/supervisor state, process I/O/page-fault counters, GPU/resource status | Training progress, wall time, token-read/materialization timings, CPU/RSS/page-fault/I/O diagnostics, and training `epoch_losses` embedded in completed fit receipts were exposed. These are training diagnostics, not evaluation outcomes. No OOF score files, probe scores, labels, group metrics, or analysis results were opened. |
| 13:51:56, 2026-12-11 | Implementation/monitoring agent; read-only liveness/resource/progress check | Coordinator/watchdog process state, supervisor JSON, fold 3/4 training logs, available RAM and GPU utilization | Folds 1–2 had completed; folds 3–4 were active at optimizer step 65 in their first C fits; fold 5 was pending. Current recorded GPU allocation was 0.85 and available RAM about 43 GiB. The supervisor record also contains fit receipts/training losses for completed folds. No OOF predictions or evaluation metrics were opened. |

## Evaluation-output boundary

- The W2-I preregistration records that, at its amendment point, the principal had not seen A/B outer-fold metrics and the implementation agent had not opened them. This ledger does not extend that claim to other people or later times.
- During the contacts recorded here, the agent did not read OOF prediction arrays, P-REF scores, labels, group-level metrics, bootstrap results, or a W2-R analysis artifact.
- Source code, preregistration text, selection-count logic, and synthetic test fixtures were inspected. The contract test module could not be collected locally because the available Python environment lacks `torch`; `py_compile`, the synthetic CPU-only K=8 selection-count check, and three extracted CPU-only W2-A2 contract tests passed. These targeted checks are not a substitute for the full contract suite.
- Training remains active. Add a timestamped entry here before any role opens evaluation outputs, and record the exact output class and whether it contains metrics or labels.
