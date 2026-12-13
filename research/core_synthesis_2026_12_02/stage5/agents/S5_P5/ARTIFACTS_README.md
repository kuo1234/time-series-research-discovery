# S5-P5 R10 audit supplement

This supplement addresses **R10 P5-7** without changing or rerunning any
research result. It preserves the prior `S5_P5_REPORT.md` and the frozen
`results_final` receipts. No raw ECG/signal data, labels, model weights, or
large token caches are included.

## Included files

### Executed code — `code_executed/`

- The `p5_*.py` and `rr_features.py` files are the remote `code_s1fix`
  execution versions, not the older working copies. `upstream/` contains the
  imported S4/S5-P2/S5-P3/S5-P4 source dependencies used by these scripts.
- `legacy/` preserves the older P5 trainer and its imported P5 source modules
  plus the available legacy training launchers. They are included because
  historical EGR-old/APP training receipts refer to the older trainer.
- `launchers/` contains the captured GPU, OOF and probe launch scripts;
  `tests/` contains the captured focused tests.
- `DEPENDENCIES.txt` records the remote Python/package environment.
- `rebuild_r10_artifacts.py` is a **supplemental, CPU-only projection and
  arithmetic checker** written for this audit supplement. It is not part of
  the original experiment and does not train, infer, read raw signals/labels,
  or rerun evaluation.
- `SOURCE_SHA256SUMS` records SHA-256 for every file in this directory except
  the manifest itself. It is generated after all files are in place.

Fingerprint interpretation:

- Individual file SHA-256 values are listed in `SOURCE_SHA256SUMS`.
- The P-REF execution receipt's aggregate fingerprint is
  `b60414257760948bc6f1ff898ca60a5d321ec3e9f32e8efe61b825b8b924807d`.
  It uses the concatenation, in `p5_probe.py`'s `_pref_code_fingerprint()`
  order, of each filename, a NUL byte, and that file's bytes:
  `p5_probe.py`, `p5_pref.py`, `p5_pref_analysis.py`, `p5_development.py`,
  `p5_models.py`, `p5_nonlearning.py`, `rr_features.py`. This is an aggregate
  fingerprint, not any one file's SHA.
- P-REAL's `run_code_sha256` is
  `49cdda89cc48aac8c2d121a74e6b00ed4c8ce031970ed80f5747cbbcca74e107`.
  Its `_real_code_fingerprint()` hashes a canonical JSON inventory of five
  absolute remote source paths and their file SHA-256 values
  (`p5_real.py`, `p5_real_analysis.py`, `rr_features.py`,
  `p5_development.py`, `p5_parity.py`). The absolute paths are rooted at
  `/home/p76141495/core2612/S5_P5/code_s1fix`; the code files here are the
  corresponding copied bytes. The earlier per-sequence chunk-code
  fingerprint `9d99edfb...` is separately recorded in the P-REAL receipt and
  is not the final aggregation run fingerprint.
- S1-fixed training receipts record `p5_development.py`'s SHA-256
  `36cf31db84af14932582a6a42faafe993adcc35374d3ea427147a89326338102`.
  The preserved legacy trainer at `code_executed/legacy/p5_development.py`
  has SHA-256 `0a5bcd2463908e27e52a0fece07af2c6b2e6ef4c6a74044702bfc2ea0694f67c`,
  matching the majority of the legacy EGR-old/APP model receipts.
- One legacy receipt (`models/oof/fold1/EGR_old/seed20261208.json`) records
  `code_sha256=bc8bc36dd8d8a83a1081dd0b676cdd6ea112cc3e58228f70378a796734d58f2b`.
  That exact source was not found in the remote `S5_P5` tree or among the
  scanned Python sources in `core2612`; the available legacy trainer does not
  match it. The receipt is preserved, but this one historical source
  fingerprint remains unresolved and is not represented as matched.

The captured launchers refer to the original remote paths and shared GPU
ledger. They are provenance/reproduction references, not ready-to-run local
commands: the original datasets, S4 cache/weights, checkpoints and token
caches are intentionally absent.

### Compact results and provenance — `results_final/artifacts/`

- `sequence_group_fold.csv`: D-A's frozen sequence → group/stratum/split/fold
  mapping (511 rows).
- `d_a_per_series_metrics.csv`: source D-A per-series VUS-PR/AP metrics. Its
  SHA-256 matches `d_a_evaluation.json`.
- `d_a_group_contrast_vectors.csv`: group-ID keyed vectors for each of the
  24 reported D-A contrasts, including EGR-RR − EGR-old and EGR-RR − RR-shuffle.
  Contrasts are recalculated from the copied per-series table with the
  evaluator's sorted group means.
- `d_b_per_record_metrics.csv`: source D-B per-record/per-unit metrics.
- `d_b_unit_contrast_vectors.csv`: unit-ID keyed differences for all 13
  reported D-B contrasts; values and sorted-unit order are checked against
  `d_b_evaluation.json`.
- `p_ref_e1f_z.csv`: the compact E1-F fixed-A z source table (17 groups,
  including the separately marked lineage-excluded group). The original
  source is under 20 MB and its hash matches the P-REF run receipt.
- `p_ref_group_shape_arm_scores_scales.csv`: projected long table retaining
  group, shape, arm, method, query score, A baseline, difference, fixed-A IQR
  and MAD scales, epsilon floor, and both standardized scores. The z formulas
  are checked against the source table. `group_status` distinguishes the 16
  primary groups from the separate lineage-excluded group.
- `p_ref_query_anchor_scores.csv` and `p_ref_a_anchor_calibration.csv`:
  compact source measurements supporting anchor coverage and calibration.
- `p_real_group_proxy_summary.csv`: P-REAL group-level aggregation table; its
  SHA-256 matches the P-REAL evaluation receipt. It retains group IDs and
  summary metrics, without anomalous patch rows or sequence-level signal data.
- `artifacts/provenance/`: P-REF/P-REAL run manifests, the P-REAL
  aggregation-recovery receipt and pre-recovery manifest, plus OOF/full-pool
  training task and model receipts. These are provenance records, not model
  checkpoints.
- `ARTIFACT_SHA256SUMS` lists every artifact/provenance file except the
  manifest itself.

The original P-REF raw distance/RR table is about 208 MB and is intentionally
not included. The compact E1-F score table and calibration are sufficient for
the requested group × shape × arm score/scale audit. The omitted large table,
data/cache inputs and any model weights are not needed to regenerate the
included projections or group/unit contrast vectors.

## Receipt mapping

| Evidence | Frozen receipt / source | Audit linkage |
|---|---|---|
| Overall P5 decision and 11 final artifact hashes | `results_final/p5_development_final_receipt.json` | `PASS_P5_DEVELOPMENT_COMPLETE`, decision `STOP`; source evaluation JSONs remain untouched |
| D-A sequence and score table | `results_final/d_a_evaluation.json` | `per_series_metrics_sha256`; 511 sequence rows, 381 groups in the evaluation scope |
| D-B record and unit results | `results_final/d_b_evaluation.json` | `per_record_metrics_path`; compact unit vectors checked against every recorded `unit_differences` vector |
| P-REF source table and run | `results_final/p_ref_a_evaluation.json`, `artifacts/provenance/p_ref_run_manifest.json` | E1-F source SHA; run `p_ref_e1h_s1fix_retry2`, 17 group artifacts, P-REF code fingerprint above |
| P-REAL summary and run | `results_final/p_real_evaluation.json`, `artifacts/provenance/p_real_run_manifest.json` | group-summary SHA, final run-code fingerprint above; 511 series / 380 groups in the P-REAL evaluation |
| Training scope and implementation provenance | `artifacts/provenance/training_tasks/`, `model_receipts/` | Captured OOF/full-pool task receipts and selected arm model receipts; no checkpoints included |

The final P5 receipt hashes its listed summary/manifests, not each source-code
file. Therefore the per-file code hashes and aggregate P-REF/P-REAL
fingerprints above are reported separately rather than presented as hashes
that the final receipt itself contains.

## R10 audit recalculation

Run from the repository root with Python, NumPy and pandas installed:

```bash
python3 research/core_synthesis_2026_12_02/stage5/agents/S5_P5/code_executed/rebuild_r10_artifacts.py
```

The script verifies the D-A and P-REF source hashes against their evaluation
receipts, checks each reconstructed D-A group mean, checks every D-B unit
vector against its receipt, verifies the fixed-A z/MAD equations, and writes
the three ID-aligned D-A/D-B tables and the P-REF score/scale projection.
It prints row counts and explicitly reports that no evaluation was rerun.

To independently recalculate registered P-REF group-bootstrap contrasts from
the projected table, call the captured analysis helper (seed and replicate
count are frozen in `p5_pref_analysis.py`):

```bash
PYTHONPATH="research/core_synthesis_2026_12_02/stage5/agents/S5_P5/code_executed" python3 - <<'PY'
import pandas as pd
from p5_pref_analysis import contrast_table

scores = pd.read_csv("research/core_synthesis_2026_12_02/stage5/agents/S5_P5/"
                     "results_final/artifacts/p_ref_group_shape_arm_scores_scales.csv")
result = contrast_table(
    scores, value_column="fixed_A_z", left_arm="D5", right_arm="C5",
    method="PCW_k3", scale="E1-F fixed-A z", group_column="group_id",
    expected_groups=16,
)
print(result["difference"], result["ci_low_2_5"], result["ci_high_97_5"])
PY
```

For D-A, `d_a_group_contrast_vectors.csv` is already the group-level vector
used for the reported contrast; aggregate `difference` by `stratum`, `left`,
and `right` to reproduce point estimates. For D-B, aggregate
`d_b_unit_contrast_vectors.csv` the same way by `scope`, `left`, and `right`.
The P-REAL aggregation CSV directly supports group-level descriptive
recalculation. These are result-table recalculations, **not** independent
re-execution of model inference or raw-label VUS calculation. Re-running the
original pipelines would require the excluded private inputs, caches,
checkpoints, and remote runtime.

## Integrity and scope

No score, evaluation summary, decision, or result receipt was edited. Added
CSV projections preserve source row values and IDs; they only select columns
or compute group/unit differences from already-frozen outputs. All included
individual files are below 20 MB. Hash manifests are generated last and omit
only their own manifest file.

This supplement does not mirror every path listed by the original 11-entry
final receipt; it includes the source tables, run/training provenance, and
code requested for the R10 P5-7 audit. The pre-existing final evaluation JSONs
and the original receipt are unchanged.
