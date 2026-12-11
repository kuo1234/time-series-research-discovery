# S6 W2-Q execution report

**Status:** full training, OOF/probe inference, and full analysis completed;
all execution receipts passed. The final analysis covered 511 sequences /
381 groups. Three of the six preregistered guards passed and three failed
(`all_guards_pass=false`); execution success is not a pass of the research
hypotheses. Final estimates and the S6-A11 descriptive sensitivity are
reported below.

## Frozen inputs and execution

- P5 pool: 511 sequences, 381 groups, 101,998 windows; frozen five-fold map.
- Frozen W1 material manifest: SHA-256
  `227132941d02606f758c1405ea9e5c3990c7caacb29447c510d859b956ad6179`.
- Frozen W1b' pre-count: 13 primary groups.
- Token-store parity, source-copy hashes, and the full token-store receipt passed.
- Retry4 completed and validated all intervention assets. Its smoke-training
  attempt stopped at the receipt gate before training because the frozen
  token-store lineage hash is nested under `inputs`; the reader has been fixed
  to accept that schema. The failed smoke log is retained.
- Retry5 completed the four-task smoke grid and wrote its validated
  `SMOKE_ONLY_NOT_RESULT` receipt. The orchestration then stopped before
  inference because the pipeline script was replaced while that shell process
  was reading it during code synchronization. No full training or inference
  began.
- Retry6 reused that smoke receipt, then inference smoke exposed an invalid
  uniqueness assumption: a frozen group can contain multiple P5 series. The
  inference lookup now resolves the material by its frozen `(group, series)`
  identity and validates the fold.
- Retry7 passed inference smoke. Smoke analysis then stopped on a separate
  pandas `Series.T` attribute collision while reading the frozen `T` length
  column; the lookup now uses `pool_row["T"]`. No full training began.
- The retry7 resume passed all smoke receipts and entered full-grid setup, but
  Q0/fold 1 stopped while opening frozen sequence memmaps at the lab's soft
  `RLIMIT_NOFILE=1024` (`EMFILE`). It failed before the first optimizer step
  and wrote no full-training checkpoint or receipt; peak RSS was about 1.14
  GiB. The pipeline now raises only its child-process soft descriptor limit to
  4096 (hard limit is 1,048,576); it does not change the 11-GiB RSS guard.
- Retry7 resume2 reused the validated retry4 assets and all three smoke
  receipts, then restarted the full grid with the raised descriptor limit.
  It completed all 60 full tasks; the validated grid receipt is preserved.
- Full inference completed with 6,132 OOF predictions, 480 W1 probe records,
  and 156 W1b′ primary probe scores; the validated inference receipt is
  preserved.
- The initial full-analysis attempt stopped at its first natural OOF VUS-PR call:
  `lab.vus_pr` imported `tsbad_basic_metrics_v1_5`, which imports `sklearn`;
  the lab environment has no `sklearn` (`ModuleNotFoundError`). The error log
  is preserved as `W2Q_ANALYSIS_FAILURE_RETRY7_RESUME2.log`; that attempt's
  result writer had not run, so it produced no full-analysis result.
- Following the subsequent instruction permitting environment-only correction,
  I created an isolated runtime overlay under `runtime_deps/sklearn_1_7_2/`;
  the base lab environment and scorer were not changed. The exact package and
  wheel hashes, Python/platform details, scorer-file hashes, and synthetic-only
  VUS smoke are recorded in
  `W2Q_SCORING_DEPENDENCY_RECEIPT_RETRY7_RESUME3.json`.
- A VUS smoke using the frozen Stage 4 lab wrapper and vendored scorer returned
  a finite, deterministic value on synthetic data. This is only an environment
  check, not a W2-Q result. The retry7-resume3 serial run then remained active
  for 4 h 19 min with an empty stdout log and no full-result JSON. After
  reviewing its runtime and a diagnostic thread benchmark, I stopped only my
  own analysis PID 126315; no other user's process was signalled. Its empty log
  and RSS log are retained as `W2Q_ANALYSIS_INTERRUPTED_LOG_RETRY7_RESUME3.log`
  and `W2Q_ANALYSIS_RSS_INTERRUPTED_RETRY7_RESUME3.jsonl`.
- The serial-run diagnostic showed 63 threads and OpenBLAS configured for 32
  threads. On one high-event frozen sequence, the same VUS-PR call took 147.3 s
  with one BLAS thread versus 213.5 s with 32 (and 148 versus 3,533 process CPU
  seconds); the result was identical. This diagnostic is not a W2-Q result.
  Reproduction details and frozen-input hashes are in
  `W2Q_ANALYSIS_HIGH_EVENT_BENCHMARK_RETRY7_RESUME3.json`.
- The analysis now parallelizes independent frozen sequences with 32 spawned
  workers, caps each worker's BLAS/OpenMP pools at one thread, logs progress
  every ten sequences, and monitors aggregate RSS for the guarded process
  group; the analysis process group runs at nice level 10. The first
  orchestration retry used the wrong assets-receipt path and stopped before
  writing assets; its build failure is preserved in
  `W2Q_ASSET_BUILD_FAILURE_RETRY7_RESUME4.log`. The next lacked `threadpoolctl`
  in its worker environment; its failure log and RSS trace are preserved as
  `W2Q_ANALYSIS_FAILURE_RETRY7_RESUME5.log` (SHA-256
  `107615cac26bbc086251bfe83aec2439c429bf3a5a58bc5bbf30afbf0f608487`) and
  `W2Q_ANALYSIS_RSS_RETRY7_RESUME5.jsonl`. Retry7-resume6 explicitly prepended
  the already-audited isolated sklearn overlay to `PYTHONPATH` and passed
  provenance for all 6,132 OOF and 480 probe records. It completed 120/511
  sequences in 494 s; aggregate RSS peaked at 4.57 GiB, below the 11-GiB guard.
  The RSS monitor then raised `ProcessLookupError` while reading `/proc/<pid>/stat`
  for a process that had exited between directory enumeration and file read.
  This was a monitor race, not an RSS-limit event or a metric failure; the guard
  terminated the analysis before a result was written. The failure stdout,
  RSS trace and driver log are preserved as
  `W2Q_ANALYSIS_FAILURE_RETRY7_RESUME6.log` (SHA-256
  `25a535983bd8a80b77a04d78ef40e98cac4f53188d4808af291e0ab06fa44c0b`),
  `W2Q_ANALYSIS_RSS_RETRY7_RESUME6.jsonl` and
  `W2Q_PIPELINE_RETRY7_RESUME6_DRIVER.log`. I fixed the monitor to treat
  `OSError` races as exited processes and added two regression tests; both
  passed. Retry7-resume7 then completed all 511 sequences and W1 probes with
  the same validated assets and scores. It ran 32 sequence workers with one
  BLAS/OpenMP thread each; the process-group RSS peak was 4,638.6 MiB against
  the 11,000-MiB guard. The analysis finished at `2026-12-11T03:56:33Z`.
  No scorer, model, frozen input, score artifact, or estimand was changed, and
  no retraining or reinference was done.
- AP evaluation uses the existing Stage 6 threshold-group implementation;
  parity with `sklearn.metrics.average_precision_score` passed on 400
  deterministic tied-score/binary-label vectors, avoiding an undeclared
  scikit-learn dependency in the lab training environment.
- The full 40-group asset store is now built and validated. Its receipt records
  the one W1a point-seam fallback above.
- The principal adopted this operational fallback as S6-A11 in the plan.
- Retry4 through retry7 logs and prior outputs remain untouched. Resume2 used
  distinct retry-specific logs and reused validated assets and smoke receipts.

## R11 §11 reporting contract and operationalization

- Before opening any full OOF score, I checked the analysis runner against
  R11 §11 and found it computed only Q2−Q1 and Q2−Q3 paired contrasts. I added
  a separate group-bootstrap Q1−Q0 contrast for natural OOF metrics and W1a /
  W1b′ probes. This is descriptive of the layer/input-capacity change; it does
  not alter any preregistered guard, threshold, or model. The three required
  contrasts are now centralized and covered by a unit test.
- The six frozen primary checks remain exactly those in Stage 6 §5: Q2−Q1 and
  Q2−Q3 primary-halo CIs below zero; Q2−Q1 1% long-event recall ≥−0.02; Q2−Q1
  W1a weak-probe AP ≥0; Q2 W1b′ context contrast no lower than Q1; and Q2−Q1
  VUS-PR ≥−0.01. The benign-pair exclusion is descriptive only and reports
  each of these six checks plus whether their all-pass conclusion changes.
- To satisfy the R11 §11 request to inspect every seed and source family, the
  full analysis now adds descriptive natural-OOF summaries and the three paired
  contrasts by seed and frozen `stratum` / `source_stem`, alongside the
  preregistered three-seed ensemble. These do not create extra gates.
- The W1a reporting also retains the absolute raw-scale normal-repeat
  `ΔQ` contrast (in addition to its anchor-normalized version), as requested
  by R11; it is descriptive and does not create another gate.
- Frozen P5 labels are binary and contain no weak-event subtype mask. The
  report therefore gives the existing W1a weak-event AP as a synthetic probe
  and marks a separate natural weak-event AP as not identifiable from the
  frozen labels; no post-result weak-event definition was introduced.
- Full training receipt diagnostics now include per-arm parameter counts, every
  fold/seed's Q1 teacher checkpoint and SHA-256, per-fold eligible W1b′ group
  counts and sampled context-pair totals, each loss and gradient summary,
  effective-label-mask verification (the injected +6σ point is excluded from
  nuisance loss), and OOF provenance/resource receipts. No plan file was
  changed.

## Full-run outcome and R11 §11 checklist

### Run disposition and final analysis status

The 60/60 training grid and the full OOF/probe inference both passed their
receipt contracts. The **initial** full analysis attempt did not pass: on its
first natural OOF VUS-PR calculation, `stage4/agents/S4_MAIN/lab.py::vus_pr` imported
`tsbad_basic_metrics_v1_5`, which imports `sklearn`; the active lab Python
environment raised `ModuleNotFoundError: No module named 'sklearn'`.
`run_w2q_analysis.py` failed before writing the full analysis result. The
analysis error log is retained in
`W2Q_ANALYSIS_FAILURE_RETRY7_RESUME2.log` (SHA-256
`b2383ecf17a427111b460b7773a35884a8e9355b6162563d690c7cbb986bf51d`).

After authorization to correct environment errors, scikit-learn 1.7.2 and its
required runtime packages were made available through the isolated overlay
documented below; the scorer implementation and frozen lab files remain
unchanged. The retry7-resume3 serial analysis was stopped without a result and
retry7-resume6 was stopped by an RSS-monitor `/proc` race. After the monitor
race fix and regression tests, retry7-resume7 completed the full analysis with
status `PASS_W2Q_ANALYSIS`: 511 sequences, 381 groups, and no coverage
exclusions. The result includes all three natural-OOF contrasts, the six
primary guard decisions, W1a/W1b′ probe summaries, seed/source-family
summaries, and the registered S6-A11 descriptive sensitivity. This status
records successful execution and contract validation only; the guard outcome
is three passes and three failures.

| Final analysis artifact | SHA-256 |
|---|---|
| `W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json` | `f8b2d88b53d6351232aad2c52df51b754d7c1988542008759d9d2d991ff2e1c5` |
| `W2Q_ANALYSIS_LOG_RETRY7_RESUME7.log` | `6ed7a919cb5978256d74445cc60f3872a5a1cf34332a83123e459e6008cb5e75` |
| `W2Q_ANALYSIS_RSS_RETRY7_RESUME7.jsonl` | `6214cea03d2796044981ac4b63fe67900accef603b8c58de5098e3753173ef6e` |
| `W2Q_PIPELINE_RETRY7_RESUME7_DRIVER.log` | `ddfa8e095abf257907abedba6fffd0e88f3bd2dce60e2fba20e7c51ffcab5c90` |

The result records runner SHA-256
`90ddd7204c0e1abe0d457b3280a584aa7ab31751e38a856f1e1f181f5c09c300`,
matching the local `run_w2q_analysis.py`. The resource trace contains 10,380
samples; its process-group peak was 4,638.6 MiB. No retraining, reinference,
scorer substitution, or estimand change occurred during this analysis.

### Natural OOF arm summaries and paired contrasts

The following are three-seed ensemble estimates. Contrasts use the registered
group-level paired bootstrap; intervals are 95% CIs. Halo is a burden metric
(lower is preferable). Long-event coverage uses the fixed 1% candidate budget.

| Arm | Candidate recall @ 1% | Long-event coverage @ 1% | Primary halo | Point AP | VUS-PR |
|---|---:|---:|---:|---:|---:|
| Q0 | 0.4388 | 0.4709 | 24.1008 | 0.4094 | 0.7950 |
| Q1 | 0.4511 | 0.4803 | 26.2747 | 0.4140 | 0.8024 |
| Q2 | 0.4512 | 0.4880 | 26.1484 | 0.4225 | 0.8056 |
| Q3 | 0.4522 | 0.4796 | 25.3325 | 0.4185 | 0.8045 |

| Contrast | Metric | Estimate | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| Q1−Q0 | Primary halo | 2.1739 | [0.6928, 3.7467] | 173 |
| Q1−Q0 | Long-event coverage @ 1% | 0.0094 | [−0.0276, 0.0463] | 173 |
| Q1−Q0 | Point AP | 0.0046 | [−0.0026, 0.0115] | 381 |
| Q1−Q0 | VUS-PR | 0.0074 | [−0.0008, 0.0156] | 381 |
| Q2−Q1 | Primary halo | −0.1263 | [−1.6266, 1.3785] | 173 |
| Q2−Q1 | Long-event coverage @ 1% | 0.0078 | [−0.0262, 0.0413] | 173 |
| Q2−Q1 | Point AP | 0.0085 | [0.0027, 0.0147] | 381 |
| Q2−Q1 | VUS-PR | 0.0032 | [−0.0031, 0.0096] | 381 |
| Q2−Q3 | Primary halo | 0.8159 | [−0.9067, 2.4808] | 173 |
| Q2−Q3 | Long-event coverage @ 1% | 0.0085 | [−0.0263, 0.0438] | 173 |
| Q2−Q3 | Point AP | 0.0040 | [−0.0021, 0.0102] | 381 |
| Q2−Q3 | VUS-PR | 0.0011 | [−0.0053, 0.0074] | 381 |

### Preregistered guard decisions

| Frozen check | Estimate and 95% CI | Decision |
|---|---|---|
| Q2−Q1 long-event coverage ≥ −0.02 | 0.0078 [−0.0262, 0.0413], 173 groups | PASS; threshold is met, but the CI does not establish improvement |
| Q2−Q1 primary-halo CI entirely below zero | −0.1263 [−1.6266, 1.3785], 173 groups | FAIL; CI includes zero |
| Q2−Q3 primary-halo CI entirely below zero | 0.8159 [−0.9067, 2.4808], 173 groups | FAIL; CI includes zero |
| Q2−Q1 W1a weak-C synthetic-probe AP ≥ 0 | −0.0040 [−0.0578, 0.0489], 40 groups | FAIL; point estimate is below zero |
| Q2 W1b′ context contrast not below Q1 | 0.7404 [−0.1004, 1.7058], 13 groups | PASS by the registered point-contrast rule; CI includes zero |
| Q2−Q1 VUS-PR ≥ −0.01 | 0.0032 [−0.0031, 0.0096], 381 groups | PASS; threshold is met, but the CI does not establish improvement |

**Overall: 3/6 guards pass; `all_guards_pass=false`.** The analysis does not
support a claim of primary-halo suppression: neither halo interval is wholly
below zero. The long-event and VUS-PR checks meet their non-inferiority-style
thresholds, but their intervals span zero. The W1b′ result is only the trained
normal-sample compatibility ranking described by W2-I; it does not establish
natural useful context.

### W1 probe summaries

Probe entries below are three-seed ensemble paired estimates (95% group-
bootstrap CIs). W1a AP values are synthetic probe metrics, not natural
weak-event AP.

| W1a contrast | Normal ΔQ (raw) | Normal ΔQ (z) | Weak-A AP | Weak-C AP | Weak ΔQ (z) |
|---|---|---|---|---|---|
| Q1−Q0 | −0.0076 [−0.0712, 0.0498] | −3.4405 [−11.3046, 1.2254] | 0.0103 [−0.0349, 0.0539] | 0.0044 [−0.0431, 0.0509] | −1.6716 [−8.2294, 2.1844] |
| Q2−Q1 | −0.2062 [−0.2762, −0.1405] | −3.5979 [−5.4873, −2.0195] | −0.0476 [−0.0916, −0.0078] | −0.0040 [−0.0578, 0.0489] | −12.2618 [−19.6652, −6.2733] |
| Q2−Q3 | −0.1750 [−0.2359, −0.1183] | −3.4613 [−5.5928, −1.6595] | −0.0570 [−0.1093, −0.0087] | 0.0120 [−0.0349, 0.0591] | −11.3323 [−18.5118, −5.3322] |

| W1b′ contrast | C_ctx | C_ctx − masked control |
|---|---|---|
| Q1−Q0 | 0.7107 [0.0281, 1.5598] | −0.1795 [−0.6891, 0.3648] |
| Q2−Q1 | 0.7404 [−0.1004, 1.7058] | 0.4458 [−0.1231, 1.0637] |
| Q2−Q3 | 1.5450 [0.0891, 3.1606] | 0.4090 [−0.3486, 1.2192] |

W1a entries use 40 groups; W1b′ entries use the frozen 13 primary groups.
All per-seed probe estimates and group-level values are retained in the full
analysis JSON.

### Seed and source-family review

The machine-readable result contains the descriptive metrics and all three
contrasts for each seed (`20261208`, `20261209`, `20261210`) and each frozen
`stratum` (MULTI, NONUCR, UCR) and `source_stem` (18 families). These are
descriptive strata, not additional gates or independent inferential tests.
For the stratum table, each cell is the descriptive point estimate in the
order VUS-PR / primary halo / event recall @ 1% / long-event coverage; halo
and coverage are available for fewer groups than VUS-PR. Values are not
additional group-bootstrap ensemble estimates.

| Seed | Stratum | Q1−Q0 (VUS / halo / recall / coverage) | Q2−Q1 (VUS / halo / recall / coverage) | Q2−Q3 (VUS / halo / recall / coverage) |
|---|---|---|---|---|
| 20261208 | MULTI | 0.003 / −0.629 / −0.009 / 0.009 | −0.003 / 3.092 / 0.007 / 0.011 | −0.006 / −1.000 / 0.003 / 0.014 |
| 20261208 | NONUCR | 0.065 / −0.533 / −0.012 / 0.000 | −0.056 / −2.595 / 0.000 / 0.091 | 0.005 / −0.992 / 0.037 / 0.091 |
| 20261208 | UCR | −0.052 / −1.136 / −0.074 / 0.000 | 0.021 / 0.611 / 0.032 / 0.000 | −0.013 / −3.353 / −0.089 / 0.000 |
| 20261209 | MULTI | 0.009 / 1.773 / 0.017 / 0.044 | −0.001 / −2.672 / −0.014 / 0.002 | −0.006 / 0.394 / −0.009 / −0.004 |
| 20261209 | NONUCR | 0.036 / −0.240 / 0.098 / 0.182 | −0.023 / 2.087 / −0.061 / 0.000 | 0.016 / 3.794 / −0.012 / 0.091 |
| 20261209 | UCR | −0.020 / 0.791 / 0.023 / 0.000 | 0.036 / 3.368 / 0.035 / 0.000 | 0.010 / 4.763 / 0.054 / 0.000 |
| 20261210 | MULTI | 0.002 / 1.025 / 0.003 / 0.007 | 0.008 / 0.881 / 0.005 / 0.005 | 0.003 / 2.114 / 0.005 / 0.022 |
| 20261210 | NONUCR | 0.054 / −1.544 / 0.098 / 0.000 | −0.005 / −0.575 / −0.012 / 0.091 | 0.020 / 0.261 / 0.061 / 0.000 |
| 20261210 | UCR | 0.034 / 6.209 / 0.009 / 0.000 | −0.008 / −1.726 / −0.059 / 0.000 | 0.027 / 1.420 / 0.024 / 0.000 |

The following source-stem summary counts positive / negative / zero family
point estimates per seed and contrast. There are 18 source-stem families for
VUS-PR, event recall, and point AP, and 15 with estimates for halo and
long-event coverage:

| Seed | Contrast | VUS-PR (+/−) | Halo (+/−) | Event recall (+/−/0) | Long-event coverage (+/−/0) | Point AP (+/−) |
|---|---|---:|---:|---:|---:|---:|
| 20261208 | Q1−Q0 | 11 / 7 | 4 / 11 | 8 / 5 / 5 | 6 / 2 / 7 | 10 / 8 |
| 20261208 | Q2−Q1 | 7 / 11 | 8 / 7 | 5 / 8 / 5 | 4 / 4 / 7 | 9 / 9 |
| 20261208 | Q2−Q3 | 8 / 10 | 5 / 10 | 5 / 8 / 5 | 3 / 5 / 7 | 8 / 10 |
| 20261209 | Q1−Q0 | 13 / 5 | 9 / 6 | 14 / 2 / 2 | 5 / 3 / 7 | 13 / 5 |
| 20261209 | Q2−Q1 | 7 / 11 | 9 / 6 | 3 / 11 / 4 | 4 / 5 / 6 | 10 / 8 |
| 20261209 | Q2−Q3 | 9 / 9 | 12 / 3 | 5 / 8 / 5 | 5 / 5 / 5 | 9 / 9 |
| 20261210 | Q1−Q0 | 9 / 9 | 9 / 6 | 10 / 6 / 2 | 6 / 2 / 7 | 11 / 7 |
| 20261210 | Q2−Q1 | 13 / 5 | 8 / 7 | 6 / 7 / 5 | 3 / 5 / 7 | 13 / 5 |
| 20261210 | Q2−Q3 | 11 / 7 | 7 / 8 | 8 / 6 / 4 | 8 / 2 / 5 | 12 / 6 |

Family estimates are mixed in direction across seeds and metrics, and
long-event coverage includes many exact zeros. This heterogeneity cautions
against treating positive ensemble point estimates as uniform effects; exact
per-family values for all three contrasts and each seed are in
`natural_oof.seed_source_stem_summaries` and
`natural_oof.seed_source_stratum_summaries` in the hashed result JSON.

### S6-A11 descriptive sensitivity

The registered exclusion removes `Ga0a2572901d0` from group-level estimates
only; fitted models and the shared training pool remain unchanged. The primary
analysis has 3/6 guards passing. After exclusion, the result remains 3/6 and
`primary_conclusion_changed=false`.

| Exclusion estimate | Estimate and 95% CI | Groups |
|---|---|---:|
| Q2−Q1 VUS-PR | 0.0032 [−0.0031, 0.0096] | 380 |
| Q2−Q1 W1b′ context | 0.7404 [−0.1004, 1.7058] | 13 |
| Q2−Q1 long-event coverage @ 1% | 0.0078 [−0.0262, 0.0413] | 173 |
| Q2−Q1 primary halo | −0.1854 [−1.7147, 1.3160] | 172 |
| Q2−Q1 W1a weak-C AP | −0.0048 [−0.0603, 0.0495] | 39 |
| Q2−Q3 primary halo | 0.8125 [−0.8808, 2.4616] | 172 |

This is descriptive sensitivity only, not a revised primary estimate; the
excluded group remains in the already-used common training pool.

### Scoring dependency and cross-host VUS-PR audit

The first analysis stopped because `run_w2q_analysis.py` reached its first
natural-score VUS call (`_natural_oof`, line 882), which called
`stage4/agents/S4_MAIN/lab.py::vus_pr`. That wrapper imports the vendored
`tsbad_basic_metrics_v1_5.py`; its module-level `from sklearn import metrics`
failed with `ModuleNotFoundError: No module named 'sklearn'`. As a result, the
initial run wrote no full-analysis JSON. The isolated overlay supplies
scikit-learn 1.7.2 and its runtime dependencies without modifying the base lab
environment, the vendored scorer, or the analysis code. Base lab NumPy is
1.26.4.

| Runtime | scikit-learn | NumPy | TSB-AD / VUS implementation |
|---|---|---|---|
| lab W2-Q analysis | 1.7.2 from `runtime_deps/sklearn_1_7_2/site-packages` overlay | 1.26.4 from `s6-e1` base environment | TSB-AD distribution is not installed. W2-Q calls frozen `lab.vus_pr(sw=100)`, which min-max normalizes scores and calls vendored TSB-AD v1.5 `basic_metricor.RangeAUC_volume_opt` (250 thresholds). Vendor SHA-256: `1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707`. |
| `kuo:~/vlm4ts_phase_r/venv` | 1.7.2 | 1.26.4 (resolved from the active Python user site) | Installed TSB-AD 1.5; comparison called official `TSB_AD.evaluation.metrics.get_metrics(..., slidingWindow=100)` (`version="opt"`, `thre=250`). Its `basic_metrics.py` SHA-256 is the same as the lab vendor file above. |

The sklearn and NumPy versions match. TSB-AD's installation form differs
(vendored on lab versus installed on kuo), so I also checked VUS parity on three
Q0-only, three-seed ensemble score sequences. Selection was deterministic:
the first eligible sequence from each of the first three distinct
`source_stem`s in frozen pool-manifest order, requiring nonempty/nonconstant
binary labels and complete Q0 OOF coverage. The lab value uses the actual
W2-Q wrapper; the kuo value uses official `get_metrics` with the same frozen
100-point window.

| Frozen series (`source_stem`) | Length / positive points | lab `lab.vus_pr` | kuo TSB-AD `get_metrics` VUS-PR | Absolute difference |
|---|---:|---:|---:|---:|
| `001_NAB_id_1_Facility_tr_1007_1st_2014` (NAB) | 4,031 / 343 | 0.7564830811955714 | 0.7564830811955714 | 0 |
| `030_WSD_id_2_WebService_tr_4499_1st_4599` (WSD) | 18,084 / 88 | 0.9758654006720401 | 0.9758654006720401 | 0 |
| `140_MSL_id_1_Sensor_tr_530_1st_630` (MSL) | 2,430 / 121 | 0.9788556388719545 | 0.9788556388719545 | 0 |

The vendored lab `basic_metrics` file and kuo's installed TSB-AD 1.5
`basic_metrics.py` are byte-identical, and these three comparisons are
numerically identical. This is a scorer-environment parity check only; it
uses no Q1/Q2/Q3 scores, adds no gate, and does not change the planned
between-arm estimands. Reproduction artifacts are
`W2Q_SCORING_DEPENDENCY_RECEIPT_RETRY7_RESUME3.json`,
`W2Q_VUS_CROSSHOST_INPUT_MANIFEST_RETRY7_RESUME3.json`,
`W2Q_VUS_CROSSHOST_Q0_INPUTS_RETRY7_RESUME3.npz`,
`W2Q_VUS_CROSSHOST_LAB_RETRY7_RESUME3.json`, and
`W2Q_VUS_CROSSHOST_KUO_RETRY7_RESUME3.json`.

### Completed training and inference receipts

| Artifact | Status / count | SHA-256 |
|---|---|---|
| `W2Q_TRAINING_GRID_RECEIPT_RETRY7_RESUME2.json` | `PASS_W2Q_TRAINING_GRID`, 60 tasks, 5 folds × 3 seeds × 4 arms, 10 epochs | `983547c0a43ea74649815ac40fb0c809c69ebe0a81193599376a09520ab320fd` |
| `W2Q_INFERENCE_RECEIPT_RETRY7_RESUME2.json` | `PASS_W2Q_OOF_AND_PROBE_SCORES`, 6,132 OOF, 480 probes, 156 W1b′ primary scores | `a8a84c7624749c33e2daa230a71e3131948ac9cbd96083451c7de9ebc18bd65a` |
| `S6_W2Q_TRAINING_DIAGNOSTICS_RETRY7_RESUME2.json` | `PASS_W2Q_FULL_TRAINING_DIAGNOSTICS`, 60 task receipts, all checkpoint/history hashes verified | `31db6f2ebd561eccdcfb484f68924e7999c047b66f3773b0e5c9fa7b3cf79a2a` |
| `W2Q_TRAINING_RSS_RETRY7_RESUME2.jsonl` | Complete RSS guard log; 11,000 MiB guard | `4c53730b81eefbe07373d00a71e4f77c1a34867ee6c23387830b096fd0d9466b` |

### Required implementation and resource disclosures

- **Parameter counts:** Q0 515,201; Q1 748,161; Q2 748,161; Q3 748,161.
- **Q1 teachers:** every Q2 and Q3 task references the frozen Q1 checkpoint
  with the same fold and seed. All 15 checkpoint and receipt identities were
  verified. Paths are
  `training/full/fold{1..5}/seed{20261208,20261209,20261210}/Q1.pt`.
  Full per-task checkpoint SHA-256 and Q1 receipt SHA-256 values are in
  `S6_W2Q_TRAINING_DIAGNOSTICS_RETRY7_RESUME2.json`; checkpoint SHA-256 values
  are also tabulated below.
- **Context support and draws:** each Q2/Q3 optimizer step drew 64 context
  pairs with replacement. Per-task totals are 64 × optimizer steps × 10
  epochs; the last column sums Q2 and Q3 over all three seeds.

| Fold | Held-out W1b′ groups | Eligible training context groups | Context draws per Q2/Q3 task | Q2+Q3 draws, 3 seeds |
|---:|---:|---:|---:|---:|
| 1 | 2 | 11 | 199,680 | 1,198,080 |
| 2 | 4 | 9 | 193,280 | 1,159,680 |
| 3 | 2 | 11 | 193,280 | 1,159,680 |
| 4 | 1 | 12 | 197,120 | 1,182,720 |
| 5 | 4 | 9 | 192,000 | 1,152,000 |

- **Losses and gradients:** arithmetic means over the step histories of all
  three seeds for each fold/arm; gradient column is pre-clipping global norm
  mean / p95. Component losses and total loss are shown. Full per-task and
  per-step values remain in the diagnostics JSON and hashed history files.

| Fold/arm | L_AD | L_nuisance | L_context | L_preserve | Total | Gradient norm mean / p95 |
|---|---:|---:|---:|---:|---:|---:|
| 1/Q0 | 0.579547 | 0 | 0 | 0 | 0.579547 | 1.898830 / 4.414305 |
| 1/Q1 | 0.613742 | 0 | 0 | 0 | 0.613742 | 1.559834 / 3.581592 |
| 1/Q2 | 0.596191 | 0.004055 | 0.009439 | 0.064164 | 0.673850 | 2.460000 / 5.538940 |
| 1/Q3 | 0.587988 | 0.006462 | 0.001531 | 0.061533 | 0.657514 | 2.292690 / 5.015580 |
| 2/Q0 | 0.577056 | 0 | 0 | 0 | 0.577056 | 1.863763 / 4.458813 |
| 2/Q1 | 0.610366 | 0 | 0 | 0 | 0.610366 | 1.537855 / 3.570760 |
| 2/Q2 | 0.599693 | 0.003480 | 0.010348 | 0.059753 | 0.673273 | 2.367801 / 5.435968 |
| 2/Q3 | 0.587407 | 0.007427 | 0.001260 | 0.053852 | 0.649946 | 2.256647 / 4.963377 |
| 3/Q0 | 0.636979 | 0 | 0 | 0 | 0.636979 | 1.905719 / 4.334692 |
| 3/Q1 | 0.666524 | 0 | 0 | 0 | 0.666524 | 1.689246 / 3.859837 |
| 3/Q2 | 0.635750 | 0.003369 | 0.008436 | 0.059219 | 0.706773 | 2.474075 / 5.521649 |
| 3/Q3 | 0.623280 | 0.006074 | 0.001644 | 0.054053 | 0.685051 | 2.352452 / 5.160030 |
| 4/Q0 | 0.601204 | 0 | 0 | 0 | 0.601204 | 1.874590 / 4.255317 |
| 4/Q1 | 0.638861 | 0 | 0 | 0 | 0.638861 | 1.583321 / 3.531929 |
| 4/Q2 | 0.627750 | 0.004133 | 0.009168 | 0.073952 | 0.715004 | 2.511458 / 5.450173 |
| 4/Q3 | 0.615656 | 0.007428 | 0.001600 | 0.067379 | 0.692063 | 2.351387 / 4.986330 |
| 5/Q0 | 0.586147 | 0 | 0 | 0 | 0.586147 | 1.820444 / 4.167604 |
| 5/Q1 | 0.631893 | 0 | 0 | 0 | 0.631893 | 1.546948 / 3.477082 |
| 5/Q2 | 0.611825 | 0.003832 | 0.008237 | 0.054252 | 0.678146 | 2.317298 / 5.232667 |
| 5/Q3 | 0.607837 | 0.008674 | 0.001706 | 0.050505 | 0.668722 | 2.174998 / 4.780192 |

- **Effective masks:** receipt audit passed all 40 W1a groups and 13 W1b′
  primary groups. For nuisance loss, local point 60 is the single injected
  +6σ positive label and is the single excluded mask location; the other 239
  locations remain valid. Benign masks are fully valid, and all 4 × 240
  W1b′ labels are normal and valid.
- **Resources:** training RSS peak 2,696.1 MiB (2.63 GiB) against the 11,000
  MiB guard. Across all tasks, maximum CUDA allocated / reserved memory was
  682.9 / 732.0 MiB, below the 30 GB GPU ceiling.

#### Frozen Q1 teacher checkpoints by fold and seed

| Fold | Seed | Q1 checkpoint SHA-256 |
|---:|---:|---|
| 1 | 20261208 | `0a3590f1718de5a910ada01103d59242b993778c2524360a9f35fd9c03ac03fd` |
| 1 | 20261209 | `38f324c9fafa5f3b35c65bf902d21050bda77bac0384d1ce84c5dbc820fd56e5` |
| 1 | 20261210 | `8de5eff3f0464c2ee61c14d13e3e5997a1ec788f4e7d8575eb80165d7f674e95` |
| 2 | 20261208 | `145ec8684b92b05d582b6098bdc7b99ad12788e8d9bcb009d178e9a547e27e19` |
| 2 | 20261209 | `6d060ae960fd4dc1a34e9c345241c727fcbdd18723ba0213131f7b99b8a75758` |
| 2 | 20261210 | `28a04e6cfcbfb9a89b23f48c49ca83df0808fe762a2e662a123c408dd820a952` |
| 3 | 20261208 | `650979c14414f244fff26230bba6189f574dd7c0c0bbee608ea096e6c815dfbb` |
| 3 | 20261209 | `ec581bb4c147dc36e9bed8ccf9cb39f0244ff822e8894665e70c3cc7a0eb60b9` |
| 3 | 20261210 | `1d89c39cbed635039b5cd5d53f95f11d6107e44163733cea90dfb3e6b0296dda` |
| 4 | 20261208 | `27512946d9b544dd3eff278e69f0f0dd2ee15bd32a7309169bbedb3f240f9840` |
| 4 | 20261209 | `04d6730e305d279b626be691012dd3cd09d509515cd1d93f214ca5dfec001c9a` |
| 4 | 20261210 | `9d654035e19bb4673ef125e7707720b4b1b2c815f6bff38610afc4a5bd49d3b9` |
| 5 | 20261208 | `35c1a26dd9cd4f984c8eee5ca14e76d438addb6fdb579d265bb43af0af000761` |
| 5 | 20261209 | `3d035fd7b3398561fbc744ae4635df6cdd662b982fcd416090431e34dd476e4e` |
| 5 | 20261210 | `fa2bded8f9fc1ca253ef8289a79eaba56d53a2cebfa3960b3895a72fe17a0816` |

### R11 interpretation limits and S6-A11 disposition

- The full three-contrast analysis and all six gates are now evaluated. The
  two primary-halo intervals include zero, so the preregistered evidence does
  not establish halo suppression; the long-event and VUS-PR guards pass their
  registered thresholds, and the W1a weak-C probe guard fails.
- The frozen natural labels are binary and do not encode a weak-event subtype.
  The W1a weak-event AP is reported only as a synthetic probe; natural
  weak-event AP is not identifiable from the frozen labels.
- W2-I's context interpretation remains binding: the positive W1b′ point
  contrast describes only the trained normal-sample compatibility ranking,
  not natural useful context; its 95% CI includes zero.
- The S6-A11 exclusion of `Ga0a2572901d0` was computed as descriptive
  sensitivity only. It leaves the six-check conclusion unchanged (3/6 pass);
  it does not replace the primary full-group result or alter training.

## Retry6 `(group, series)` audit and training-pool impact

**(a) Retry4 intervention-source identity: PASS.** I read all 40 asset records
from `logs/intervention_assets_receipt_retry4.json` and compared each receipt
`series` to the exact frozen S6_W0 W1 manifest `series_id`, the runtime frozen
P5 pool row, and the retry4 asset record. For every group, the full-series
Data/Label SHA-256 and clean-segment/segment-label SHA-256 in the receipt equal
the frozen W1 manifest and independently recomputed hashes from the lab source
CSV; each asset NPZ file SHA-256 also equals its receipt value. Thus all 40 W1a
clean, +6σ, and benign point views came from the intended W1 series.

The frozen S6_E1 pre-count identifies 13 primary W1b′ groups and is bound to
the same W1 manifest SHA-256. For all 13, the retry4 NPZ contains the four
baseline, Q2-cell, Q3 benign-cell, and masked-cell token views with the
expected shapes; the Q3 benign cells therefore use that same verified W1
series. All group folds agree between the receipt, the frozen P5 pool, and the
manifest. The exact per-group series IDs and SHA-256 prefixes are listed below;
the adjacent machine-readable audit JSON contains every complete digest and
the per-item PASS checks:
`S6_W2Q_SERIES_HASH_AUDIT_RETRY7.json`
(SHA-256 `303062a9b90a5196b7b25beac43061aee1beb7b994024eb834d2036866a4e2c2`).

| Group | Frozen W1 series ID | Data SHA-256 | Label SHA-256 | Clean segment SHA-256 | Retry4 NPZ SHA-256 | Views |
|---|---|---|---|---|---|---|
| `G013b81115915` | `310_UCR_id_8_HumanActivity_tr_2631_1st_8285` | `4dc8e92d6517` | `a7bef12166e0` | `04bd64731a18` | `3d1bb910e55b` | W1a |
| `G091f20f74874` | `335_UCR_id_33_Medical_tr_1875_1st_4526` | `daeaf8f4c711` | `7507c02e8ccd` | `184086760f52` | `2eaea631b1e4` | W1a, W1b′, Q3 |
| `G0ad8208ef686` | `097_WSD_id_69_WebService_tr_4520_1st_6465` | `0ecfe8d104d8` | `0bab7444d44d` | `498d73ce6d3a` | `9da264d1b52b` | W1a |
| `G0e8a5d4c11aa` | `003_NAB_id_3_WebService_tr_1362_1st_1462` | `cac2959a4435` | `276c2b6f7c91` | `fb6448caf36e` | `89e0cb6e822c` | W1a |
| `G0ea9f9ad0898` | `370_UCR_id_68_Medical_tr_9625_1st_12240` | `34a779cf7e03` | `40cd94b99050` | `d5d41f94a1e7` | `5be80b69e52b` | W1a |
| `G1f17f34b7156` | `324_UCR_id_22_Medical_tr_1875_1st_5865` | `836e6d47330a` | `c10a22965521` | `993e311f6535` | `b5e1e678ba3e` | W1a, W1b′, Q3 |
| `G20120ef01bc9` | `127_WSD_id_99_WebService_tr_1164_1st_1264` | `9a7832c33c19` | `60eed43afb1c` | `6284d138246e` | `5c62595fe676` | W1a |
| `G2572f9eeae15` | `394_UCR_id_92_Medical_tr_9967_1st_28995` | `35c78272ee83` | `d1a39005503d` | `0ea68b2f2e9e` | `5093da14cfbc` | W1a |
| `G29edd7fde60d` | `092_WSD_id_64_WebService_tr_500_1st_118` | `025f68d0a256` | `a6d9746284f0` | `d6cb4b1d2d46` | `cb4137ab135e` | W1a |
| `G2afd34637bf1` | `248_SVDB_id_12_Medical_tr_18462_1st_18562` | `5471037f87a4` | `fc6c25557ea8` | `e737a445347d` | `04f06e336264` | W1a, W1b′, Q3 |
| `G2f419d8fc4e8` | `178_SMD_id_1_Facility_tr_6000_1st_10609` | `d173c49a33cb` | `730d9e6d0ef9` | `d11dfb12b793` | `fcf548afb234` | W1a |
| `G2f4a411fa095` | `035_WSD_id_7_WebService_tr_4555_1st_11911` | `1000b78b7858` | `7a1cac9197dd` | `c15839401263` | `2ba8bed7ad1a` | W1a |
| `G3053d608d51f` | `380_UCR_id_78_Medical_tr_1830_1st_4675` | `0527dea3db12` | `8b871c2a4c00` | `1424c62bb8f4` | `2a03b0d99e88` | W1a, W1b′, Q3 |
| `G31f44a97a641` | `106_WSD_id_78_WebService_tr_3363_1st_3463` | `4a86c74b5f79` | `7d08fbb9df73` | `93c50b1b4217` | `32132a735bf2` | W1a |
| `G33ae712d6d1c` | `102_WSD_id_74_WebService_tr_3306_1st_3639` | `04c61b7c8cbd` | `f61596635180` | `915767f32f14` | `117d25b02714` | W1a |
| `G3cc650798f69` | `090_WSD_id_62_WebService_tr_2281_1st_2381` | `8d1371663e83` | `bae393d8ec15` | `93f2487e036f` | `c2840734ea0e` | W1a |
| `G4c6947ef8dc1` | `123_WSD_id_95_WebService_tr_4559_1st_4901` | `c156ea4ad2e8` | `160cf22f962d` | `2a78cd3a4075` | `f0595c0ac507` | W1a |
| `G4d51767a5f65` | `240_SVDB_id_4_Medical_tr_18462_1st_18562` | `e0030fd0bafc` | `fc6c25557ea8` | `eb30d1a8a200` | `1f224779bc54` | W1a, W1b′, Q3 |
| `G4eb3d4f75aff` | `395_UCR_id_93_Medical_tr_7516_1st_17390` | `9a554b9489d8` | `30adc8094d0d` | `6f2d25933810` | `baf047762df7` | W1a, W1b′, Q3 |
| `G5edd64436a51` | `339_UCR_id_37_Sensor_tr_2750_1st_5400` | `faa70029ee0c` | `f5898263d073` | `996c64873ffb` | `4e3481890e6c` | W1a, W1b′, Q3 |
| `G65821ebb9503` | `267_IOPS_id_8_WebService_tr_1534_1st_1882` | `5faf9b9bc725` | `494e2fff2700` | `5b6b8057be74` | `61891a8e26ef` | W1a |
| `G82ab7c7d3f24` | `241_SVDB_id_5_Medical_tr_11587_1st_11687` | `0fc02e0c7813` | `d875228a5ed9` | `855e1ececf2b` | `83f31a23a0ba` | W1a, W1b′, Q3 |
| `G86998fab5073` | `105_WSD_id_77_WebService_tr_2348_1st_2448` | `ab61b49325e6` | `004283c06c28` | `99791ded97f5` | `84c54e7f0072` | W1a |
| `G8ef2cd520484` | `201_SMD_id_24_Facility_tr_7174_1st_21230` | `ae8ad5ac275b` | `fe8627c24d0e` | `f207e3e078cf` | `21a3ded77cb0` | W1a |
| `Ga0a2572901d0` | `319_UCR_id_17_Environment_tr_6166_1st_19280` | `595bc2b4a570` | `29cfb6a0e93a` | `ce22ecfd35c7` | `bead42163e83` | W1a |
| `Ga813784cb13e` | `328_UCR_id_26_Medical_tr_1913_1st_3474` | `9e3d8c79462d` | `a36e040540cd` | `da5726f201a3` | `e4e88d00136c` | W1a, W1b′, Q3 |
| `Ga8d3d54560c1` | `096_WSD_id_68_WebService_tr_1341_1st_1441` | `889853e67033` | `7d9afc9700ed` | `fb657ef68acc` | `9bf851870f8d` | W1a |
| `Gb22da4236934` | `322_UCR_id_20_Facility_tr_7482_1st_24005` | `b2b92f143278` | `e18aad7f5024` | `f27e4755d6af` | `f840001ce709` | W1a, W1b′, Q3 |
| `Gb4314a1e6ff0` | `204_SMD_id_27_Facility_tr_5000_1st_15144` | `e51bc171be5a` | `06b2a7ecd523` | `120fd94e7c34` | `a18b1b5d84b0` | W1a |
| `Gb886e998c810` | `134_WSD_id_106_WebService_tr_4559_1st_7990` | `4a8a6125fef2` | `d3e93b3dc2da` | `34743b32b506` | `38f7b6eff016` | W1a |
| `Gd9d259444c60` | `176_MITDB_id_7_Medical_tr_6232_1st_6332` | `7def4b6a25ec` | `cca5b9782a4d` | `8e08a9dca9ba` | `17b7d627a6a3` | W1a, W1b′, Q3 |
| `Gdc93562901b5` | `306_UCR_id_4_Medical_tr_2507_1st_8500` | `bfe25911aef9` | `73e605623f0f` | `531df2ec80da` | `382595801f17` | W1a |
| `Gdfbacc53f195` | `513_UCR_id_211_Medical_tr_9967_1st_26929` | `30d4f9fd7f6d` | `faaa48f35d3f` | `012d341a4f10` | `3a3ae03cd4d5` | W1a, W1b′, Q3 |
| `Ge1a65c1485be` | `061_WSD_id_33_WebService_tr_4559_1st_9722` | `23d97b38dce3` | `4a62baed98bd` | `439a032cabb3` | `ce10cc36ffe4` | W1a |
| `Ge495e6bbd877` | `040_WSD_id_12_WebService_tr_4559_1st_9714` | `6161594c64a6` | `578805eb66db` | `ba2a5814708a` | `3415cd7dd7cc` | W1a |
| `Gec27595de794` | `378_UCR_id_76_Medical_tr_9594_1st_11111` | `f49b5c8c99f8` | `1f9b1c4b0196` | `528921a1f11f` | `02f8dc380393` | W1a |
| `Gf205d6c3831f` | `466_UCR_id_164_Medical_tr_1900_1st_5684` | `f93bcc3aa435` | `68a423e8f3f3` | `60f556f49c66` | `c5cb60ceac35` | W1a, W1b′, Q3 |
| `Gf21c1d0b14c7` | `130_WSD_id_102_WebService_tr_2362_1st_2462` | `2d6456ca1303` | `68dc460f9f88` | `431e72a2dcaa` | `05842519adc1` | W1a |
| `Gf7752f880542` | `367_UCR_id_65_Medical_tr_9567_1st_16000` | `6d030704cab8` | `ed82320220e9` | `764fbb40cb89` | `9b4decf3d409` | W1a |
| `Gf8ca34eefe7f` | `074_WSD_id_46_WebService_tr_990_1st_1090` | `ff3c665da91c` | `d7a715c79b71` | `e94ffc108dd9` | `2013dd0b5e2c` | W1a |

**(b) Scope of the retry6 bug: inference lookup only.** The failing
`pool.loc[group == ...]` uniqueness assertion was in `run_w2q_inference.py`;
it ran after training receipts/checkpoints were loaded and affected only mapping
the W1 probe record to its P5 metadata row. Asset construction resolves source
CSV and P5 metadata by the frozen series ID and verifies the manifest hashes.
The corrected inference lookup now requires exactly one `(group, series)` row.

**(c) S6-A10 AD sampling-pool impact: none from this lookup bug.** Training does
not use that inference lookup. `_load_verified_assets` validates and indexes
intervention arrays by source group; `_supervised_intervention_views` appends
the W1a clean/+6σ/benign views and W1b′ baseline/Q2/Q3 views to that same
group's augmentation list. `train_one_model` adds those entries to the AD
references for the same group before `sample_group_epoch`; natural windows for
that group come from its frozen P5 rows. The audit also confirmed every P5
group's series share one frozen fold. This is the group-level association
specified by S6-A10, and the retry6 inference assertion does not change it.

**Disposition:** checks (a) and (c) both pass, so the data-selection stop
condition was not triggered. The independent smoke-analysis `T`-column access
was fixed and passed smoke validation; after the separate `EMFILE` startup
failure, retry7 resume2 raised the child soft descriptor limit and completed
the full grid and inference. The first full analysis attempt stopped at the
documented missing-`sklearn` error; that environment issue was resolved through
the isolated overlay, and retry7-resume7 completed the full analysis. Final
metrics and guard decisions are reported above.

## Adopted S6-A11 operational handling

The frozen 40-group W1 set contains one naturally occurring query edge for
which no same-sequence one-point donor can satisfy the implementation's strict
seam threshold `2 × q95(|diff(clean)|)`. For group `Ga0a2572901d0`
(`319_UCR_id_17_Environment_tr_6166_1st_19280`), the threshold is about `0.4107`;
the minimum achievable maximum seam is about `0.4660`. The source segment is
label-clean, and the input query's corresponding local edge is larger still.

To preserve the frozen 40-group sample without changing labels, query location,
or threshold, the builder now uses the deterministic same-sequence donor with
the smallest maximum adjacent jump only when no donor passes the strict
threshold. It records the donor, measured seam, threshold, and failed quality
flag in the asset receipt. This fallback is expected only for the group above;
it does not silently count as a seam-QC pass. W1b' donor quality checks remain
strict and unchanged.

This implementation follows adopted S6-A11; no plan-file edit was made in this
worktree.

## S6-A11 descriptive sensitivity

The registered exclusion of `Ga0a2572901d0` was computed after the full
primary analysis and is summarized above. It removes the group from applicable
group-level estimates only; it does not retrain models or remove the already-
used pair from the common training pool. The descriptive sensitivity preserves
the primary conclusion (3/6 guards pass) and does not substitute for the
primary estimates.
