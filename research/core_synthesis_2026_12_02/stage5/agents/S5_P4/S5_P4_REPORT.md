# S5-P4 A1 Completion Report

## Decision and scope

- Existing development decision: **PASS_DEV_SCREEN**; its gate was not changed.
- A1 descriptive DEV status: **PASS_A1_1_DESCRIPTIVE_DEV**; all 523 registered DEV A+B series.
- Nested cross-fit, transform ablation, seed reruns, and FUSE are descriptive only; they do not reselect the method or alter the original go decision.
- External scope: 75 INCART records and 55 prepared MCM series; methods are R4, EGR-v2, PCW_x30, PCW_k3, RAW_k3, RAW_x30, FIXED, and FUSE.

## Label-free development analyses

- Nested OOF post-processing recovered from the completed 5×4 saved fits after a metric-column naming mismatch; no nested model was retrained. Pre-repair CSV SHA-256: `e1cd971e9f1e171cf62076c31a936b55640d3a8e9b06ab56c57e8542d1122f0d`; audit: `A1/results/nested/nested_summary_recovery_audit.json`.

### Nested group cross-fit: R4 − PCW_x30 (descriptive)

| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| ALL | R4_VUS_PR − PCW_x30_VUS_PR | 0.0484 | [0.0319, 0.0644] | 391 |
| MULTI | R4_VUS_PR − PCW_x30_VUS_PR | 0.0515 | [0.0331, 0.0696] | 321 |
| NONUCR | R4_VUS_PR − PCW_x30_VUS_PR | 0.0014 | [-0.0478, 0.0504] | 41 |
| UCR | R4_VUS_PR − PCW_x30_VUS_PR | 0.0734 | [0.0397, 0.1110] | 31 |

### Nested minus original-screen difference (descriptive bias estimate)

| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| ALL | nested − original | 0.0008 | [-0.0072, 0.0084] | 391 |
| MULTI | nested − original | -0.0016 | [-0.0104, 0.0070] | 321 |
| NONUCR | nested − original | 0.0046 | [-0.0042, 0.0145] | 41 |
| UCR | nested − original | 0.0205 | [-0.0013, 0.0556] | 31 |

### Old-transform ablation

| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| ALL | R4_VUS_PR − PCW_x30_VUS_PR | 0.0743 | [0.0555, 0.0929] | 391 |
| ALL | EGRv2 − PCW_x30_VUS_PR | 0.0838 | [0.0639, 0.1036] | 391 |
| ALL | EGRv2_VUS_PR − faithful_EGRv2_VUS_PR | 0.0307 | [0.0166, 0.0451] | 391 |
| ALL | R4_VUS_PR − faithful_R4_VUS_PR | 0.0267 | [0.0119, 0.0414] | 391 |

### Seed 20261209

| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| ALL | R4_VUS_PR − PCW_x30_VUS_PR | 0.0581 | [0.0403, 0.0758] | 391 |
| ALL | R4 − EGRv2 | -0.0190 | [-0.0354, -0.0033] | 391 |

### Seed 20261210

| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| ALL | R4_VUS_PR − PCW_x30_VUS_PR | 0.0580 | [0.0417, 0.0742] | 391 |
| ALL | R4 − EGRv2 | -0.0046 | [-0.0181, 0.0088] | 391 |

### Fixed FUSE contrasts (descriptive)

| Stratum | Contrast | Difference | 95% group-bootstrap CI | Groups |
|---|---|---:|---:|---:|
| ALL | R4_VUS_PR − FUSE_VUS_PR | 0.0349 | [0.0208, 0.0495] | 391 |
| ALL | EGRv2_VUS_PR − FUSE_VUS_PR | 0.0405 | [0.0261, 0.0546] | 391 |
| ALL | FUSE_VUS_PR − PCW_x30_VUS_PR | 0.0126 | [-0.0009, 0.0260] | 391 |

## Final training and external score freeze

- Final EGR-v2 fit: **PASS_FINAL_EGRV2_FIT**, seed 20261208, checkpoint SHA-256 `87f5324a96c226306f84886c8fb178cce89515166d3b70137a86d29177776364`.
- Final R4 router: **PASS_FINAL_R4_FIT**, fitted on the frozen 523-series merged-OOF feature table.
- Stage-4 FIXED: **PASS_LABEL_FREE_FIXED**, 75 INCART + 55 MCM; manifest SHA-256 `e980e0e38d021b6391722cc010dd834c6d6ecbb710ebf1d3732c485f6d4c8350`. The first I01 attempt's manifest-derived estimate of 664 encoder forwards was corrected to 663 using the successful retry's matching numeric input and Stage-4 ledger row; GPU seconds for the failed attempt were not measured.
- External label-free freeze: **PASS_LABEL_FREE_EXTERNAL_SCORE_FREEZE**, 1040 finite score files; manifest SHA-256 `09523cae56c7dd8490fa6f41ba82f5672ea6c5adb2378bac6de1727b8c6c2a0a`; zero new encoder forwards during cache-only final scoring.
- No external labels were read, no external metrics were computed, and the true-label evaluator was not run.

## Receipt and custodian validation

- Receipt: `/home/p76141495/core2612/S5_P4/A1/freeze_receipt.json`
- Receipt SHA-256: `787111a6757b121d515dba2a12bef8b4cdf8c07b963b8f3d18a08ce796885215`
- S5_DATA validation: **PASS_RECEIPT**, 1040 score rows / 75 INCART / 55 MCM / 8 methods per record.
- Registered roster SHA-256: `393744bb11cecf786f18210ac3c79f20ab41feda30fafae2077648a03132223d`.
- Receipt has not been committed or pushed. No unseal was invoked; wait for the main-model confirmation and explicit next-step authorization.

## Provenance

- Receipt validation record: `A1/results/receipt_validation.json` (SHA-256 `8aabc37e9ba0ecf3b61711db6247337fd7b4e7e887906386b8d694a0339344f5`).
- A1 pipeline completion record: `A1/results/a1_pipeline_complete.json` (SHA-256 `6e6c6b51cd530f81f653fcb505cb9ff8f7f33b08c2f66da904e8c95f59fc1e56`).
- No commit or push was performed for this work.
