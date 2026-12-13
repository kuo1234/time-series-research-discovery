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
- External scores were frozen label-free before the authorized custodian unseal; the one-time true-label evaluation results are reported below.

## Receipt and custodian validation

- Receipt: `/home/p76141495/core2612/S5_P4/A1/freeze_receipt.json`
- Receipt SHA-256: `787111a6757b121d515dba2a12bef8b4cdf8c07b963b8f3d18a08ce796885215`
- S5_DATA validation: **PASS_RECEIPT**, 1040 score rows / 75 INCART / 55 MCM / 8 methods per record.
- Registered roster SHA-256: `393744bb11cecf786f18210ac3c79f20ab41feda30fafae2077648a03132223d`.
- The receipt was committed and pushed before the authorized unseal (GitHub commit `c378ec3`). The evaluator did not invoke unseal.

## Provenance

- Receipt validation record: `A1/results/receipt_validation.json` (SHA-256 `8aabc37e9ba0ecf3b61711db6247337fd7b4e7e887906386b8d694a0339344f5`).
- A1 pipeline completion record: `A1/results/a1_pipeline_complete.json` (SHA-256 `6e6c6b51cd530f81f653fcb505cb9ff8f7f33b08c2f66da904e8c95f59fc1e56`).
- No commit or push was performed for the external evaluation.

## Authorized one-time external evaluation

- The one-shot fail-closed evaluator passed its receipt/score checks and rehashed all 50 INCART-S/P labels against the custodian ledger before opening label arrays. Receipt SHA-256: `787111a6757b121d515dba2a12bef8b4cdf8c07b963b8f3d18a08ce796885215`; ledger SHA-256: `1ce734a978ce1311a45f4a174b708db91301351d978d003bb31b1c4f9c5b569f` (GitHub receipt commit `c378ec3`).
- Primary INCART-S R4 − PCW_x30: **HARMFUL**, estimate -0.1084, 95% patient-bootstrap CI [-0.2011, -0.0125], 15 patients / 34 defined records; seed 202712080402, 10,000 replicates.
- INCART-S leave-one-patient-out range: [-0.1370, -0.0882]. Each patient's difference is in `external/evaluation_once_2026-12-09/incart_s_per_patient.csv`.
- No INCART-S operating point or FAR was computed or reported.

| Dataset | Unit weighting | Defined records / units | No positive | No negative |
|---|---|---:|---:|---:|
| INCART-S | patient equal | 34 / 15 | 0 | 0 |
| INCART-P | patient equal | 16 / 9 | 0 | 0 |
| INCART-E | patient equal | 6 / 6 | 19 | 0 |
| MCM | domain equal | 49 / 8 | 6 | 0 |

MCM label-free preparation exclusions (outside the 55 scored records): ineligible_nonfinite=3, ineligible_short=1, no_valid_reference=1.

### Unit-equal method means

| Dataset | Method | VUS-PR | AP |
|---|---|---:|---:|
| INCART-S | R4 | 0.5200 | 0.4719 |
| INCART-S | EGR-v2 | 0.7044 | 0.6533 |
| INCART-S | PCW_x30 | 0.6284 | 0.5631 |
| INCART-S | PCW_k3 | 0.4122 | 0.3607 |
| INCART-S | RAW_k3 | 0.6119 | 0.5643 |
| INCART-S | RAW_x30 | 0.6850 | 0.6449 |
| INCART-S | FIXED | 0.4532 | 0.4393 |
| INCART-S | FUSE | 0.5587 | 0.4937 |
| INCART-P | R4 | 0.5010 | 0.4883 |
| INCART-P | EGR-v2 | 0.6169 | 0.6040 |
| INCART-P | PCW_x30 | 0.5065 | 0.4885 |
| INCART-P | PCW_k3 | 0.5172 | 0.5155 |
| INCART-P | RAW_k3 | 0.5025 | 0.5067 |
| INCART-P | RAW_x30 | 0.5085 | 0.4976 |
| INCART-P | FIXED | 0.3774 | 0.3848 |
| INCART-P | FUSE | 0.5547 | 0.5282 |
| INCART-E | R4 | 0.3173 | 0.3057 |
| INCART-E | EGR-v2 | 0.4909 | 0.4763 |
| INCART-E | PCW_x30 | 0.4247 | 0.4160 |
| INCART-E | PCW_k3 | 0.3173 | 0.3057 |
| INCART-E | RAW_k3 | 0.3406 | 0.3361 |
| INCART-E | RAW_x30 | 0.3748 | 0.3669 |
| INCART-E | FIXED | 0.0885 | 0.0825 |
| INCART-E | FUSE | 0.4093 | 0.3967 |
| MCM | R4 | 0.6690 | 0.4277 |
| MCM | EGR-v2 | 0.6717 | 0.4264 |
| MCM | PCW_x30 | 0.6169 | 0.3979 |
| MCM | PCW_k3 | 0.5860 | 0.3627 |
| MCM | RAW_k3 | 0.6719 | 0.4722 |
| MCM | RAW_x30 | 0.6985 | 0.4555 |
| MCM | FIXED | 0.6252 | 0.3712 |
| MCM | FUSE | 0.6521 | 0.4075 |

### Registered A1-3/A1-4 contrasts

| Dataset | Contrast | Difference in VUS-PR | Weighting |
|---|---|---:|---|
| INCART-S | R4_minus_EGR-v2 | -0.1844 | patient equal |
| INCART-S | R4_minus_PCW_k3 | 0.1078 | patient equal |
| INCART-S | EGR-v2_minus_PCW_x30 | 0.0760 | patient equal |
| INCART-S | R4_minus_RAW_k3 | -0.0919 | patient equal |
| INCART-S | R4_minus_FIXED | 0.0668 | patient equal |
| INCART-S | R4_minus_FUSE | -0.0386 | patient equal |
| MCM | R4_minus_EGR-v2 | -0.0027 | domain equal |
| MCM | R4_minus_PCW_k3 | 0.0830 | domain equal |
| MCM | EGR-v2_minus_PCW_x30 | 0.0548 | domain equal |
| MCM | R4_minus_RAW_k3 | -0.0029 | domain equal |
| MCM | R4_minus_FIXED | 0.0438 | domain equal |
| MCM | R4_minus_FUSE | 0.0169 | domain equal |
| INCART-S | R4_minus_PCW_x30 | -0.1084 (95% CI [-0.2011, -0.0125], HARMFUL) | patient equal |

Freeze-time R4 selection for every INCART-S record: `external/evaluation_once_2026-12-09/r4_choices.csv`.
Per-record VUS-PR/AP and definability status for all four cohorts: `external/evaluation_once_2026-12-09/per_record_metrics.csv`.
All method means and registered contrasts are also in `method_means.csv` and `contrasts.csv`; the complete result and pre-label provenance are in `decision.json`.

| Artifact | SHA-256 |
|---|---|
| `per_record_metrics.csv` | `7414452f36f1275f2233aa2ade474eb31cb79430d5b975e98fbdb49a1ef0bee0` |
| `method_means.csv` | `db211a801b16f5041a3181bd75ad989969910749a7bdeae452aec5e93a3a555e` |
| `contrasts.csv` | `00c718e9e6ea0cc5a6486a89afd0f2241ed0a38cab454976538b56f15b1dddfb` |
| `incart_s_per_patient.csv` | `a46bd7c0f675e8a7162833d2ab1e28e27aeb4b9d14b67e38f14ccada276be5f2` |
| `r4_choices.csv` | `41d09bd8851f39067eafd3c1c780e5192cdbe5059478137589c86f4db1854eb7` |
| `decision.json` | `5406d4bf7616e85bd456a204df3a22e7f076305e0915ea92b18d75a626ac220d` |
