# G1′ execution report — attempt 2

**Execution:** `COMPLETED`; **analysis:** `STOP_CURRENT_CONFIGURATION`.

## Attempt 1: technical abort and correction

The first attempt reached local TLS health and passed its post-load resource guard, then the Kuo supervisor failed with `NameError: docker_memory` in its live-monitor loop. Lab2 stopped before network preflight. Attempt 1 sent **0 synthetic inference requests and 0 G1′ calls**; its receipt remains embedded in `G1P_REPORT.json`.

The stale variable was replaced by the memory value returned from `container_stats` in a single monitor-sample helper. A regression test covers that exact monitor path; pyflakes, py_compile, unit tests, and a zero-request workflow dry-run ran before launch.

## Attempt 2

- Fresh API key and self-signed TLS material were generated for `g1prime_a4_20261212_r2`; API key and private key were mode 0600 and removed from both hosts after shutdown.
- Frozen manifest: `1dcb6650344f2a027629f75638899b4e2e54373620c10e8c3b8e5b070aebad94`. Request plan: `9c0849aedb4ac212377e392e3090459032e6a2400eae23ea99947bf02ef6bf0a`; 64 global and 832 local image hashes checked.
- Model requests completed: 216/216; retries: 0.
- Synthetic preflight: `PASSED`; service shutdown state: `SERVICE_STOPPED`.
- Service bound only to `192.168.65.11:8000`; no host firewall was configured, as disclosed by S8-A4.
- ALIGN-visible state file: `~/vlm4ts_stage8/g1prime_a4_20261212_r2/g1prime_waiter_status.json`.

## Statistical result

# G1′ statistical analysis

**Status:** `STOP_CURRENT_CONFIGURATION`

This is a feasibility analysis under S8-A4, not a deployment-safety claim.

- D support: 48 packets / 36 groups.
- C support: 16 packets / 12 groups.
- Bootstrap: 10,000 group-cluster replicates, seed 20261213.
- D fallback/invalid responses: 0/48 packets (0.000%); 0/144 calls.

| D contrast | Group-equal recall difference | 95% group-bootstrap CI |
|---|---:|---:|
| V1 - B0 | -0.0137 | [-0.0876, 0.0475] |
| V1 - B1_prime | 0.0343 | [-0.0105, 0.0882] |
| V1 - B2 | 0.0450 | [0.0036, 0.0972] |
| V0 - B0 | -0.0370 | [-0.1019, 0.0000] |
| V1 - V0 | 0.0233 | [-0.0648, 0.1122] |
| B2 - B0 | -0.0587 | [-0.1415, 0.0124] |

- `R_del′` group-equal: 0.13380952380952382; raw 50/196 B0-hit true events; 8 affected groups; status `ESTIMABLE`.
- `R_del′` 95% group-bootstrap CI: [0.0471, 0.2400].
- Criteria: `v1_minus_b0_gain_at_least_0_03`=False, `v1_minus_b0_ci_lower_above_zero`=False, `v1_beats_b1_prime_ci_lower_above_zero`=False, `v1_beats_b2_ci_lower_above_zero`=True, `r_del_prime_point_at_most_0_05`=False, `r_del_prime_ci_upper_below_0_05`=False, `fallback_rate_at_most_0_10`=True, `no_group_lost_all_baseline_hits`=False


## S8-A5 描述性結果：相對 B0

組等權命中數是組內每包平均後對組等權平均；召回差以所有真事件為分母，先算每包比率再對組等權平均。Pooled 為事件加總。C 為描述性結果。

| Split | Stratum | Arm | 組等權新增／丟失（每包） | 組等權淨召回差 | Pooled 新增／丟失 | Pooled 淨召回差 | 丟失／B0 命中 | 受影響組數 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| D | ALL | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 196 | 0 |
| D | ALL | B1_prime | 1.704 / 1.806 | -0.0479 | 68 / 74 | -0.0028 | 74 / 196 | 15 |
| D | ALL | B2 | 1.667 / 1.750 | -0.0587 | 64 / 68 | -0.0019 | 68 / 196 | 14 |
| D | ALL | V0 | 0.000 / 0.111 | -0.0370 | 0 / 4 | -0.0019 | 4 / 196 | 2 |
| D | ALL | V1 | 1.448 / 1.389 | -0.0137 | 53 / 50 | +0.0014 | 50 / 196 | 8 |
| D | UCR | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 10 | 0 |
| D | UCR | B1_prime | 0.000 / 0.167 | -0.1667 | 0 / 1 | -0.0833 | 1 / 10 | 1 |
| D | UCR | B2 | 0.000 / 0.167 | -0.1667 | 0 / 1 | -0.0833 | 1 / 10 | 1 |
| D | UCR | V0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 10 | 0 |
| D | UCR | V1 | 0.056 / 0.000 | +0.0278 | 1 / 0 | +0.0833 | 0 / 10 | 0 |
| D | MULTI | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 182 | 0 |
| D | MULTI | B1_prime | 2.011 / 2.117 | -0.0242 | 67 / 72 | -0.0024 | 72 / 182 | 13 |
| D | MULTI | B2 | 1.967 / 2.050 | -0.0371 | 63 / 66 | -0.0014 | 66 / 182 | 12 |
| D | MULTI | V0 | 0.000 / 0.133 | -0.0444 | 0 / 4 | -0.0019 | 4 / 182 | 2 |
| D | MULTI | V1 | 1.700 / 1.633 | -0.0021 | 51 / 49 | +0.0009 | 49 / 182 | 7 |
| D | NONUCR | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| D | NONUCR | B1_prime | 0.250 / 0.250 | -0.1250 | 1 / 1 | +0.0000 | 1 / 4 | 1 |
| D | NONUCR | B2 | 0.250 / 0.250 | -0.1250 | 1 / 1 | +0.0000 | 1 / 4 | 1 |
| D | NONUCR | V0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| D | NONUCR | V1 | 0.250 / 0.250 | -0.1250 | 1 / 1 | +0.0000 | 1 / 4 | 1 |
| C | ALL | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 164 | 0 |
| C | ALL | B1_prime | 6.500 / 7.417 | +0.0210 | 78 / 89 | -0.0034 | 89 / 164 | 4 |
| C | ALL | B2 | 3.167 / 2.667 | +0.0216 | 38 / 32 | +0.0018 | 32 / 164 | 3 |
| C | ALL | V0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 164 | 0 |
| C | ALL | V1 | 3.167 / 2.667 | +0.0216 | 38 / 32 | +0.0018 | 32 / 164 | 3 |
| C | UCR | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| C | UCR | B1_prime | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| C | UCR | B2 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| C | UCR | V0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| C | UCR | V1 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 4 | 0 |
| C | MULTI | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 158 | 0 |
| C | MULTI | B1_prime | 11.000 / 12.714 | -0.0354 | 77 / 89 | -0.0037 | 89 / 158 | 4 |
| C | MULTI | B2 | 5.286 / 4.571 | -0.0344 | 37 / 32 | +0.0015 | 32 / 158 | 3 |
| C | MULTI | V0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 158 | 0 |
| C | MULTI | V1 | 5.286 / 4.571 | -0.0344 | 37 / 32 | +0.0015 | 32 / 158 | 3 |
| C | NONUCR | B0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 2 | 0 |
| C | NONUCR | B1_prime | 0.500 / 0.000 | +0.2500 | 1 / 0 | +0.3333 | 0 / 2 | 0 |
| C | NONUCR | B2 | 0.500 / 0.000 | +0.2500 | 1 / 0 | +0.3333 | 0 / 2 | 0 |
| C | NONUCR | V0 | 0.000 / 0.000 | +0.0000 | 0 / 0 | +0.0000 | 0 / 2 | 0 |
| C | NONUCR | V1 | 0.500 / 0.000 | +0.2500 | 1 / 0 | +0.3333 | 0 / 2 | 0 |

- V1 − B2 是「加入圖像證據的整套效果」，不是等資訊條件下的純視覺優勢。
- V1 − V0 同時增加了局部圖與數值證據。
- 通過只代表探索性的可行性，不代表方法優勢或論文新意。
- G0′ oracle 增量：組等權 +0.0874；pooled +0.0238。固定候選聯集、固定 k、唯一事件召回下標籤知情的最佳化，不是普遍的上限。

Machine-readable details: `G1P_ANALYSIS.json`.

No preregistration edits, commit, or push were performed.
