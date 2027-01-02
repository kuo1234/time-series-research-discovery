# Review 5/6 online tables (rebuilt by tables.py)

**Completeness: COMPLETE** — every arm has exactly the 109 E1 ids; every scored row's event rows equal its event count and outcome totals.
K=1500 cross rows relabelled to not_run_by_design: 330.

## T0 Structural ceiling (grid only; perfect detector)

Reachable events: 71/109 (65.14%); group-equal 46.08%.
By group (reachable/events): G6d6389bc3b33 22/32, G7f61bb3c10e6 14/25, G79bab158ebeb 14/21, Gc69199e74fe7 11/15, G5fbce1e339da 7/7, G224b0aa2bc68 3/6, G01575ecc7273 0/1, G53177fc76136 0/1, G8453500139c8 0/1

## T1 Causal online outcomes, E1 (complete denominator; unscored = miss)

arm | scored/series | events | reachable | reachable∧calibratable | in-event feasible (scoreable) | in-event | late | miss (unscored) | in-event recall | group-equal in-event | legacy any-overlap | delay median/p90 | late after-end median | normal alerts/1000 normal windows | normal runs/series | multi-event alerts
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
F1_ALL | 106/109 | 109 | 71 | 71 | 71 | 40 | 30 | 39 (3) | 36.70% | 30.18% | 70 | 83.5/183.0 | 48.0 | 10.66 | 4.39 | 0
ppp_ALL | 106/109 | 109 | 71 | 71 | 71 | 47 | 24 | 38 (3) | 43.12% | 32.61% | 71 | 88.0/139.0 | 31.5 | 133.31 | 12.53 | 0
F1_Cself_Rself_K1500 | 106/109 | 109 | 71 | 71 | 71 | 40 | 30 | 39 (3) | 36.70% | 30.18% | 70 | 83.5/183.0 | 48.0 | 10.69 | 4.41 | 0
fff_OFFLINE | 109/109 | 109 | 71 | 71 | 71 | 53 | 25 | 31 (0) | 48.62% | 35.58% | 78 | 72.0/139.0 | 35.0 | 14.94 | 5.28 | 0
F1_Cself_Rself_K3 | 106/109 | 109 | 71 | 71 | 71 | 29 | 39 | 41 (3) | 26.61% | 24.63% | 68 | 84.0/263.0 | 67.0 | 21.21 | 12.79 | 0
F1_Cself_Rcross_K3 | 109/109 | 109 | 71 | 71 | 71 | 0 | 0 | 109 (0) | 0.00% | 0.00% | 0 | —/— | — | 6.65 | 4.45 | 0
F1_Ccross_Rself_K3 | 106/109 | 109 | 71 | 71 | 71 | 33 | 31 | 45 (3) | 30.28% | 26.10% | 64 | 79.0/215.0 | 88.0 | 19.39 | 11.47 | 0
F1_Ccross_Rcross_K3 | 109/109 | 109 | 71 | 71 | 71 | 12 | 27 | 70 (0) | 11.01% | 9.52% | 39 | 139.0/939.0 | 95.0 | 19.56 | 12.30 | 0
F1_Cself_Rself_K16 | 106/109 | 109 | 71 | 71 | 71 | 24 | 24 | 61 (3) | 22.02% | 20.46% | 48 | 139.0/349.0 | 60.0 | 3.47 | 1.76 | 0
F1_Cself_Rcross_K16 | 106/109 | 109 | 71 | 71 | 71 | 0 | 0 | 109 (3) | 0.00% | 0.00% | 0 | —/— | — | 9.74 | 6.68 | 0
F1_Ccross_Rself_K16 | 106/109 | 109 | 71 | 71 | 71 | 39 | 28 | 42 (3) | 35.78% | 28.72% | 67 | 84.0/199.0 | 91.5 | 13.10 | 6.91 | 0
F1_Ccross_Rcross_K16 | 109/109 | 109 | 71 | 71 | 71 | 6 | 27 | 76 (0) | 5.50% | 4.56% | 33 | 279.0/399.0 | 67.0 | 21.08 | 13.39 | 0
F1_Cself_Rself_K64 | 54/109 | 109 | 71 | 38 | 38 | 30 | 16 | 63 (55) | 27.52% | 23.68% | 46 | 99.0/201.0 | 38.0 | 11.15 | 9.52 | 0
F1_Cself_Rcross_K64 | 54/109 | 109 | 71 | 38 | 38 | 0 | 0 | 109 (55) | 0.00% | 0.00% | 0 | —/— | — | 13.59 | 16.89 | 0
F1_Ccross_Rself_K64 | 54/109 | 109 | 71 | 38 | 38 | 28 | 17 | 64 (55) | 25.69% | 22.99% | 45 | 109.0/351.0 | 48.0 | 15.37 | 13.20 | 0
F1_Ccross_Rcross_K64 | 109/109 | 109 | 71 | 71 | 71 | 9 | 22 | 78 (0) | 8.26% | 9.98% | 31 | 87.0/295.0 | 115.0 | 25.57 | 16.35 | 0
F1_Cself_Rself_K256 | 32/109 | 109 | 71 | 19 | 19 | 14 | 11 | 84 (77) | 12.84% | 16.55% | 25 | 139.0/363.0 | 48.0 | 7.44 | 9.94 | 0
F1_Cself_Rcross_K256 | 32/109 | 109 | 71 | 19 | 19 | 0 | 0 | 109 (77) | 0.00% | 0.00% | 0 | —/— | — | 15.29 | 26.81 | 0
F1_Ccross_Rself_K256 | 32/109 | 109 | 71 | 19 | 19 | 12 | 11 | 86 (77) | 11.01% | 15.86% | 23 | 199.0/681.0 | 48.0 | 11.02 | 15.34 | 0
F1_Ccross_Rcross_K256 | 109/109 | 109 | 71 | 71 | 71 | 7 | 32 | 70 (0) | 6.42% | 7.66% | 39 | 99.0/187.0 | 60.0 | 18.60 | 11.59 | 0
F1_Cself_Rcross_K1500 | not_run_by_design (all 109) | | | | | | | | | | | | | | |
F1_Ccross_Rself_K1500 | not_run_by_design (all 109) | | | | | | | | | | | | | | |
F1_Ccross_Rcross_K1500 | not_run_by_design (all 109) | | | | | | | | | | | | | | |

## T1b Single-point events (b−a = 1), E1

arm | single-point events | reachable | in-event | late
---|---|---|---|---
F1_ALL | 20 | 0 | 0 | 7
ppp_ALL | 20 | 0 | 0 | 8
F1_Cself_Rself_K1500 | 20 | 0 | 0 | 7
fff_OFFLINE | 20 | 0 | 0 | 7

## T1e Reachability × outcome, E1 (events)

arm | reachable: in-event / late / miss / unscored | unreachable: late / miss / unscored
---|---|---
F1_ALL | 40 / 15 / 16 / 0 | 15 / 20 / 3
ppp_ALL | 47 / 6 / 18 / 0 | 18 / 17 / 3
F1_Cself_Rself_K1500 | 40 / 15 / 16 / 0 | 15 / 20 / 3
fff_OFFLINE | 53 / 10 / 8 / 0 | 15 / 23 / 0

## T1c Dedup by input SHA (reviews/pr123_review6_aliases.csv)

arm | unique (input, event) | in-event at any observed cut | at every observed cut | keys seen at >1 cut
---|---|---|---|---
F1_ALL | 78 | 33 | 33 | 31
ppp_ALL | 78 | 39 | 37 | 31
F1_Cself_Rself_K1500 | 78 | 33 | 33 | 31
fff_OFFLINE | 78 | 44 | 39 | 31
Unique inputs in E1: 78.

## T1d Calibration sample size (F1_ALL legal prefix queries)

series < 3: 3; < 100: 71; median 63.0; min 0; max 1663; p99 of < 100 values is set by the top one or two (correlated) windows.

## T2 Synthetic fixture

arm | status | in-event | late | miss | delay | normal alerts/1000
---|---|---|---|---|---|---
F1_ALL | scored | 1 | 0 | 0 | 59.0 | 33.33
ppp_ALL | scored | 1 | 0 | 0 | 59.0 | 0.00
F1_Cself_Rself_K1500 | scored | 1 | 0 | 0 | 59.0 | 33.33
fff_OFFLINE | scored | 1 | 0 | 0 | 59.0 | 11.11
F1_Cself_Rself_K3 | scored | 1 | 0 | 0 | 119.0 | 11.11
F1_Cself_Rcross_K3 | scored | 0 | 0 | 1 | — | 0.00
F1_Ccross_Rself_K3 | scored | 1 | 0 | 0 | 119.0 | 33.33
F1_Ccross_Rcross_K3 | scored | 0 | 0 | 1 | — | 22.22
F1_Cself_Rself_K16 | scored | 1 | 0 | 0 | 59.0 | 0.00
F1_Cself_Rcross_K16 | scored | 0 | 0 | 1 | — | 11.11
F1_Ccross_Rself_K16 | scored | 1 | 0 | 0 | 59.0 | 22.22
F1_Ccross_Rcross_K16 | scored | 0 | 0 | 1 | — | 11.11
F1_Cself_Rself_K64 | scored | 1 | 0 | 0 | 59.0 | 33.33
F1_Cself_Rcross_K64 | scored | 0 | 0 | 1 | — | 44.44
F1_Ccross_Rself_K64 | scored | 1 | 0 | 0 | 59.0 | 33.33
F1_Ccross_Rcross_K64 | scored | 0 | 0 | 1 | — | 22.22
F1_Cself_Rself_K256 | unavailable | 0 | 0 | 1 | — | —
F1_Cself_Rcross_K256 | unavailable | 0 | 0 | 1 | — | —
F1_Ccross_Rself_K256 | unavailable | 0 | 0 | 1 | — | —
F1_Ccross_Rcross_K256 | scored | 0 | 0 | 1 | — | 22.22
F1_Cself_Rcross_K1500 | not_run_by_design | 0 | 0 | 1 | — | —
F1_Ccross_Rself_K1500 | not_run_by_design | 0 | 0 | 1 | — | —
F1_Ccross_Rcross_K1500 | not_run_by_design | 0 | 0 | 1 | — | —

## T3 Paired group bootstrap, group-equal in-event recall (E1, 109 series, exploratory)

contrast | diff | 95% CI | series | groups
---|---|---|---|---
F1_ALL − ppp_ALL | -0.0243 | [-0.0729, +0.0000] | 109 | 9
F1_Cself_Rself_K1500 − ppp_ALL | -0.0243 | [-0.0729, +0.0000] | 109 | 9
F1_ALL − fff_OFFLINE | -0.0539 | [-0.1153, +0.0000] | 109 | 9

## T4 Retro PREFIX → causal online bridge (E1 common subset, group-equal)

### F1_ALL (106 series / 6 groups; archive parity: complete and identical)

step | recall
---|---
B1 PREFIX archive, stitched points, B0 1% NMS120 (series.csv) | 78.93%
B2 same, re-stitched in this run | 78.93%
B3 window scores, start>=train_end, top-1% NMS120 (retrospective) | 70.70%
B4 prefix p99 threshold, any overlap (legacy v2 accounting) | 67.36%
B5 prefix p99 threshold, in-event only (causal) | 45.27%

### ppp_ALL (106 series / 6 groups; archive parity: complete and identical)

step | recall
---|---
B1 PREFIX archive, stitched points, B0 1% NMS120 (series.csv) | 68.26%
B2 same, re-stitched in this run | 68.26%
B3 window scores, start>=train_end, top-1% NMS120 (retrospective) | 70.19%
B4 prefix p99 threshold, any overlap (legacy v2 accounting) | 69.95%
B5 prefix p99 threshold, in-event only (causal) | 48.92%

### fff_OFFLINE (106 series / 6 groups; archive parity: complete and identical)

step | recall
---|---
B1 PREFIX archive, stitched points, B0 1% NMS120 (series.csv) | 73.24%
B2 same, re-stitched in this run | 73.24%
B3 window scores, start>=train_end, top-1% NMS120 (retrospective) | 75.75%
B4 prefix p99 threshold, any overlap (legacy v2 accounting) | 74.05%
B5 prefix p99 threshold, in-event only (causal) | 53.36%

## T5 Unscored rows by arm and reason (E1 + synthetic)

arm | status | reason | rows
---|---|---|---
F1_ALL | unavailable | no_prefix_calibration | 3
F1_Ccross_Rcross_K1500 | not_run_by_design | K=1500 self-only by design (not evaluated; not a capacity verdict) | 110
F1_Ccross_Rself_K1500 | not_run_by_design | K=1500 self-only by design (not evaluated; not a capacity verdict) | 110
F1_Ccross_Rself_K16 | unavailable | R_self: self_prefix_windows_5_lt_K_16 | 3
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_130_lt_K_256 | 4
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_247_lt_K_256 | 2
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_31_lt_K_256 | 12
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_44_lt_K_256 | 10
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_47_lt_K_256 | 4
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_55_lt_K_256 | 11
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_5_lt_K_256 | 3
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_63_lt_K_256 | 15
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_80_lt_K_256 | 16
F1_Ccross_Rself_K256 | unavailable | R_self: self_prefix_windows_97_lt_K_256 | 1
F1_Ccross_Rself_K3 | unavailable | no_prefix_calibration | 3
F1_Ccross_Rself_K64 | unavailable | R_self: self_prefix_windows_31_lt_K_64 | 12
F1_Ccross_Rself_K64 | unavailable | R_self: self_prefix_windows_44_lt_K_64 | 10
F1_Ccross_Rself_K64 | unavailable | R_self: self_prefix_windows_47_lt_K_64 | 4
F1_Ccross_Rself_K64 | unavailable | R_self: self_prefix_windows_55_lt_K_64 | 11
F1_Ccross_Rself_K64 | unavailable | R_self: self_prefix_windows_5_lt_K_64 | 3
F1_Ccross_Rself_K64 | unavailable | R_self: self_prefix_windows_63_lt_K_64 | 15
F1_Cself_Rcross_K1500 | not_run_by_design | K=1500 self-only by design (not evaluated; not a capacity verdict) | 110
F1_Cself_Rcross_K16 | unavailable | C_self: self_prefix_windows_5_lt_K_16 | 3
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_130_lt_K_256 | 4
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_247_lt_K_256 | 2
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_31_lt_K_256 | 12
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_44_lt_K_256 | 10
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_47_lt_K_256 | 4
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_55_lt_K_256 | 11
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_5_lt_K_256 | 3
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_63_lt_K_256 | 15
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_80_lt_K_256 | 16
F1_Cself_Rcross_K256 | unavailable | C_self: self_prefix_windows_97_lt_K_256 | 1
F1_Cself_Rcross_K64 | unavailable | C_self: self_prefix_windows_31_lt_K_64 | 12
F1_Cself_Rcross_K64 | unavailable | C_self: self_prefix_windows_44_lt_K_64 | 10
F1_Cself_Rcross_K64 | unavailable | C_self: self_prefix_windows_47_lt_K_64 | 4
F1_Cself_Rcross_K64 | unavailable | C_self: self_prefix_windows_55_lt_K_64 | 11
F1_Cself_Rcross_K64 | unavailable | C_self: self_prefix_windows_5_lt_K_64 | 3
F1_Cself_Rcross_K64 | unavailable | C_self: self_prefix_windows_63_lt_K_64 | 15
F1_Cself_Rself_K1500 | unavailable | no_prefix_calibration | 3
F1_Cself_Rself_K16 | unavailable | C_self: self_prefix_windows_5_lt_K_16 | 3
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_130_lt_K_256 | 4
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_247_lt_K_256 | 2
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_31_lt_K_256 | 12
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_44_lt_K_256 | 10
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_47_lt_K_256 | 4
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_55_lt_K_256 | 11
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_5_lt_K_256 | 3
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_63_lt_K_256 | 15
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_80_lt_K_256 | 16
F1_Cself_Rself_K256 | unavailable | C_self: self_prefix_windows_97_lt_K_256 | 1
F1_Cself_Rself_K3 | unavailable | no_prefix_calibration | 3
F1_Cself_Rself_K64 | unavailable | C_self: self_prefix_windows_31_lt_K_64 | 12
F1_Cself_Rself_K64 | unavailable | C_self: self_prefix_windows_44_lt_K_64 | 10
F1_Cself_Rself_K64 | unavailable | C_self: self_prefix_windows_47_lt_K_64 | 4
F1_Cself_Rself_K64 | unavailable | C_self: self_prefix_windows_55_lt_K_64 | 11
F1_Cself_Rself_K64 | unavailable | C_self: self_prefix_windows_5_lt_K_64 | 3
F1_Cself_Rself_K64 | unavailable | C_self: self_prefix_windows_63_lt_K_64 | 15
ppp_ALL | unavailable | no_prefix_calibration | 3
