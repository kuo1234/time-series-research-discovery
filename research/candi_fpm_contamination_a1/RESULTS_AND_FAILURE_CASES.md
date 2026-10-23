# RESULTS_AND_FAILURE_CASES（GB10，amendment 1 backend）

所有數字取自 `results/gate.json` 與 `results/rows.json`，由凍結的 `src/evaluate.py` 產生。執行環境：kuo GB10、官方 CANDI `28c9679e`、81 個 run（12 個 OFFICIAL 與 5×12 個反事實 arm、4 個 REPLAY_ALL、4 個未修改的官方 run、1 個 permuted-label 官方 run），每個 run 約 30–60 秒，0 個失敗。raw ledgers 的 sha256 見 `results/ledger_manifest.json`；打包檔 `a1_gpu_runs.tgz` 的 sha256 是 `313714b2…500371e`，存成 artifact，不入 git。

## 1. Validity gates（全部 PASS）

| Gate | 結果 |
|---|---|
| V1 frozen 對作者 cache | max relative diff 4.3e-7（2-1）、5.4e-7（3-2），門檻 ≤ 1e-5 |
| V2 instrumented 對未修改官方流程 | 4/4 條件 max abs diff = 0、SANA hash 相同 |
| V3 REPLAY_ALL 對 OFFICIAL | 4/4 條件 max abs diff = 0、hash 相同 |
| V4 permuted labels | max abs diff = 0 |
| V5（描述）GPU OFFICIAL 對舊專案 C3 GB10 | SMD_2-1 α1、α5 各 seeds 0–2：AUPRC 和 AUROC 差異都是 **0.0**（逐位重現舊專案的官方數值） |

## 2. 污染確實存在（RQ1，用穩定 window ID 計數）

| 條件 | OFFICIAL hard 選取（真異常），seeds 0/1/2 | OFFICIAL committed 異常數 / committed 總數 | weighted exposure |
|---|---|---|---:|
| 2-1 α1 | 142(58) / 142(58) / 139(57) | 279/15549、289/16031、267/15474 | 4.7–4.9% |
| 2-1 α5 | 310(76) / 303(71) / 264(65) | 178/11241、187/10981、165/10049 | 5.1–5.5% |
| 3-2 α1 | 11(11) / 11(11) / 11(11) | 943/18792、960/19698、955/19227 | 4.7% |
| 3-2 α5 | 164(87) / 163(87) / 164(87) | 985/19127、988/19262、991/19384 | 7.7% |

- 2-1 α5 seed 0 的 hard 310/76 和論文 Table 3 的 310/76 完全一致。
- held-out 的 3-2 污染更重：α1 的 hard 佇列 11/11 全是真異常；α5 的 hard 約 53% 是異常。
- weighted exposure 是每個 optimizer step 的 loss 權重中，落在異常 window 上的比例，已乘上 STEPS。

## 3. Primary：AUPRC（每個 seed）

| 條件 | seed | FROZEN | OFFICIAL | ORACLE_CLEAN | PLACEBO_DROP | RANDOM_CM | SCORE_CM | ORACLE_ENDO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-1 α1 | 0 | 0.2912 | 0.3145 | 0.3090 | 0.3088 | 0.3127 | 0.3115 | 0.3117 |
| | 1 | 0.2912 | 0.3142 | 0.3099 | 0.3097 | 0.3182 | 0.3117 | 0.3128 |
| | 2 | 0.2912 | 0.3129 | 0.3118 | 0.3113 | 0.3134 | 0.3118 | 0.3122 |
| 2-1 α5 | 0 | 0.2912 | 0.3318 | 0.3114 | 0.3113 | 0.3206 | 0.3274 | 0.3158 |
| | 1 | 0.2912 | 0.3493 | 0.3135 | 0.3130 | 0.3194 | 0.3168 | 0.3163 |
| | 2 | 0.2912 | 0.3001 | 0.3145 | 0.3150 | 0.3201 | 0.3223 | 0.3150 |
| 3-2 α1 | 0 | 0.1586 | 0.1988 | 0.2003 | 0.2004 | 0.1989 | 0.1986 | 0.2003 |
| | 1 | 0.1586 | 0.1954 | 0.1982 | 0.1982 | 0.1955 | 0.1953 | 0.1982 |
| | 2 | 0.1586 | 0.1950 | 0.1979 | 0.1980 | 0.1951 | 0.1949 | 0.1979 |
| 3-2 α5 | 0 | 0.1586 | 0.1967 | 0.1918 | 0.1919 | 0.1964 | 0.1965 | 0.1896 |
| | 1 | 0.1586 | 0.2014 | 0.1961 | 0.1961 | 0.2017 | 0.2015 | 0.1940 |
| | 2 | 0.1586 | 0.1965 | 0.1900 | 0.1904 | 0.1964 | 0.1966 | 0.1878 |

| 條件 | dAUPRC_oracle（s0/s1/s2） | 平均 | dAUPRC_placebo 平均 | material harm |
|---|---|---:|---:|---|
| 2-1 α1 | −0.0055 / −0.0043 / −0.0012 | −0.0036 | +0.0003 | 否 |
| 2-1 α5 | −0.0204 / −0.0358 / +0.0143 | −0.0139 | +0.0001 | 否 |
| 3-2 α1 | +0.0015 / +0.0028 / +0.0029 | +0.0024 | −0.0000 | 否 |
| 3-2 α5 | −0.0049 / −0.0053 / −0.0065 | −0.0055 | −0.0001 | 否 |

`dAUPRC_oracle = ORACLE_CLEAN − OFFICIAL`；`dAUPRC_placebo = ORACLE_CLEAN − PLACEBO_DROP`。

## 4. 解讀

1. **沒有任何條件接近 +0.02 的 harm 門檻**。唯一 3/3 seeds 為正的是 3-2 α1，平均只有 +0.0024，約為門檻的 1/8。另外 3 個條件中，清除污染反而在多數 seed 上讓 AUPRC 下降。
2. **ORACLE 和 PLACEBO 幾乎相同**：4 個條件的 `dAUPRC_placebo` 平均都在 ±0.0003 以內，儘管 placebo 的 committed 異常曝光仍有 1.6–2.6%，oracle 是 0%。也就是說，ORACLE 與 OFFICIAL 之間的差距，可以完全由「buffer 少了同樣數量的 windows」解釋，而不是由「移除的是異常」解釋。依本設計，contamination-attributable 的 marginal harm 在四個條件下都 ≈ 0。
3. 2-1 α5 的 OFFICIAL 本身跨 seed 波動大（0.300–0.349，舊專案 C3 中同樣存在）。ORACLE 和 PLACEBO 都穩定在 0.311–0.315。seed 2 的 +0.0143 是 OFFICIAL 在這個 seed 偏低造成的，不是 oracle 的優勢。
4. label-free 對照：RANDOM_CM 和 SCORE_CM 在 3-2 與 OFFICIAL 差距 ≤ 0.0005。在 2-1 α5 它們平均低於 OFFICIAL（0.3200 / 0.3222 vs 0.3271），但高於 ORACLE。也就是說，在這個 count- 和 schedule-matched 的設定中，FPM 的選擇本身沒有可辨識的優劣。這是附帶觀察，不在預設的 claim 中。
5. ORACLE_ENDO（live FPM 加上拒收，更新次數不同）和 ORACLE_CLEAN 方向一致，沒有改變結論。

## 5. 只做描述的指標（不影響 verdict）

- 固定 threshold 的 event recall：OFFICIAL 和 ORACLE 在 4 個條件都相同（2-1：0.9231/0.9231；3-2 α1：0.2000；3-2 α5：0.8000）。2-1 α5 的 OFFICIAL 比 FROZEN 少 1 個 event（1.0000 → 0.9231），但 ORACLE 也是 0.9231，所以那是 adaptation 本身造成的，不是污染造成的。
- 首次 contaminated update 之後的異常 window alarm rate（OFFICIAL vs ORACLE）：2-1 α5 是 0.3068 vs 0.2763（OFFICIAL **較高**）；其他條件差距 ≤ 0.0007。paired flips 中，「官方漏報但 oracle 命中」的總數，12 個 seed 加總為 23 個 window；方向相反的是 139 個。**沒有 anomaly masking 的跡象**。
- old-normal retention（最終模型在 validation split 的 FPR）：2-1 α5 的 OFFICIAL 是 0.0789，ORACLE 和 PLACEBO 都是 0.0352。OFFICIAL 對舊正常資料的分數上升，但 PLACEBO 在保留部分異常的情況下也是 0.0352，所以這也是 buffer 大小或軌跡的效果，不是污染的效果。其他條件差距 ≤ 0.0007。
- FPR（固定 threshold）：2-1 α5 的 OFFICIAL 是 0.0368，ORACLE 是 0.0275，PLACEBO 是 0.0278；其他條件差距 ≤ 0.0002。

## 6. 失敗與限制（全部保留）

- SWaT 因資料需申請而 BLOCKED，結果只涵蓋 SMD 一個來源家族（2 台機台）。
- 第一次在本機 CPU 執行時，每個 run 約 40 分鐘。依使用者要求，經 amendment 1 改用 GB10；CPU 跑完的 27/81 個 run 保留在本機 workspace，**從未被評估**。
- 舊專案的 #18、#21 沒有被重做。
- 本結果**不代表**「CANDI 對污染一般地 robust」，也不代表「FPM 是安全的」。它只說明：在這 2 台機台 × 2 個 α × 3 個 seeds、官方 SANA、STEPS 1/5 的設定中，選入的異常沒有造成可歸因的 AUPRC 退化。更高的污染率、其他資料集或更長的串流都沒有測。
