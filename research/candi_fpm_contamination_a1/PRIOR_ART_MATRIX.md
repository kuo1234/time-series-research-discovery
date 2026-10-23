# PRIOR_ART_MATRIX — Stage 0（read-only）

日期：2026-10-22。本文件在任何 Stage 2 harm 計算之前完成並隨 freeze commit 推送。

## 0. 核對「10–25%」說法

來源：CANDI arXiv 2604.01845（AAAI 2026，DOI 10.1609/aaai.v40i17.38524）Table 3 與其下一段文字（α=5.0）。

| 機台 | Hard 選取 / 其中異常 | Moderate 選取 / 其中異常 | 總選取 / 總異常 | 全部 contamination |
|---|---:|---:|---:|---:|
| SMD 1-8 | 4,332 / 497（11.5%） | 14,924 / 178（1.2%） | 19,256 / 675 | 3.5% |
| SMD 2-1 | 310 / 76（24.5%） | 10,948 / 107（1.0%） | 11,258 / 183 | 1.6% |

- 論文文字寫的是 FPM 選出的 potential false positives 中約 10%（1-8）和 25%（2-1）是真異常。對照 Table 3，**這兩個數字只對應 hard 佇列**。若把 moderate 也算進來，總體 contamination 只有 1.6–3.5%。
- 論文的計數來自官方 adapter 的 label 計數器。該計數器用 `iter*len(scores)` 計算 offset，最後一個變長 batch 會錯位（見 OFFICIAL_REPRODUCTION_AUDIT §3）。因此本 issue 改用穩定 window ID 重新計數。
- 論文說 CANDI 仍勝過 baseline，所以對中度污染有 robustness。但論文**沒有**做 clean-selection 反事實，所以不能據此推出「污染無害」。論文 Limitations 也只把提升 FPM 準確度列為未來方向。

## 1. 舊專案（xlstm_anomaly）已做與未做

| 舊工作 | 內容 | 與 A1 的關係 |
|---|---|---|
| Phase C / C-v2（`codex/cross-channel-utility-c0`，reports/phase_c*） | 在 GB10 GPU 上跑官方 28c9679e 與 released checkpoint：SMD 1-8 α5 seed0 的 hard 佇列為 237/1275 異常（18.59%），總體 436/11022（3.96%）。C1-R（released-artifact fidelity）PASS；C1-P（paper-table fidelity）MISMATCH / UNRESOLVED_LINEAGE | **RQ1 已部分回答**（1-8 單一條件，用穩定 ID 計數） |
| C3 | 1-8、2-1 × α{0.5,1,5} × 5 seeds：committed contamination 1.58–4.06%，6 個條件都是 5/5 seeds 選入異常；2-1 有 660–1252 次重複異常曝光（STEPS=5） | **RQ1 已回答**（只限 1-8、2-1）；README 明說 *H1-harm NOT TESTED* |
| Phase D-v2 | 合成 D=8 資料、單一次 native SANA step 的受控污染 c≤20%，12 個比較都低於 0.02 AP margin | 只是 **controlled、單步、合成資料**；不是 natural SMD 的多步軌跡 |
| `reports/h1_status.json` | `H1_admission=GO`、`H1_controlled_harm=STOP`、**`H1_natural_harm=NOT_RUN`**、`H1_harm_overall=UNRESOLVED` | 2026-09-13 的 amendment 明說 natural-SMD counterfactual **沒有被 waive，也沒有被執行** |
| #18（P4-B） | rank-2 linear AE 上的 CANDI-style baseline，用合成 5-group benchmark，結果是 ADAPTATION_HARMS_RETENTION | **不是官方 CANDI**，也不是 FPM 污染的 marginal harm；問的是 quarantine/admission，不同問題 |
| #21（P6-A） | 沒有執行就結案，Safe Admission 主線停止 | 無重疊；A1 不重啟 admission、legitimacy 或 rollback 主張 |

## 2. 外部 prior art（2025–2026）

| 工作 | 領域 | 是否處理 TTA 樣本污染 | 是否量測官方 CANDI 的 marginal harm |
|---|---|---|---|
| CANDI（AAAI 2026） | MTSAD TTA | 用 FPM（score + latent Mahalanobis）篩選；承認可能選到異常 | 否（只有 Table 3 計數） |
| M2N2（AAAI 2024） | MTSAD TTA | 用 score < threshold 篩選；沒有污染控制 | 否 |
| RTTAD（arXiv 2605.10242） | **tabular** AD TTA | 明確用 risk-aware、偽標籤分流抑制污染 | 否；是方法論文，不是 time series，也不是 CANDI 反事實 |
| EPHAD（arXiv 2510.21296） | AD，資料污染下做 post-hoc 調整 | 不更新模型參數 | 否 |
| ConCord、VGCL（舊專案 #21 背景） | continual AD、varying conditions | rehearsal / validation-before-deploy | 否 |

## 3. 可量測但尚未解決的問題

**在官方 CANDI、natural SMD、多步完整 TTA 軌跡上，FPM 選入異常，相對於 clean-selection 反事實，是否造成可量測的偵測退化？**

論文沒有做這件事，舊專案把它列為 `H1_natural_harm=NOT_RUN`，外部工作也沒有找到。RQ1（selection 污染率）在 1-8、2-1 上已被舊專案回答，本輪重用並在新 backend 和新 held-out 機台上重新記帳，不重做成獨立主張。

## 4. Stage 0 判定

- `PRIOR_ART_OR_PRIOR_PROJECT_COVERED`：**否**。RQ1 部分已覆蓋，但 issue 的核心 RQ2（marginal causal harm）在 natural trajectory 上從未被執行。
- novelty threat：RTTAD 已在 tabular TTA 中把「抑制污染」做成方法。若 Stage 2 PASS，Stage 3 的任何改良都必須正面區分 RTTAD 的 pseudo-label 分流。這只影響 Stage 3，不影響 Stage 2。
- 因此進入 Stage 1 / 2 的有界 pilot。
