# PREREG S7 第三階段：創新讀出（ViT4TS++ Phase 3）

**狀態：v1 定稿。** 寫於 2026-12-11，早於任何 Phase 1 候選指標、任何 Phase 2 數字與任何 Phase 3 數字。設計依據是 `agents/S7_P3/S7_P3_DESIGN.md`（以下稱「設計」），本檔與設計不一致時，以本檔為準。只做一輪。

## 0. 依據與揭露
- **Owner 決定**（2026-12-11）：論文是方法論文，主結果是自然任務的效能。Phase 3 以 **Phase 2 為對照**，所以勝出的部分不能歸給「監督」本身。
- 外部審查 R12 建議先用自然錯誤的診斷，決定要不要訓練新的讀出（R12 §1.4；設計 §4.1）。**本預登記不採用這個閘門**：
  - 方法是否成立，直接由自然任務上預登記的判準決定。
  - HEADROOM 的事件級橋接（`stage6/PREREG_HEADROOM.md` HEADROOM-A1 第 7 點）照常執行，只作為動機與背景；它的結果不影響本檔的臂、參數與判準。
- **新意界線**（設計 §8）：pairwise 排序損失、條件路由與 MoE 都有先例（RankNet、Rank-SVM、anomaly-ranking、Mixture-of-Experts），不能宣稱是首創。可以檢驗的是：在凍結的 ViT4TS++ 欄 token、固定的 P2 容量與輸入下，這些讀出在自然事件池上是否有增益。
- 所有結論都限定為「已曝光 DEV 上的巢狀估計」。

## 1. 公平比較契約（與 P2 完全相同，設計 §2）
1. 母體與分折：589 個 ID、S7 的來源組 5 折，以及 S7-A5 的共同有效集合。
2. 固定專家：外折 k 只讀取「排除折 k 後選出的那一個 Phase 1 組合」與 B0；全池最終模型使用全池最終組合。
3. 輸入：同一份 P2 的 layer-12 欄 token `[n_views, 15, 896]`、同一組 Phase 1 starts、同一組 P1／B0 欄級 rank logit，以及 38 維脈絡（S7-P2-A1）。
4. 訓練預算：P2 的配方（`PREREG_S7_P2.md` §3）、3 種子（20261208／09／10）、10 epochs、每組每 epoch 256 個視窗、相同的 optimizer steps、梯度裁剪 1.0、取最後一個 epoch、數值失敗時同種子重跑一次。
5. 巢狀隔離：外折 k 的 scaler、模型與訓練標籤只來自其他四折。
6. 計分：與 P2 相同的點重建、拼接與官方 harness 的 VUS-PR。
7. 容量：可訓練參數在 P2 的 ±10% 以內（P2 = 530,212，以正式的參數計數器為準）。
8. **主機**：P3 與 P2 的訓練、推論與評估都在 **kuo** 上進行，同一個比較不混用主機。
- **P2 對照**：使用 Phase 2 正式執行的外折預測，不重新訓練。

## 2. 臂（規格照設計，以下為摘要；不得在執行時更改）
| 臂 | 與 P2 唯一的差異 | 參數 |
|---|---|---|
| **P3-RANK** | 訓練損失：`L = L_P2 + 0.25 × L_pair`。`L_pair` 是事件欄相對 hard-normal 欄的 `softplus(1 − (z_event − z_hard))`；margin 1.0，λ = 0.25。<br>- hard normal：在同一個訓練 view 的純正常欄中，取固定輸入分數 `max(logit_P1, logit_B0)` 最高的一欄，同分取較小的欄索引。<br>- pair 的建構、去重與組等權權重 `1/(G_pair × E_g)` 依設計 §3.2。<br>- pair 只來自當 epoch 既定的抽樣視窗，不另外抽取。 | 530,212（不變） |
| **P3-PATH** | 閘門輸出由 3 路改為 4 路 `[P1, B0, local, contextual]`。<br>- `l_local = APP.head(ReLU(APP.proj(APP.norm(token))))`，不加位置、不經 Transformer；<br>- `l_ctx` 就是 P2 的 APP 輸出；<br>- head 共用。<br>- 依設計 §3.1。 | 530,277 |

- **P3-PAIR 不在本輪**。只有在以下條件都成立時，才另寫具名修正案加入：(a) ALIGN 判定為 `ALIGN_SUPPORTED`；(b) 修正案早於任何 P3-RANK 或 P3-PATH 的指標。否則標記為 `NOT_RUN`。
- 不得依任何結果調整 λ、margin、hard-normal 規則、路徑結構或容量。

## 3. 主要判準（外折；組級 bootstrap 10,000 次，seed 202712111501）
- 主要比較：每個臂 − P2 的官方 VUS-PR。每條序列算完先在組內平均，再取組等權；分層為 UCR、TSB-MULTI、TSB-SINGLE。
- **多重比較**：兩個臂構成一個 Holm 家族。
  - 雙尾 p 值由中心化的組級 bootstrap 計算：`p = (1 + #{|Δ_b − Δ̂| ≥ |Δ̂|}) / (B + 1)`。
  - 另報各臂的 percentile 95% CI。
- **判定的優先序**：資料或指標 fail-closed → HARMFUL → EFFECTIVE → POSITIVE_SMALL → NO_GAIN。

| 判定 | 條件 |
|---|---|
| `P3_HARMFUL` | 全體 CI 上界 < 0，或 UCR 的 CI 上界 < −.05 |
| **`P3_EFFECTIVE`** | 臂 − P2 ≥ +.02、CI 下界 > 0，**且**通過 Holm 校正；UCR 的點估計 ≥ −.02 且 CI 下界 > −.05；MULTI 與 SINGLE 的點估計都 ≥ −.03 |
| `P3_POSITIVE_SMALL` | CI 下界 > 0 且通過 Holm 校正，但未達上一列 |
| `P3_NO_GAIN` | CI 包含 0，或名目上為正但未通過 Holm 校正。這不代表等效 |

- 任何缺層、NaN、Inf、空組、非有限的 CI 端點，或共同有效集合不符，都在判定前報錯。
- 方法論文的主張：**只有** `P3_EFFECTIVE` 能寫成「自然任務的方法增益」。`P3_POSITIVE_SMALL` 只能寫成小幅增量。

## 4. 次要（描述，不影響判定）
- 臂 − B0、臂 − P1；AP；1% 固定候選預算的事件召回；長事件分層的候選命中率；逐種子與逐外折的數值。
- P3-PATH：各層的四路權重分布與閘門熵。P3-RANK：每 epoch 的有效 pair 數與 `G_pair`。
- **INCART**（已曝光，不是外部確認）：用 P2 的 D-B 程序報告臂 − P2，只作為 EDB 選擇表的守衛。

## 5. 與 EDB 的關係
- 由 `PREREG_S7_EDB.md` 的 S7-EDB-A7 規定（把 P3 路徑加入選擇表）。

## 6. 開跑前檢查（設計 §9；依 Owner 加速指示，不另設獨立的程式審查，這點在此揭露）
1. 589 個 ID 的 P2 token 總收據完整；Phase 1 結果的 SHA、外折輸入、分數、脈絡與 starts 都已驗證。
2. 參數計數收據：P3 各臂都在 P2 的 ±10% 以內。
3. 逐折的訓練輸入身分收據：除了指定的損失或分支之外，與 P2 完全一致。
4. 端到端的合成巢狀測試：置換外折 k 的標籤，不改變該折的 pair、權重、checkpoint 與預測。
5. 合成測試涵蓋：P3-PATH 的權重正規化、P3-RANK 的事件權重不因事件長度或重疊 view 而放大、NaN fail-closed。
6. 合成 batch 的耗時基準測試。每步時間不得超過 P2 的 1.5 倍，否則停下回報，不准減少步數。
7. 煙霧測試通過就執行。

## 修正案（2026-12-14 00:55；早於任何 P2、P3 的數字）：只報告、不影響判定的敏感度
- 主要比較另報**拿掉 OPPORTUNITY**（27 條）的估計與組級 bootstrap CI（同 seed）。依據：`agents/S7_P4/ROUTING_HEADROOM_ANALYSIS.md` 顯示，Phase 1 的單一元件增益有 37% 集中在這個家族。若判定成立、但拿掉後點估計 < +.01，報告必須寫明增益主要來自單一資料族。
- 閘門權重按資料族彙整報告。
