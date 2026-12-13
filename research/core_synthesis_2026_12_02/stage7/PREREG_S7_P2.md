# PREREG S7 第二階段：監督式閘控讀出層（H5；ViT4TS++ Phase 2）

**狀態：v1 定稿。** 寫於 2026-12-11，早於任何 Stage 7 候選指標（Phase 1 的全池 encode 仍在進行）與任何 Phase 2 數字。只做一輪。

## 0. 依據與揭露
- `stage7/COMPONENT_CATALOG.md` 的 H5，以及「Step 5：在零樣本核心凍結後，把凍結核心當專家輸入」。
- **已知的先前結果**（都已曝光，影響本設計）：
  - P5 的 EGR-RR − PCW_x30 = +.100 [.082, .117]，MULTI +.121、UCR +.005、NONUCR −.010；但 RR 特徵沒有貢獻（RR − RR-shuffle +.004），INCART 上 RR − EGR-old 為 −.037（`stage5/STAGE5_LOG.md`）。
  - P1 的 M4 在 UCR −.173；P4 在 INCART-S 判 HARMFUL。
  - 所以監督式讀出的已知風險是 **UCR 與跨域**。
- 本階段**不使用 RR 特徵**，因為 P5 證明它沒有增量。
- 這是工程路線（Owner 底線中的退路），新意不在讀出層本身。結論限定為「已曝光 DEV 上的巢狀估計」。

## 1. 資料與分折
- 與 Phase 1 相同：589 個 lineage-eligible IDs、相同的來源組與 5 折公式（`PREREG_S7.md` §1），以及 S7-A5 的共同有效集合與零事件移除。
- **標籤**：只用真實逐點標籤，不使用合成增強。

## 2. 輸入
- **專家**：每個外折 k 都使用「在折 k 以外選出的 Phase 1 組合」的點分數（Phase 1 巢狀選擇的產物），以及 B0。兩者都轉成序列內的欄級 rank logit，同 P5 EGR 的專家轉換。全池最終模型使用全池選出的 Phase 1 最終組合。
  - Phase 1 的組合若在某折就是 B0，該折就只有一個專家，加上外觀專家。
- **外觀專家**：layer 12 的欄平均 token（15×896），經 P5 的 APP 結構（LayerNorm → 128 → 2 層 Transformer）。
  - token 由 Stage 7 的同一個 encoder 與渲染（S4_BENCH）產生，**只保存欄平均**，在 `agents/S7_P2/` 中另行編碼；不修改已凍結的 `S7_P1/`。
- **閘門的序列脈絡**：P5 EGR 的 44 維序列統計（`ctx44`），不含 RR。
- 閘門以 softmax 混合各專家的欄 logit（同 P5 EGR 的 forward）。

## 3. 訓練
- 沿用 P5 A1-2 凍結的配方：AdamW lr 1e−3、wd 1e−2、10 epochs、組等權取樣（每組每 epoch 256 個視窗）、pos_weight 上限 50、欄目標為 16 點的標籤平均、取最後一個 epoch。
- 3 種子（20261208／09／10），先平均點機率再算指標。
- **巢狀**：外折 k 的模型只用折 k 以外的序列訓練；scaler 也只在訓練部分擬合。
- 數值問題：梯度裁剪到 norm 1.0，並重跑該種子一次。

## 4. 指標與判準（外折；組級 bootstrap 10,000 次，seed 202712110701）
- 官方 harness 的 VUS-PR；每條序列算完先在組內平均，再取組等權；分層為 UCR、TSB-MULTI、TSB-SINGLE（同 Phase 1）。

| 判定 | 條件 |
|---|---|
| **READOUT_EFFECTIVE** | P2 − P1 ≥ +.02、CI 下界 > 0，**且** UCR 的點估計 ≥ −.02、CI 下界 > −.05，**且**另外兩層的點估計都 ≥ −.03 |
| READOUT_POSITIVE_SMALL | P2 − P1 的 CI 下界 > 0，但未達上一列 |
| READOUT_NO_GAIN | CI 包含 0 |
| READOUT_HARMFUL | CI 上界 < 0，或 UCR 的 CI 上界 < −.05 |

- P1 是 Phase 1 的外折組合分數，也就是同一外折、同一序列上的 Phase 1 輸出。
- 另報 P2 − B0。
- UCR 的守衛比 Phase 1 嚴，因為 UCR 是監督讀出的已知弱點。

## 5. 次要（描述）
- 外觀專家單獨的表現（APP）；只用閘門、不含外觀專家的版本（gate-only）。
- AP、p = 1% 的候選預算召回、長事件覆蓋；各種子數值。
- 閘門權重的分布；各層與各資料族。
- **INCART 轉移**：用 P5 的 D-B 管線，對 INCART 報告 P2 − P1（P5 曾在 INCART 上退化 .037）。

## 6. 與 EDB 的關係
- 若 P2 達到 `READOUT_EFFECTIVE`，EDB 轉移所測的「最終組合」改為「Phase 1 最終組合＋Phase 2 讀出」；EDB 的主要對比仍是最終系統 − B0。這必須在任何 EDB 分數之前，以具名修正案寫入 `PREREG_S7_EDB.md`。
- 否則 EDB 照原規格，只測 Phase 1 的最終組合。

## 7. 開跑前檢查
1. 外觀專家所用 token 的 parity：在 3 條序列上，與 S4_BENCH encoder 的 layer-12 token 欄平均一致。
2. 巢狀隔離：外折標籤改變，不影響該折的模型，只影響其評分。
3. 專家輸入確實是「折 k 以外選出的組合」，不是全池最終組合。
4. 煙霧測試通過就直接執行（Owner 指示加快）。

## 修正案 S7-P2-A1：序列脈絡統計的定義（2026-12-11；依實作者報告 `agents/S7_P2/S7_P2_IMPLEMENTATION_REPORT.md`；尚無任何 Phase 2 數字）
- P5 的 12 維統計，是對 4 個固定專家各自的 `grid_max` 值（每個 16 點段的最大分數），在整條序列上計算 mean、std、skew（`stage5/agents/S5_P2/s5_p2.py:136–149` 的 `grid_context_stats`）。
- **Phase 2 沿用同一個定義**，對象改為 2 個固定專家：
  - (a) 該外折的 Phase 1 組合，也就是「折 k 以外選出的組合」；全池最終模型則用全池最終組合；
  - (b) B0。
  - 每個專家取 `grid_max` 的 mean、std、skew，共 **6 維**；加上 P5 的 `ctx32`（序列 hidden 均值的投影），閘門的序列脈絡共 **38 維**。
- 某折的 Phase 1 組合若就是 B0，兩個專家槽仍保留，內容相同；架構不隨折改變。
- 統計量只用分數本身，不用標籤，並在每條序列內計算。
- 其餘照 §2。

## 修正案 S7-P2-A2：外觀專家 token 的編碼主機（2026-12-11；尚無任何 Phase 2 數字）
- kuo 的 GPU 已由 Phase 1 全池 encode 占滿，Phase 2 的 encoder 也曾因此觸發 Phase 1 的資源停止。所以外觀專家的欄平均 token **改在 lab2 上編碼**。encoder、渲染與權重與 S4_BENCH 相同。
- **條件**：開始之前，在 3 個 ID 上比對 lab2 與 kuo（S4_BENCH encoder）的 layer-12 欄平均 token，相對 L2 誤差 ≤ 1e−3（先前跨主機的實測約 6e−5）。不通過就停止。
- Phase 1 的專家分數全部來自 kuo，Phase 2 的訓練與評估也在 kuo。只有外觀專家的輸入 token 來自 lab2，在此揭露。

## 修正案 S7-P2-A3：判定優先序、巢狀輸入驗證、必報對比與 EDB 資格（2026-12-11；依 R12 §1.2、§6.7–§6.9；早於任何 Phase 1 候選指標與任何 Phase 2 數字）
1. **勘誤（§0 第 11 行）**：「P5 證明它沒有增量」改為「**P5 未建立預登記的 RR 增量**」。
2. **判定的優先序**：
   - 依序判定：`READOUT_HARMFUL`（全體 CI 上界 < 0，或 UCR 的 CI 上界 < −.05）→ EFFECTIVE → POSITIVE_SMALL → NO_GAIN。
   - NaN、Inf、缺少某一層、空組或 CI 端點非有限，都在判定前報錯（fail-closed），不得落入任何判定。
   - 這些都要有經過正式入口的負例測試。
3. **巢狀輸入**：
   - 外折 k 的訓練與測試，都只使用「排除折 k 後選出的那一個 Phase 1 組合」，不能使用其他外折各自選出的最佳組合。
   - 端到端測試，從 Phase 1 的選擇一路到 Phase 2：置換外折 k 的標籤後，該折的選擇、scaler、訓練輸入、checkpoint 與預測都不變，只有指標改變。
4. **必報**：P2 − B0、P2 − APP、P2 − gate-only，都附 CI。這些是描述性的，不會變成主要判準。
   - 兩個專家槽相同時（Phase 1 組合就是 B0），閘門權重報告的是同一專家的合併權重。
   - UCR 守衛是雙重守衛，不是正式的非劣性檢定。INCART 是已曝光的資料，不是新的外部驗證。
5. **token 收據**：每個 ID 都要綁定輸入、PNG bytes、解碼後的影像、renderer、encoder 權重、fp16 欄 token、視窗順序與 Phase 1 的 starts。589 個 ID 的總收據完整之後，才允許開始訓練。
6. **與 EDB 的關係**：§6 由 `PREREG_S7_EDB.md` 的 S7-EDB-A6 取代。

## 修正案（2026-12-14 00:55；早於任何 P2、P3 的數字）：只報告、不影響判定的敏感度
- 主要比較另報**拿掉 OPPORTUNITY**（27 條）的估計與組級 bootstrap CI（同 seed）。依據：`agents/S7_P4/ROUTING_HEADROOM_ANALYSIS.md` 顯示，Phase 1 的單一元件增益有 37% 集中在這個家族。若判定成立、但拿掉後點估計 < +.01，報告必須寫明增益主要來自單一資料族。
- 閘門權重按資料族彙整報告。
