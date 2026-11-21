# 04 — MINIMAL_PILOT_PROTOCOL

日期：2026-11-21。

## 結論：不建議執行任何訓練 pilot

依任務書 Gate 4：「只有前面三個 Gate 都通過時，才允許選擇一個主要候選進行小型 Pilot。」

| Gate | 結果 |
|---|---|
| Gate 0 證據 | 通過（01 §1） |
| Gate 1 訓練必要性 | **未通過**：TN-1 事前判定 `INSUFFICIENT_EVIDENCE`；依任務書規則，找不到「改權重才能解除的限制」→ `TRAINING_NOT_JUSTIFIED`（01 §3） |
| Gate 2 新穎性 | 機制層 `PRIOR_ART_SUBSUMED`；完整合取只屬 (ii)＋(iii)（02 §4） |
| Gate 3 訓練目標 | 三個候選全部未通過（03） |

因此**沒有封存、也沒有執行**任何訓練。本次不使用 kuo GPU、不開新標籤、不動保留種子。

## 若 Owner 仍要求做一次訓練 pilot：唯一可接受的最小設計（草案，未封存）

這一節只是為了讓「為何不做」可被檢驗：如果 Owner 推翻 Gate 1 判定，下列是成本最低、對候選最公平、而且最可能給出乾淨否證的設計。

**目標機制（事前固定）。** 1–4 點事件（E-CAUSE 的 SPK1／SPK4／STK4／REV4 類），在 TN-1 fixture 的新種子上。
**資料。** 訓練：TN-1 生成器新種子 9101–9110 的參考段（只用正常資料）。評估：種子 9201–9210（新產生）。真實資料不用於訓練或挑選。

| 臂 | 內容 | 可訓練參數 |
|---|---|---|
| A0 | 凍結 Final＋reference-only OEWK（現行規則） | 0 |
| A1 | 凍結 B6＋OEWK、僅 P 尺度 | 0 |
| A2 | 凍結 B6 → 2 層 MLP 讀出（輸出 896 維），以 A3 相同的目標與步數訓練 | 與 A3 相同 |
| A3 | B6 之後插入一個殘差 adapter（`h + 0.1·W₂ GELU(W₁ h)`，瓶頸 64，≈115k 參數），**唯一位置、唯一 λ、唯一學習率**；訓練目標：03 的 A（L_loc＋L_keep） | ≈115k |
| A3-rand | A3 的 adapter 隨機初始化、不訓練 | 0 |
| A3-frozen | A3 的 adapter 以零初始化（等於 A1） | 0 |
| 數值 | DIFF、數值子序列 kNN（m = 4、16） | 0 |

**預算。** 單一設定：2,000 步、batch 32、AdamW 1e-4、bf16 GPU；預估 < 15 分鐘（kuo GB10）。不搜尋層、rank、λ、學習率、loss 權重。
**主要估計量。** 評估種子上，目標類別等權的 token 層級 kNN AUROC（Addendum A 的配對負例）與時間點層級 point AP（E-CAUSE 的讀出），A3 − max(A1, A2)。
**事前門檻。** A3 − max(A1, A2) 的種子 bootstrap 95% CI 下界 > +0.02，且數值 kNN 不在 CI 內勝過 A3，且非目標類別（16／64 點）不劣 −0.02。
**停止規則。** 任一條不成立 → `PILOT_NO_INCREMENT`，ViT4TS 表徵訓練線停止，不追加候選。若 A2 ≥ A3 → `SIMPLE_BASELINE_SUBSUMED`。
**仍無法回答的事。** 即使通過，也只說明合成 fixture 上的層內適配有增量；不構成方法新穎性（02 §4），也不是真實資料確認。

## 我的建議

不要執行這個 pilot。TN-1 Addendum A1 顯示，在 B6 上**有標籤**的線性讀出相對 normal-only kNN 多 0.07–0.16 AUROC（01 §2）。這是「同一注入器訓練與測試」的上限，含學注入器的成分；normal-only 的訓練目標只能取得其中一部分，而且凍結特徵之上的讀出（A2）就能取得，不需要改 ViT 權重。同時，16 點數值 kNN 對所有 CLIP 層級的 kNN 在 1–4 點事件上都不輸。pilot 最可能的結果是 `SIMPLE_BASELINE_SUBSUMED`（A2 ≥ A3）或被數值方法取代。
