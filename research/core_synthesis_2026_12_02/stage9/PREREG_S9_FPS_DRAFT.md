# PREREG S9-FPS 草稿：以固定（無內容）位置子空間取代 PCW 的每序列位置置中

> **狀態：草稿，未凍結。** 寫於 2026-12-13，早於任何 S9 數字。Owner 審過、改成正式 `PREREG_S9_FPS.md` 並 push 之後才能執行。
> 不改動 Stage 7（Phase 1–3、EDB）任何檔案或判定；GPU 讓 Stage 7 優先。

## 0. 為什麼是這個，而不是「軟白化」

- Stage 4 已把部分白化、截斷秩、Σ 插值、光譜分割、NWP 判為負結果（`stage4/STAGE4_REPORT.md:180-187`），`stage7/COMPONENT_CATALOG.md:235` 也建議不再加白化變體。所以本草稿**不動白化本身**（仍是 λ=0.1 的全域 ZCA），只換掉 PCW 的第一步。
- PCW 的第一步是每序列、每 patch 位置的平均 token 置中（`stage4/harness/s4_vit4ts.py::center_positions`）。單用這一步其實比原始差（E3：只做每位置置中 .580 vs 原始 .628），要接 ZCA 才變好（PCW .787）。
- **機制假說 H-CONT**：多事件序列的位置平均被事件內容汙染，置中時把一部分事件證據也減掉，這是 PCW 在多事件序列 −.085（185 組，Stage 4）的原因之一。
- INSID3（`stage4/agents/S4_LIT/S4_LIT_ROUND2.md` §2.2）用噪聲影像估計 ViT 的位置子空間再投影移除；S4_LIT 已列為先例，但 repo 內沒有任何臂實際跑過「序列無關的位置估計」。2026 年 11 月的 DPLM-AD（arXiv 2611.35541）在 DINOv3 上用無內容影像做同樣的事，報告局部子空間建模因此由害轉益。
- 固定子空間不看任何序列，所以也是一個可攜的零樣本元件，可能比每序列估計更能轉移到 INCART 一類的外部資料（S4 外部 H1 −.043 未支持）。

## 1. 臂（全部之後接 `fit_zca(shrinkage=0.1)` 與 x30 讀出，其餘與 B0 逐位相同）

| 代號 | 第一步 | 角色 |
|---|---|---|
| B0 | 每序列每位置置中（現行 PCW_x30） | 對照 |
| FP | (I − BBᵀ) 投影，B 為無內容影像的位置子空間 | **主臂** |
| FT | 減去固定的無內容位置模板（只換「平均從哪裡估」） | 次要，拆解用 |
| FPPC | 先 FP 投影、再每序列置中 | 加成性檢查，只報告 |

**無內容影像**：同一 renderer 參數（240×240、linewidth 1、marker `*`、markersize 0.1、ylim (0,1)）畫 1 張只有座標框的空白圖＋19 條水平線（高度 .05–.95，間隔 .05），共 20 張，用與 B0 相同的 CLIP checkpoint 與 P-scale 取 token。程式：`agents/S9_FPS/possub.py::render_content_free`。

**s 的選法（事前固定）**：對 20 張圖的「每張圖去除全域平均後」的 P token 做 SVD，取累積變異達 90% 的最小 s。只用無內容影像，不看任何真實序列。s ∈ {4, 8, 16, 32} 只當敏感度報告。

## 2. 資料與評估

- **開發池**：Stage 7 的 589 個 DEV ID（同 `PREREG_S7.md` §1 的資料池、來源組、5 折定義）。這些序列對 PCW 已曝光，所以本輪是**探索**，不是確認。
- **指標**：官方 harness（`stage4/harness/`，TSB-AD v1.5，`find_length_rank`）的 VUS-PR；每序列 → 組內平均 → 組等權。mini-lab VUS 不參與判定。
- **分層**：UCR、TSB-MULTI（事件數 ≥ 2）、TSB-SINGLE，定義同 `PREREG_S7.md`。
- **bootstrap**：組級 10,000 次，seed 202712130901，百分位 CI。

## 3. 判定（事前寫定）

**主要終點**：FP − B0，在 **TSB-MULTI** 的組等權 VUS-PR。

| 判定 | 條件 |
|---|---|
| `FPS_HARMFUL` | 任一分層 FP − B0 的 CI 上界 < 0 **且** 點估計 ≤ −.03 |
| `FPS_MULTI_GAIN` | 非 HARMFUL；TSB-MULTI CI 下界 > 0 且點估計 ≥ +.02；全池點估計 ≥ 0 |
| `FPS_PORTABLE_EQUIVALENT` | 非 HARMFUL；全池 FP − B0 的 90% CI 落在 [−.02, +.02] 內（序列無關版本與 PCW 等價，價值在可攜性） |
| `FPS_NO_GAIN` | 其餘 |

守衛刻意用「CI 上界 < 0 且點估計夠差」而不是單一點值門檻：本輪重算顯示，S7 的 −.03 點值守衛在真實效果為零時，UCR（29 組）約 12%、NONUCR 約 18% 會誤判失敗。

**機制終點（只報告）**：`contamination_diagnostics` 的 `pos_share_in_basis` 與序列事件數的 Spearman 相關（預期為負）；以及 FT − B0 與 FP − B0 的差，區分「平均從哪裡估」和「移除整個子空間」。

## 4. 後續與確認

- 只有 `FPS_MULTI_GAIN` 或 `FPS_PORTABLE_EQUIVALENT` 才值得確認。確認資料**必須在看到任何 FP 數字前**由 Owner 指定且來源互斥；EDB 保留給 Stage 7，不動。
- 若 FP 進入下一輪，可作為 Stage 7 槽位外的新零樣本元件，或 VLM 閉環（VLM 判正常的視窗回寫參考庫）的前處理。

## 5. 成本與排程

- **不需重新 encode**：kuo 上 Stage 7 的 589 條 P token 若仍在，只要再 encode 20 張無內容影像（數秒）。
- 計分：每臂一次 `score_memory_geometry`（P-scale、x30），與 B0 同量級；3 個新臂估計數個 GPU 小時。FT、FPPC 可在 lab2 跑。
- 排在 Stage 7 Phase 3 與 ALIGN 之後，不搶 GPU。

## 6. 待 Owner 決定

1. 確認池用 589 開發池是否可以，或改用 P5 的 511 條。
2. s 的 90% 門檻是否接受。
3. 確認資料的來源（目前 S4_DATA_SCOUT 沒有現成方案）。
