# PREREG S9-FPS 草稿 v2：固定（無內容）位置子空間 × 逐序列位置置中

> **狀態：草稿，未凍結。** v1 寫於 2026-12-13，v2 同日依 Astra 審查（#113，[完整審查](https://github.com/kuo1234/time-series-research-discovery/blob/99a1871/research/dot-review-2026-12-13/ISSUE_113_FPS_REVIEW.md)）修訂，早於任何 S9 數字。Owner 審過、改成正式 `PREREG_S9_FPS.md` 並 push 之後才能執行。
> 不改動 Stage 7（Phase 1–3、EDB）任何檔案或判定；GPU 讓 Stage 7 優先。

## 0. 動機（v2 更正）

- v1 用「PCW 在多事件序列 −.085」當動機，這是錯的口徑：那是 mini-lab 的 PCW-k3 − RAW-k3（E15）。同 x30 比較為 −.024，排除 Yahoo/WSD 後為 +.031；以官方逐序列表、依 Stage 7 血緣排除重算 TSB-MULTI（182 條／158 組），**PCW-x30 − RAW-x30 = +.040**，組級 bootstrap 約 [.016, .064]（Astra 計算）。所以多事件序列**沒有**已知的整體 PCW 退步。
- 保留的問題：PCW 的第一步（逐序列、逐位置平均置中）對特定重複事件是否削弱證據？固定、序列無關的位置估計能不能取代它而不丟事件證據？這才是本研究要驗證的，不是投影本身的新穎性（DPLM-AD，arXiv 2611.35541，已有 probe／SVD／投影與同秩對照）。
- 白化本身不變（λ=0.1 全域 ZCA）：部分白化、截斷秩、Σ 插值已在 Stage 4 判負（`stage4/STAGE4_REPORT.md:180-187`）。注意：相同 λ 不代表相同 ZCA，投影後每序列仍重估共變異數。

## 1. 臂：2×2「逐位置置中 × 固定投影」＋同秩隨機投影

| 代號 | 逐位置置中 | 固定投影 | 角色 |
|---|---|---|---|
| ZCA-only | 否 | 否 | 2×2 基準 |
| B0 | 是 | 否 | 現行 PCW_x30 |
| FP | 否 | 是 | 主臂 |
| FPPC | 是 | 是 | 交互作用 |
| FPRAND | 否 | 同秩隨機正交基底 | 排除純降維 |
| FT | 減固定模板 | 否 | 只報告 |

全部之後接 `fit_zca(shrinkage=0.1)` 與 x30 讀出，其餘與 B0 逐位相同。

**無內容影像**：同 renderer 參數（240×240、linewidth 1、marker `*`、markersize 0.1、ylim (0,1)）畫 1 張只有座標框的空白圖＋19 條水平線（高度 .05–.95）。

**位置基底（v2 更正）**：v1 把每張圖去均值後的 token 全部堆疊做 SVD；那個 XᵀX 對每張圖內部的位置打亂不變，估到的不是位置成分。v2 只對**跨圖共享的位置模板**（225×D，跨圖平均後再減跨位置平均）做 SVD；各線高的殘差不進基底，另報被移除的比例。s 取模板能量 90%，這是**探針規則**，不稱為「位置訊號比例」；s ∈ {4, 8, 16, 32} 只當敏感度。程式：`agents/S9_FPS/possub.py`。

## 2. 執行順序（v2：先小試）

1. **小試**：從 589 名冊抽少量序列（組數由 Owner 定）**重新 encode 原始 P token**（v3 更正：S7-A3 串流後只留分數與雜湊；P2 快取只有 15×896 欄平均；W2-R 存的是 PCW 後 fp16，都不能用）。同一批原始 token 餵給所有臂。先每層一條對 S7 B0 做 parity（逐序列一致），再實測其餘成本，然後跑 ZCA-only、FP、FPRAND。EDB 不動。
2. **全池**只在小試顯示 FP − ZCA-only 有增量時才申請。

## 3. 評估與判定（事前寫定）

- 指標：官方 harness 的 VUS-PR；每序列 → 組內平均 → 組等權；分層 UCR／TSB-MULTI／TSB-SINGLE（同 `PREREG_S7.md`）。bootstrap：組級 10,000 次，seed 202712130901。
- **主要對比：FP − ZCA-only**（固定投影的增量）。FP − B0 不能單獨歸因，只報告。
- **特異性對比：FP − FPRAND**（同秩隨機投影）。

| 判定 | 條件 |
|---|---|
| `FPS_HARMFUL` | 任一分層 FP − ZCA-only 的 CI 上界 < 0 且點估計 ≤ −.03 |
| `FPS_INCREMENT` | 非 HARMFUL；全池 FP − ZCA-only CI 下界 > 0，且 FP − FPRAND CI 下界 > 0 |
| `FPS_NO_INCREMENT` | 其餘 |

- 若 FP 與 B0 只達等價，**不稱為「可移植」**；可移植性留給來源互斥的自然資料驗證。
- 機制報告（不參與判定）：模板能量與各線高殘差能量各被移除多少；`contamination_diagnostics` 與事件數的相關；FPPC 的交互作用。

## 4. 成本與排程

- 需要重新 encode（v3 更正）。依主線估計，24 組小試約 1–2 GPU 小時，另加 20 張無內容影像；parity 後以實測更新。全池須另行申請。GPU 讓 Stage 7 P2、P3 優先，小試排在 P3 之後或其空檔，遵守 kuo 資源守衛（GPU 比例總和 ≤ 0.95、可用 RAM ≥ 6 GiB）。

## 5. 待 Owner 決定

1. 小試用多少組、怎麼抽（建議依分層等量、固定 seed）。
2. s 的 90% 探針規則是否接受。
3. 若進到確認，來源互斥的自然資料從哪裡來（EDB 保留給 Stage 7）。
