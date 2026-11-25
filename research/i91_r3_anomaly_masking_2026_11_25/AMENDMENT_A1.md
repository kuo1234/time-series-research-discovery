# R3 Amendment A1：Stage 2 計算平台改為 kuo（GB10 GPU）

**時間點：** Stage 1 的 render/encode/評分已在本機 CPU 用封存程式碼（`39e8cd6`）跑完或接近跑完，**`r3_metrics.py` 尚未執行**，Stage 1 的任何指標或標籤都還沒算。本 amendment 在計算 Stage 1 指標之前推送。

**原因：** Owner 於 2026-11-25 在對話中要求改用 kuo，以縮短時間（「你要不要全部都上kuo 跑 不然太久了？」）。Stage 1 不重跑；Stage 2 若被觸發，改在 kuo 上執行。

## 變更（只涉及平台與同平台比較，不改任何 fixture、arm、指標或判定門檻）

1. `r3_run.py`：新增環境變數 `R3_DEVICE`，預設 `cpu`，kuo 上設為 `cuda`。CLIP encode 在該 device 上執行，token 轉回 float32 CPU 後評分，評分路徑與封存版相同。`run_summary.json` 另記錄 `device`。
2. `r3_common.conditions(stage=2)`：新增自身正規化的 `W_<type>|OWN` 與 `WS_<type>_r<r>_<d>|OWN` 條件，與 Stage 2 的候選條件在同一平台、同一次執行中 render 與評分。
3. `r3_metrics.stage2`：(a) 與 (b) 的 OWN 參照優先取上述同平台條件（`own()`），找不到才退回 Stage 1 的分數。所以 Stage 2 的所有比較都在同一平台內完成，不跨 CPU/GPU。
4. **平台 parity（描述性，不作 gate 失敗條件）：** 在 kuo 上以 smoke seed（202611269001，不在分析集）重跑 gates R0/G1/G2/G3，並將 stitched 分數與本機 smoke 結果比較，報告 max |d| 與 Spearman ρ。若 kuo 上的 R0/G1/G2/G3 任一失敗，即為 `TECH_STOP`。

## 不變的部分

Stage 1 的 seeds、條件、arm、指標、判定規則（PROTOCOL.md §5）、Stage 2 的候選、門檻與觸發條件（§6）全部不變。Stage 2 只在 `labels_stage1.json` 的 `stage2_trigger = true` 時執行。
