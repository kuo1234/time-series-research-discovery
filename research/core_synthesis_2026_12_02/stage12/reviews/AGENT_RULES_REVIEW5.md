# 第五次審查代理的共同規則（主模型，2026-12-17）

所有執行第五次審查項目的代理都必須遵守。`S12/` = `research/core_synthesis_2026_12_02/stage12/`。

## 背景
- repo：`/Users/kuo/Desktop/code/tsrd-core`，分支 `research/core-synthesis-2026-12-02`。只在這個 repo 與指定主機的自己目錄寫檔。
- 主題：凍結 CLIP 的 ViT4TS 影像式時序異常偵測。成功標準是**同一套 CLIP 管線內，相對 B0 有所改進**（`S12/S12_EXPLORE_PLAN.md` §7）。第五次審查把問題收斂為「純 ViT」，界線見 `S12/reviews/CODEX_STAGE12_REVIEW5.md` §1。
- **B0**：W240／S60 渲染、L12、PCW patch NN x30；候選從 `train_end` 起每 60 點取完整 240 點窗，右界 `60·floor(T/60)`，窗均值、同分取早、NMS 起點距離 < 120、K = ⌈1% 候選數⌉。程式在 `S12/../stage7/agents/S7_P1/s7_p1.py` 與 `S12/S12_X/A/xlib.py`。
- 先讀：`S12/STAGE12_LOG.md` 最後幾節、`CODEX_STAGE12_REVIEW5.md`、`VIT_P0_HANDOFF.md`，以及你負責範圍的既有報告。

## 資料界線
- **只用探索池**（`S12/S12_FUSE/L/series.csv` 中去重後 `E == 1` 的 109 條、9 個來源組）與**合成資料**。`E == 0` 的 450 條是 Part V 驗證池，**不得讀它們的標籤或計算任何帶標籤的數字**。不碰 EDB、CONFIRM、任何封存資料（kuo 的 `~/vlm4ts_phase_r/e_confirm`、`g1_confirm`、`p3_holdout` 等）。
- 不動 Part V：kuo 上的 `S12_FUSE/V/run_part_v.py`（PID 1224331）、`out/full/`、`evaluation_metadata.csv.HOLD_REVIEW4` 都不要碰。

## 先寫計畫，再算數字
- 在自己的輸出目錄先寫 `PLAN.md`：問題、樣本、臂與對照、判讀規則、可接受的誤報與成本範圍。**提交並推送後，才可以計算任何新數字。**
- 不編輯任何 `PREREG_*`。不編輯 `S12/STAGE12_LOG.md`（主模型統一整理）。
- 所有偏離都寫在報告開頭。

## 主機與資源
- **lab**（`ssh -o BatchMode=yes -o ConnectTimeout=15 lab`，A6000，約 30 GB RAM）與 **lab2**（`ssh ... lab2`，另一台 A6000，約 30 GB RAM）：Owner 指示**不受 GPU／RAM 限制，直接跑，不用等待其他人**。兩台都是共用機，**不要碰別人的程序**。登入會印出橫幅，用 `grep -v` 濾掉。
- lab 的環境：`~/explore_2612/S12_PREFIX/env.sh`、`~/explore_2612/S7_SRC_RERUN/venv`、`~/explore_2612/S12_PERIOD/`（含 S7 B0 程式與權重路徑）。lab2 的 `~/explore_2612/` 幾乎是空的，需要自己搭環境（可從 lab 或 kuo 複製 venv 需求、程式與權重；權重 SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`，載入後核對）。原始序列在 lab 的 `~/explore_2612/S7_SRC_RERUN/core/S4_BENCH/data/series/`（只讀）。
- **kuo**（GB10）目前有 Part V、SHORT、LAYER 在跑，**不要在 kuo 開新的 GPU 工作**，除非你的任務明確需要 kuo 的既有快取；需要時 `set_per_process_memory_fraction` ≤ 0.15。
- **跨硬體**：比較的所有臂必須在同一台機器上算。lab／lab2 與 kuo 之間已知有約 1e−4 的浮點差，所以在 lab／lab2 上若需要 B0，請在同一台機器重算 B0，不要和 kuo 的 B0 混用。
- 長工作用 `nohup setsid` 背景跑，支援續跑（逐序列輸出、指紋核對），等待用會自動重連的迴圈，放在背景 shell。

## Git
- 只 `git add` 自己目錄的具體路徑；> 5 MB 的檔案不進 git（放主機，repo 只放索引與 SHA）。
- 推送：`git pull -q --rebase --autostash origin research/core-synthesis-2026-12-02 && git push -q origin HEAD:research/core-synthesis-2026-12-02 && git push -q -f origin HEAD:research/stage4-2026-12-06`。
- 多個代理共用同一個 worktree：遇到 `index.lock` 就等 15 秒重試，最多 20 次；不要刪別人的 lock。

## 交付與自審
- 輸出目錄內要有：`PLAN.md`（先提交）、`REPORT.md`（中文、簡潔、事實與推論分開、開頭寫偏離與限制）、可重跑的程式、只用標準庫從 CSV／JSON 重建表格的腳本（附 `--check`）、`SELF_REVIEW.md`。
- `SELF_REVIEW.md`：逐項對照第五次審查的對應要求，寫明「已做／部分／未做與原因」；資料界線核對（有沒有碰 E0 標籤）；重現方式與實際跑過的核對；已知限制與可能的錯誤來源；你自己認為結論可能錯的地方。
- 完成後提交並推送，在 PR #123（`gh pr comment 123 --repo kuo1234/time-series-research-discovery --body-file <檔>`）留一則簡潔中文回報，開頭寫你的代號，例如「Opus ONLINE｜」。用 6 行以內回報主模型。
