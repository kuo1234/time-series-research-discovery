# VLM4TS G0：關係異常候選召回

> **最新研究設計（不改舊 G0）：** [G0_multivariate_dual_stage_reframe.md](G0_multivariate_dual_stage_reframe.md) 自審後有條件保留「多通道 relation-aware candidate screening + 可驗證 VLM cross-channel explanation」的**雙階段**方向。這是新的 `DUAL_STAGE_DESIGN_ONLY` track，並非已證明新穎性／性能，也未授權 GPU、VLM API 或 G1。舊 Issue #9 的實驗 verdict 仍為 `G0_PROTOCOL_INVALID`，H1/H2 仍 `NOT_PROVEN`。[G0_reframe_decision.md](G0_reframe_decision.md) 的原先 `PARK` 意見保留為當時 screening 假說的歷史研究決策。

依 [Issue #9](https://github.com/kuo1234/time-series-research-discovery/issues/9) 做受控、低成本的候選生成檢驗。本目錄的 numeric B1–B4 是**目標資料前綴校準的 proxy**；它們不等於 VLM4TS 的零樣本 ViT4TS。

執行前在 [protocol.json](protocol.json) 固定三個 seeds、同步／每通道延遲 4 點的正常 AR(1) 機制，以及兩種關係破壞注入：把第 2 通道事件內改為保持其排序值、近似保持 PSD 的 phase surrogate，或把事件內第 2 通道循環位移 24 點。事件長 128；前後各 16 點另列邊界，主要關係命中要求完整評分窗落在 interior。共同位移所有通道的事件是 splice 邊界控制；另有單通道振幅異常。完整事件的單通道邊際仍可能在局部評分窗或邊界產生變化，因此本輪不把它稱為已證成的純關係異常。

train（2048 點）→ normal calibration（1024 點）→ test（4096 點）依時間順序；所有參數、標準化與分數尺度只用前兩段。測試事件標籤只用於最後計算召回與候選歸因。各方法固定每 4096 點至多 16 個互不重疊的候選視窗；全段 top-k 是離線 G0 排名分析，不能宣稱線上警報或即時延遲。正式 ViT4TS 的可行性及任何 B0 結果以 [official_screening_audit.md](official_screening_audit.md) 為準。

若官方預訓練權重需大型下載或環境不可用，唯一 verdict 先按 `G0_ORIGINAL_SCREENING_BLOCKED`，proxy 數字只作可重現 feasibility，不能解讀為原版 screening miss 或論文改良成效。[g0_report.md](g0_report.md) 記錄結果與限制。

**2026-10-22 遠端補測：** 使用者另行授權 `ssh kuo` 取得權重並測試。官方 ViT4TS 第一階段已產生連續分數；[official_g0_report.md](official_g0_report.md) 是目前 verdict，為 `G0_PROTOCOL_INVALID`。原先的 [g0_report.md](g0_report.md) 僅保留補測前的歷史狀態。補測協定、可重現腳本與原始輸出分別在 [protocol_official.json](protocol_official.json)、[run_official_g0.py](run_official_g0.py) 與 `official-results/`。

**Review 後的兩條固定 smoke：** 使用者再授權 `ssh kuo` 測試；[repair_smoke_report.md](repair_smoke_report.md) 保存修復協定下的兩個固定條件、原生 intervals、完整逐點官方分數及候選 raw support。這是流程檢驗；當前唯一 verdict 沒有改變。

**最新 owner review 後的 v4 CPU preflight：** [preflight_v4_report.md](preflight_v4_report.md) 保存 36 個預定事件的全段關係／邊際／PSD 檢查，以及支援範圍有效的局部單通道差異。局部混淆仍存在，因此 `G0_PROTOCOL_INVALID` 維持，沒有啟動新 GPU sweep。`protocol_v4.json` 是待審查、**尚未封存供確認性推論**的候選協定。

**研究決策：** 最新 review 只要求一份設計判斷；[G0_reframe_decision.md](G0_reframe_decision.md) 建議暫停 VLM4TS 論文主線，明確區分數值候選召回與 VLM 長視野驗證的可能貢獻。本輪沒有 v5 程式、seeds 或新實驗。

**2026-10-23 P0 文獻與設計審查：** [P0_dual_stage_literature_eval_review.md](P0_dual_stage_literature_eval_review.md) 核對近期解釋／多變量競品、分開 H-S 與 H-E，並提出可拒答的證據合約及 8 案例、24 模型呼叫的**未來審批用**評估包。H-S 暫停作為主貢獻，H-E 只保留條件式研究機會；沒有模型呼叫或新實驗。Issue #9 的歷史 `G0_PROTOCOL_INVALID` 維持。

遠端在 repo 根目錄執行的命令（需先備妥固定 SHA 的官方 checkout、`open_clip` 與 SHA 相符的 checkpoint）：

```bash
python experiments/vlm4ts_g0/run_official_g0.py \
  --official-root /home/p76141495/codex-research/vlm4ts-g0-20261022/official \
  --protocol experiments/vlm4ts_g0/protocol_official.json \
  --out /home/p76141495/codex-research/vlm4ts-g0-20261022/official-results \
  --device cuda \
  --checkpoint-path /home/p76141495/.cache/clip/ViT-B-16.pt
```

在已安裝 NumPy 的環境執行：

```powershell
python experiments/vlm4ts_g0/run_g0.py --protocol experiments/vlm4ts_g0/protocol.json --out experiments/vlm4ts_g0/results
python -m pytest tests/test_vlm4ts_g0.py -q
```

此 proxy 使用 64 點窗、16 點 stride，與官方 ViT4TS 預設 224 點窗、56 點 stride 不同。輸出 `candidate_traces.csv` 與 `results.json` 中沒有 B0；`oracle_upper_bound` 只使用標籤作事後診斷。
