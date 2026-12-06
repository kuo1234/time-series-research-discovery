# S4_BLINDT 重播說明

## 固定實驗輸入

- 固定 DEV-A 選集：`selected_dev_a.csv`（79 groups、79 條序列、21,275 views）。
- 上游：VLM4TS commit `0be0fc57112debc488b646202884547465d4a0fa`。
- CLIP 權重 SHA-256：`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。
- ViT view：240 點視窗、stride 60、batch 16；最多 768 views 時全參考，否則均勻 128 refs；OEWK `k=3`、重疊排除距離 240。
- 不讀標註的 CPU 候選：`multiwindow_innovation`、`prefix_phase_residual`；anchor 完成後可選擇產生 `rank2_fusion`。
- `prefix_phase_residual` 若 metadata 狀態非 `ok`，該方法該列從 metrics／fusion 排除；目前 archive 若有舊的零值 placeholder，evaluator 會忽略，重播時更新後的 candidate runner 會直接省略該 score array。

## 執行順序

1. 本機 MPS encoder（使用 Stage 4 scratchpad venv 與本機上游 snapshot／權重）：

   ```bash
   cd research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDT
   bash run_anchor_mps_local.sh
   ```

   runner 只讀 DEV-A 的 `x` 與原始資料 hash，不讀 label；view scores、metadata 與 forward ledger 透過 SSH 寫到 `~/core2612/S4_BLINDT/`。中斷後可直接重跑；已完成輸出會先做 provenance 檢查並跳過。全量上限為 40,000 forwards。

2. 所有 anchor 輸出齊備後，在遠端 `~/core2612/S4_BLINDT/code/` 執行：

   ```bash
   bash run_candidates_remote.sh
   METRICS_WORKERS=4 bash run_metrics_parallel_remote.sh
   bash run_summary_remote.sh
   ```

   CPU metrics 使用 4 個 `nice` worker、每個 1 個 BLAS／OMP／Numba thread；VUS-PR 使用 TSB-AD `opt_mem`（250 thresholds），test-only 指標同樣由 TSB-AD 官方 helper 計算。

3. 逐點 scores/token 留在遠端；將 `out/metrics/grouped/` 的逐序列、群組及 coverage CSV 與 `out/metrics/evaluation_run.json` 複製至本機交付目錄。保留遠端 `out/vit4ts/`、`out/baselines/`、`out/candidates/`、`out/metrics/` 供重播。

## 輸出與資源核對

- Anchor archive：`out/vit4ts/<sha256(id)[:24]>/vit4ts.npz`；包含逐點各臂分數、逐 view 分數、memory/grid diagnostics、reference IDs、package/source/weight/input hashes。
- 本次核驗：79/79 anchors、archive 成功 encoder forwards 合計 21,275；ledger 淨計 21,355（含 80 個已記錄的早期失敗嘗試），低於 40,000 上限。
- 因分段重播時只改 preflight／ledger 控制碼、未改 scoring 路徑，archive 內有三個 scorer file hashes：`2ffddf24…`（1 個 pilot）、`877d1fc7…`（72 個）、`d7ae665c…`（6 個）。每檔 metadata 保存完整 SHA-256；現行 runner 為最後一版。
- CPU baseline/candidate archives：`out/baselines/` 與 `out/candidates/`。
- GPU/encoder ledger：遠端 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`、本機 `stage4/ledger/stage4_ledger.jsonl`。不提交或同步原始逐點分數到 Git。
- 遠端 CUDA 若要重試，必須先按 `STAGE4_BRIEF.md` 取得 slot4 lock 並通過 10 GiB preflight；本次已成功的 MPS anchor 不需要重跑。
