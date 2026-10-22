# VLM4TS G0 修復協定：兩個固定條件 smoke

使用者 2026-10-22 授權自行連線 `ssh kuo` 測試。依 [repair_smoke_protocol.json](repair_smoke_protocol.json) 的兩個事先指定條件執行官方 ViT4TS 第一階段，未做完整新 sweep、VLM API 或 G1。這是**流程 smoke**，不足以更新研究假說的 gate；PR #11 的當前唯一 verdict 仍是 `G0_PROTOCOL_INVALID`、H1/H2 為 `NOT_PROVEN`。

固定官方 source SHA `8ab8c16414eb2c1a861dfc3e76f458180035a879`，OpenAI CLIP `ViT-B-16.pt` SHA-256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。遠端 `spark-3994` 以 GPU 做**推論**；沒有訓練。每條 3 通道，官方 `predict_scores` 的完整輸入為 train 2048 + calibration 1024 + test 12288，image window 224、stride 56。官方全系列 preprocessing/memory 的 transductive 性質維持不變。

Reviewer 指出初版 runner 只雜湊參數指定的 checkpoint，未證明 OpenCLIP 實際讀同一檔案。修訂後的 preflight 要求官方 `src/` 對 HEAD 無修改、傳入 checkpoint 與 OpenCLIP 預設 `~/.cache/clip/ViT-B-16.pt` 為同一檔，並直接雜湊該 cache 檔；遠端重新驗證 preflight 通過。這個修正不改已執行 smoke 的取樣或 scoring 程式，但原始運行時的實際載入路徑仍是由當時 OpenCLIP 預設行為推定，不應聲稱有 runtime file-open trace。

兩條輸出表分開保存：`native_intervals.csv` 是每通道官方 `get_intervals` 的原生輸出；`candidate_provenance.csv` 是另外建的同 16-slot 候選 B0／B2／B0+B2，含由 image-window 幾何聯集得到的 raw support 起訖。`aligned_scores.csv` 保存 **92,160 筆**官方逐點連續分數，足以重算原生 intervals；另有 [summary.json](repair-smoke-results/summary.json) 記錄完整條件、數值控制與每通道時間。候選 support gate 要求整個可能 raw image 支援都落在 1024 點事件內；此幾何聯集已用固定官方 stitch/align 的 CPU impulse tap 在起始、內部、尾端候選檢查其保守性，但全系列 detrend/min-max 與 median memory 仍有全局依賴。

| 固定 smoke | B0 relation support hits | B2 | B0+B2 | 原生 interval 數／通道 |
|---|---:|---:|---:|---|
| seed 101，同步，phase surrogate | 0/3 | 1/3 | 1/3 | 5、2、4 |
| seed 211，lagged，single-channel roll | 2/3 | 3/3 | 3/3 | 6、3、7 |

每條 test 中 B0、B2、B0+B2 都各有 16 個候選，兩條共保存 96 個候選 provenance row。兩個 smoke 的 relation event 注入排序值完全保留；PSD 相對 L2 差分別約 0.004–0.005 與數值零。候選仍可能利用局部單通道線形改變，原生 interval 仍受全序列 EWMA/threshold、preprocessing 與 memory 影響；所以表中命中數只證明修復後的**程式與輸出流程可跑**，不證明純關係異常的因果效果。

遠端完整執行 exit 0，合計約 183 秒。CPU-only 官方 stitch/align/interval 依賴測試在 `ssh kuo` 為 3 passed；本地相關測試 10 passed、1 項因無官方 checkout 而 skipped。下一步仍是讓 reviewer 審查 [protocol_repair.md](protocol_repair.md) 的事件、支援域與 gate；本次兩條 smoke 不參與未來完整測試的成功門檻。
