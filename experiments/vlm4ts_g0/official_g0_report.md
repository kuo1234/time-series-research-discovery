# VLM4TS G0 遠端補測：`G0_PROTOCOL_INVALID`

依使用者 2026-10-22 新授權，在 `ssh kuo` 的獨立目錄執行 Issue #9 的官方 **ViT4TS 第一階段**。這份報告更新先前因權重資源受限而留下的 `G0_ORIGINAL_SCREENING_BLOCKED`：現在已取得官方連續分數，資源阻礙已解除；但實驗的候選歸因條件不足，當前唯一 gate 是 **`G0_PROTOCOL_INVALID`**。未執行 VLM 第二階段、API 或任何模型訓練。

## 可重現身分與協定

- 官方 repo 固定 `8ab8c16414eb2c1a861dfc3e76f458180035a879`，權重為 `ViT-B-16/openai`、SHA-256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。官方程式產生的 `QuickGELU mismatch` warning 保留；未當成靜默成功。
- 在 `spark-3994`（`ssh kuo`）使用 Python 3.12、既有 Torch/CUDA 與隔離 venv 的 `open_clip_torch==3.2.0`。原始官方 checkpoint 為公開 350,837,078 bytes；執行時在 `~/.cache/clip/ViT-B-16.pt`。GPU 只做推論，未訓練。
- [protocol_official.json](protocol_official.json) 在完整執行前固定：3 seeds × 2 種正常機制 × 2 種關係注入，12 條件；每條 train 2048、calibration 1024、test 8192 點，3 通道；`W=224`、step 56、每方法同樣 16 個互不重疊候選。事件長 448 點，兩側各排除 64 點；關係命中要求整個 224 點評分窗位於 guarded interior。
- B0 是**對每通道各自執行官方 univariate ViT4TS 後，由本實驗外加的 pooling/ranking wrapper**，不是官方提供的多變量模型或官方 `get_intervals` 輸出。原始連續分數採官方 `predict_scores`，每通道只用 normal calibration 段 robust scale，再取三通道最大值和共同 top-16 NMS。B0+B2 用同樣規則與 numeric relation 分數合併。其餘數值組也使用相同 224/56 grid 和 16 slots。
- 官方 ViT4TS 的整條資料 detrend/min-max 和全視窗 median memory 仍照原程式運行；normal calibration score 也會受其全資料 memory 影響。故 B0 是**transductive 官方 encoder + 自訂候選 wrapper**，資訊範圍比 train-prefix numeric B1–B4 大。這是保留原方法語義的重要限制。

## 結果

資料與每組候選見 [official_results.json](official-results/official_results.json) 和 [official_candidate_traces.csv](official-results/official_candidate_traces.csv)。12 條件共有 36 個關係事件；三個 seed 並未被事後挑選。事件內第 2 通道的排序值完全保留，單通道 PSD 相對差異最大約 0.011；指定正常 lag 下，前後跨通道 correlation 差絕對值最小約 0.773，確認受控注入確實破壞指定關係。邊界另設 joint-roll sham，但本實驗**沒有證明官方分數的有效輸入支援域完全落在 guard 後的事件 interior**。

| 方法，同 16 候選 | 關係事件命中／36 | 單通道事件命中／24 | sham 命中／24 | 解讀 |
|---|---:|---:|---:|---|
| B0：官方 ViT4TS 逐通道 + wrapper | 12 | 24 | 8 | 只是自訂候選規則的觀察值 |
| B2：train-prefix lagged numeric residual | 14 | 24 | 17 | 有數值訊號，sham 也多 |
| B0+B2：同預算 union | 13 | 24 | 12 | 相對 B0 只淨增 1/36，且 sham 多 4/24 |
| B4：shuffled-train relation control | 9 | 24 | 22 | 關係資訊破壞後降低，但仍受事件與邊界影響 |

這些是事件層級命中總數，並非 anomaly detection 的完整 precision/recall，也不能稱為 VLM 的效果。B0+B2 在個別條件有提升，也有退步；固定候選數讓不同事件競爭 slots。每通道官方推論、renderer 和所有條件合計約 571 秒，process peak RSS 約 3.0 GiB；`official_results.json` 保存各條件的每通道時間與整體成本。

## 唯一 gate 與未證明事項

**`G0_PROTOCOL_INVALID`**：雖然官方 encoder 真的產生了分數，B0 的事件計數仍由新增的 per-channel calibration、224-window mean、top-16 selector 決定，並非作者原本的 `get_intervals`。更關鍵的是，官方輸出先將重疊 image-window anomaly maps stitch 成逐點分數，再由我們平均 224 點；一個完整落在 64 點 guarded interior 的評分窗，其分數仍可能受接近事件邊界的其他重疊 image windows 影響。因此目前不能將 12/36 的候選結果歸因為「原 screening 對純關係異常漏檢」，也不能用 +1/36 的 union 淨增來判定 numeric 方法已充分。這正是 Issue #9 的 `G0_PROTOCOL_INVALID` 條件：邊界／比較預算雖已明列，**邊界污染未被有效隔離**。

H1「官方原始 screening 對純關係異常漏檢」仍是 `NOT_PROVEN`。H2「relation proposal 在同預算下穩定補回漏報且誤報可控」也仍是 `NOT_PROVEN`。上表僅是已保存、可重算的探索性數據；不得拿來主張正面或負面方法效果。依 #9 停在 G0，不自動進 G1。

## 驗證與後續查核

- 遠端先完成一條 1024 點 CPU 和 GPU 官方模型 smoke；完整 11,264 點、三通道條件也以單條件 smoke 成功，再跑固定 12 條件。
- 本地 `python -m pytest tests/test_vlm4ts_official.py tests/test_vlm4ts_g0.py -q`：8 passed。遠端完整執行 exit 0，取回 checkpoint hash、1,716 列候選 trace 與 12 條件結果；結果檔未包含模型訓練或 API 呼叫。
- 官方論文描述的權重 lineage 與 fixed code 的 `pretrained="openai"` 未必相同；本實驗只聲稱固定 Git SHA + 實際 checkpoint。使用的 Python/Torch 版本與官方 requirements pins 也不同，需保留環境限制。
- 若繼續此題，應先另案修正 G0：固定官方 `get_intervals` 的原生候選作一條獨立報表；針對自訂同預算 wrapper，用明確的 image-window → stitched-score 支援域計算有效 guard，或增加平滑且足夠長的事件 core；只在**不看本次結果而重新預註冊的測試資料**上判讀 H1/H2。不能靠改 prompt 或追加候選數挽救本次結果。
