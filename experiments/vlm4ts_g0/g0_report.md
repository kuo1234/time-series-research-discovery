# VLM4TS G0：`G0_ORIGINAL_SCREENING_BLOCKED`

> 歷史版本：此頁記錄取得遠端測試授權**之前**的資源 gate。使用者授權 `ssh kuo` 後，官方第一階段已執行；當前唯一 gate 與新增證據請見 [official_g0_report.md](official_g0_report.md)：`G0_PROTOCOL_INVALID`。本頁的 blocked 狀態不可再作當前結論。

依 [Issue #9](https://github.com/kuo1234/time-series-research-discovery/issues/9) 執行。唯一 gate verdict 是 **`G0_ORIGINAL_SCREENING_BLOCKED`**：固定於官方 SHA `8ab8c16414eb2c1a861dfc3e76f458180035a879` 的 ViT4TS 程式要求 `open_clip` 載入 `ViT-B-16`、`pretrained="openai"`；該公開權重 HTTP HEAD 顯示 350,837,078 bytes（約 334.5 MiB）。本 issue 限定零大型下載，工作環境也未裝 `open_clip`，故**沒有 B0 官方候選**。來源與其他實作 caveat 見 [official_screening_audit.md](official_screening_audit.md)。這是資源門檻的停止判定，不是原 ViT4TS 偵測能力的負面結果。

## 已完成的數值 proxy（探索性）

在正式執行前固定 [protocol.json](protocol.json)：3 seeds × 2 正常機制（同步、固定 lag）× 2 關係破壞方法（第 2 通道 IAAFT-like rank-preserving phase surrogate、事件內循環位移），共 12 個條件。每條資料以 2048 點 normal train、1024 點 normal calibration、4096 點 test 組成，另有 3 個關係事件、2 個單通道振幅事件、2 個 joint-roll 邊界對照。數值 B1/B2/B3/B4 使用同一 64 點視窗、16 點 stride、至多 16 個互不重疊的候選。這些方法都利用了 target normal prefix，是 **target-calibrated numeric proxy**；它們不等於官方 zero-shot ViT4TS。

| 等預算候選 | 關係事件 recall：phase surrogate | 關係事件 recall：channel roll | 單通道事件 recall |
|---|---:|---:|---:|
| B1：univariate numeric | 0.056 | 0.167 | 1.000 |
| B2：train-prefix lagged residual | 0.222 | 0.222 | 1.000 |
| B3：B1/B2 score union | 0.222 | 0.167 | 1.000 |
| B4：shuffled-train relation control | 0.056 | 0.111 | 1.000 |

以上是 6 個 seed × normal 機制條件的平均，每條 test 有 3 個關係事件。B2 在此生成程序中有弱關係訊號，但 B3 在第二種事件平均值低於 B2，且 B3 的 sham-boundary hits 平均為每條 test 1.5、B1 為 1.0；不能宣稱 union 有穩定增益或已控制誤報。逐條事件與候選見 [results.json](results/results.json) 和 [candidate_traces.csv](results/candidate_traces.csv)，包含陰性／未命中結果。所有候選以完整 test score 排序後取固定 top-16，屬**離線排名**；first-proposal delay 僅是此排名下的時間對齊量，不能宣稱線上偵測延遲。

獨立 reviewer 指出原先「與 interior 重疊 16 點」的命中規則，仍可能把含 splice 邊界的 64 點評分窗算作關係命中。那版結果已判為無效，不作證據。最終 protocol v2 要求**整個 64 點評分窗位於兩端各排除 16 點的 interior**，並以跨界候選的負向測試驗證；上表與保存的輸出均是修正後重跑結果。這是修正假陽性計數，不是依結果挑較有利門檻。

關係注入的事件內第 2 通道排序值完全相同（最大差值 0）；在每個事件的離散週期頻譜上，相對 PSD 差值最大約 0.037。邊界仍可能被 detector 利用，因此主要事件命中只計入兩端各排除 16 點的 interior，且另外保留 joint-roll sham 及邊界 jump 診斷。這不足以把所有 proxy 增益歸因於「純關係」；尤其 B1 在關係事件上仍有召回，說明事件邊界或有限樣本的單通道變化可能提供訊號。

以生成程序指定的 nominal lag 計算，事件內 channel 0→1 相關係數在注入前後的絕對差，12 條件 × 3 事件最小約 0.726、中位約 0.979；所以注入確實改變該項關係。這項檢查只用於事後驗證合成資料，不參與候選分數或校準。`normal_false_per_1k` 只計完全落在所有標記事件之外的候選；未被命中規則認可但靠近事件的候選另列為 `uncredited_per_1k`，不能與正常段誤報混用。

## 實際驗證與限制

- `python -m pytest tests/test_vlm4ts_g0.py -q`：5 passed；檢查候選預算與互斥、前綴訓練決定性、事件邊際／位移頻譜、事件評分，以及含 splice 邊界的候選不得算 interior 命中。
- `results.json` 保存 12 條條件、每條的事件、per-method 指標、wall time 和 process peak RSS；CSV 保存每個候選窗分數／是否被提案。沒有使用 test 標籤擬合 B1–B4；標籤只用於 trace 與事後評估。Oracle 候選只作上界診斷，不列入 gate。
- 本次最終重跑保存 3,036 個候選窗 trace；12 條件合計 CPU wall time 約 0.17 秒，process peak RSS 約 41,632 KiB。這是 NumPy proxy 的成本，不能外推為 ViT4TS 成本。
- 數值 proxy 的 B4 使用 train-source shuffle；這是破壞訓練關係的簡單對照，不是結構相近的另一個完整 detector。B3 的 score union 只證明此數值組合的效果，無法替代官方 B0+B2 的測試。
- B2 固定使用 4 點 lag；同步正常機制的 nominal lag 是 0，因此 B2 對該機制不是最佳的 lag model，不能將跨機制平均解讀為最優 relation detector 的表現。CSV 的 `label` 僅表示 relation/univariate 異常，`sham_overlap` 專門標示正常邊界對照。
- 官方程式本身以整條 series 作 preprocessing 與 median memory，且 threshold 使用同一條 score vector 的統計；日後如執行 B0，須分別報原始流程與 prefix-only 變體，不能混稱同一模型。

**結論界線：** H1「原始 ViT4TS 會漏掉純關係異常」仍為 `NOT_PROVEN`；H2「同 budget 的 relation proposal 能補回原始 B0 漏報」也為 `NOT_PROVEN`。本 G0 不能自動進 G1，不能主張 VLM 有額外價值。若要回答 H1，需先另案允許取得官方權重並建立相容環境，再固定 B0 單通道結果與逐通道 union 的對照。

本輪零 VLM API、零付費 API、零 GPU 訓練、零大型資料或 checkpoint 下載。
