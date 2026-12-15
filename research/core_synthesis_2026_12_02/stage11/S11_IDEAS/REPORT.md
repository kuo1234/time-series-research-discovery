# S11_IDEAS 執行報告：PREFIX-SCALE 幾何診斷

## 結論

**合成測試通過；DEV 幾何診斷因輸入無法完整配對而停止。** 按原先固定的 511 條 cohort，511 個 score 檔名都能對上 DEV manifest，但現有 589 個 S4_BENCH 序列快取只配到 167 條，另 344 條沒有可用序列檔。沒有縮小 cohort；本輪配對稽核未讀 score NPZ、也沒有產生任何 DEV 事件、clipping、CI 或方法效能結論。總決策為 **`STOP_DO_NOT_ADVANCE`**。

本輪候選並非新方法：Stage 7 `COMPONENT_CATALOG.md` §T10 已提出強尖峰壓縮其餘振幅及分位裁切，且因渲染語意改變、可能削掉尖峰而判高風險／不建議。本輪只完成它的合成像素幾何診斷；既沒有測試 ViT，也不足以重新推薦 T10。

## 事前規則與合成結果

依凍結計畫 `PLAN_PREFIX_SCALE.md`，固定比較整條 detrended 序列的 GLOBAL min–max 與只用正常前綴 median／scaled-MAD 的 PREFIX-ROBUST；畫布代理高度 240 px。256 個固定 seed 配對各含長度 4、振幅為前綴標準差 0.5 倍的弱事件；對照在另一位置增加長度 1、振幅 64 倍的強極值；另有無強極值負對照。程式固定抽樣標準常態噪音（σ=1），不同 seed 產生不同 realization／實測前綴標準差，再依各自前綴標準差設定注入振幅。

| 指標 | 結果 | 凍結門檻 |
|---|---:|---:|
| 有遠端強極值時，GLOBAL 弱事件對比高度中位數 | 1.652 px（P10 1.616） | `<2 px`，通過 |
| 同條件 PREFIX-ROBUST 高度中位數 | 18.581 px（P10 18.111） | `≥8 px`，通過 |
| robust/global 高度比中位數；至少 2 倍的配對比例 | 11.249 倍；100% | `≥90%` 配對達 2 倍，通過 |
| PREFIX-ROBUST 正常前綴 clipping 中位數（P95） | 0.244%（0.500%） | `<1%`，通過 |
| 無強極值負對照高度比中位數 | 1.198 倍 | 不低於 GLOBAL 10%，通過 |

這只證明在此合成構造下，全序列 min–max 會被刻意放入的遠端極值壓縮；它不是實資料普遍性證據，也不是 ViT 可辨識性、分數改善或 VUS 提升證據。

## DEV 輸入配對稽核與停止原因

在 lab2 的配對稽核僅讀取 `geo_pilot/out_full/scores/` 的 NPZ **檔名**、S7 DEV manifest，以及 S4_BENCH NPZ 中的 `id` 欄位；稽核當下沒有開啟 score NPZ 內容。稽核為：

- Score 檔名：511；全部 511 個 stem 都存在於 1,120 列 DEV manifest。
- 序列快取：589 個 NPZ、589 個唯一 ID；對上固定 score stem 者只有 167 條，全部屬 `TSB-AD-U`；344 條缺少配對序列。
- 重複序列 ID：0；score stem 缺 manifest：0。

由於預先計畫鎖定完整 511 條且禁止依可用性改挑方便子集，167 條不進主分析。故 DEV 幾何診斷未執行；本報告不填補其預登記門檻、不將 `DEV_GEOMETRY_FAIL` 或通過寫成結果，而以 **輸入阻擋／不可判定** 記錄。需先找到 344 條缺檔的合法來源，確認 ID、長度、hash、label 及來源組完全配對，再另行修訂計畫；不可直接沿用這輪門檻當確認性檢驗。

**既有檔案結構偵察揭露**：在本計畫凍結前，曾對一個 score NPZ 取出陣列以查看 key、shape、dtype；沒有列印、摘要或分析數值，也沒有把它用於本輪實驗。故本報告只主張本輪配對稽核未讀 score 陣列，不主張本工作階段從未載入 score NPZ。

## 資源、重現性與偏差揭露

- 正式合成計算及配對稽核在 `lab2`（hostname `USCC-Lab`，24 CPU cores）以單程序執行，`nice -n 15`，`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`。執行前 load average 約 1.32／1.46／1.54；另有一個非本使用者程序約用 1 CPU 核，未讀寫、訊號或干預該程序。本輪未用 GPU，未碰 EDB、CONFIRM 或封存資料，也沒有在遠端寫入程式或結果檔。
- 正式計算由 stdin 傳入 `run_prefix_scale.py`，Python 環境為 `/home/p76141495/geo_pilot/s8_vlm_processor_profile_20261211/venv/bin/python`。程式 SHA-256：`667c9a6334f54d58fe989750dc6b2ebb8bf11d98b0039adb2ea867806d55e3bb`；計畫 SHA-256：`509fd665eddc74aaba0a101befb94893f7de8f0a2f8207df86a78367adf26953`。完整合成輸出與配對稽核見 [`run_receipt.json`](run_receipt.json)。
- **範圍偏差揭露**：在確認「實驗只用 lab/lab2 CPU」限制前，曾於本機對同一純合成函式做過一次 smoke test。該次未讀 DEV 或任何實資料、結果不納入本報告證據；上表只採 lab2 的正式執行輸出。沒有以該本機結果選參數、重抽 seed 或改門檻。
- 本工作階段的工具目錄未提供可用 subagent 呼叫介面，因此沒有宣稱或執行委派。檢視時 HEAD 為 `be72f05`（Stage 11／#117），本輪沒有建立該 commit 或另作 commit/push；其他 Stage 11 目錄檔案及並行工作樹變更均保留未動。

## 後續

最值得保留的是「極端值污染全序列 y-scale」這個既有弱點診斷，不是 PREFIX-ROBUST 方法本身。下一步不是 encode，而是先解決 344 條缺少的資料配對；若無法在既有允許範圍內取回並核對，則停止此方向。即使未來完整 DEV 幾何稽核通過，也只可提出另案、新 cohort、重新預登記的 frozen encoder 對照，不可由本輪合成結果推論模型效益。
