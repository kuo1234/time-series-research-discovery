# S5-P5 第一階段報告

**規格基準：** `stage5/PREREG_S5_P5.md` v1.2（§3–§7、E1-A）。
**範圍：** RR 特徵、合成驗證、指定 C1 parity、模型／非學習臂介面與 P-REF 合成流程。未訓練模型；未計算模型表現指標；未存取外部資料。

## 結果摘要

- **[事實] RR 實作與合成測試通過。** 支援 R=400 參考池、距離合法性、float32 cosine 距離、RAW／PCW、40 維時間欄特徵、4 維序列脈絡、c=0 無效遮罩及訓練折組等權標準化。合成測試涵蓋 c=0/1/2、同值、零距離、cos>1、`td_lt3`、`rm_lt3`。
- **[事實] 模型臂及 P4 舊轉換介面合成 forward／shape 檢查通過。** EGR-old、RR-gate-only、RR-shuffle、EGR-RR、APP 均輸出 `[B,240]`；gate 與貢獻／entropy shape 正確，參數量已記錄於遠端 `results/synthetic_checks.json`。訓練未執行。
- **[事實] 非學習臂 shape 測試通過。** TD-k3、LBO-k3 的合成 grid 為 `[6,225]`；FUSE2 的點分數 shape 為 `[600]`；沒有模型參數或表現指標。
- **[事實] P-REF 僅以合成序列驗證。** 八個介入臂、三種 query 形狀、22 個參考槽、26 個 clean PCW-fit 視窗及 RAW／PCW k3、x30 合成 grid 介面均通過。未讀標籤、未做純度檢查、未 encode 真實序列。
- **[事實] lineage 排除只用 metadata 驗證。** 遠端 D-A metadata pool 從 523 條／391 組排除 12 條／10 組，剩 511 條／381 組；使用 `p5_training_lineage_exclusion_v1.csv`，SHA-256 `50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142`。排除按 group HMAC 精確比對；未讀訊號、標籤或分數。
- **[事實] C1 parity 通過。** 遠端 CPU 以既有 layer-12 cache、禁止 encoder 的權重 sentinel，重算 10 條序列的 RAW／PCW k3、x30，共 40 個 grid／9,000 個 patch 檢查；逐 patch 最大差 `0.00012219`（門檻 `0.002`），點分數最低 Spearman `0.9999931`（門檻 `.999`）。未讀 Label 欄、未做純度檢查、encoder 呼叫 0；容差未調整。
- **[事實] D-A RR GPU 時間估計完成。** NVIDIA GB10 slot 0；啟動時 `free -g` host available 為 118 GiB（門檻 20 GiB），CUDA `mem_get_info` free 約 10.05 GiB 僅供記錄；使用 0.08 process memory fraction、共享 slot lock、≤1 h timeout。兩條最長 pool 序列各 664 windows，RR pipeline 實測 CUDA event／wall time分別為 24.793／24.793 秒及 24.831／24.832 秒；PCW fit CPU 分別 3.546、4.178 秒。
- **[事實] 全 D-A pool 的時間投影（非模型效果指標）：** lineage 排除後 511 條／381 組、101,998 windows。按兩條樣本的中位 per-window RR pipeline wall time估計為 3,811.46 秒（63.52 分，約 1.059 h）；CUDA event 投影為 3,811.43 秒。PCW fit CPU 另估 1,973.30 秒（32.89 分）；若與 RR pipeline 串行相加，約 96.41 分。投影只涵蓋 token 到手後的 PCW fit／RR 計算，不含資料、影像渲染與 cache I/O；未實際重算全池。單一全池 RR projection 略超過 1 h，故本次只完成抽樣計時並停止。
- **[推論]** 目前只有實作與介面驗證，不能支持或否定 RR 的方法效果，也不構成 H5a/H5b/H5c 或 M 的證據。
- **[假說]** 無新增假說或性能主張。

### 合成模型參數量

| 臂 | 參數量 |
|---|---:|
| EGR-old | 531,238 |
| RR-gate-only | 534,054 |
| RR-shuffle | 536,808 |
| EGR-RR | 536,808 |
| APP | 515,201 |
| 非學習臂 | 0 |

## 驗證紀錄

- 本機：`py_compile`、`test_s5_p5_synthetic.py`（11 tests）、`git diff --check` 通過。
- 遠端 kuo：同一 11 tests 通過；`p5_synthetic_checks.py` 回報 `PASS_ALL_SYNTHETIC_CHECKS`；C1 parity 回報 `PASS_C1_RR_PARITY`。
- 遠端 metadata-only lineage pool audit：`PASS_METADATA_POOL_LINEAGE_FILTERED`；成本估計 JSON 記錄 lineage SHA-256 `50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142`。估計結果綁定此版本；若 S5_DATA 更新名單，後續以主模型 commit 所固定版本為準。
- GPU ledger 已記錄此次估時計算（`gpu_seconds=49.624`、`n_forward=0`、`status=ok`）。
- 禁止事項核對：沒有模型訓練、標籤讀取、性能指標計算、外部資料存取、真實 P-REF encoding；本次追加估計未 commit 或 push。

## 交付檔案

- `rr_features.py`：RR 特徵、PCW、parity grid、fold scaler、fail-closed lineage filter。
- `p5_models.py`：模型臂、P4 `OldTransformStore` 載入、RR-shuffle 與參數量／合成 forward 檢查。
- `p5_nonlearning.py`：TD-k3、LBO-k3、FUSE2 與 `lab.readout` 介面。
- `p5_pref.py`：合成 P-REF 渲染、clean PCW fit、token 介入及 metadata-only UCR 選取。
- `p5_data.py`：必須讀取 S5_DATA lineage 清單的 metadata-only D-A pool。
- `p5_parity.py`：C1 label-free parity runner；`p5_gpu_cost_estimate.py`、`run_gpu_cost_estimate.sh`：受共享 GPU 規則保護的成本估計 runner。
- `p5_synthetic_checks.py`、`test_s5_p5_synthetic.py`：合成整合檢查與單元測試。
- `results/synthetic_checks.json`、`results/rr_parity_c1/`、`results/rr_gpu_cost_estimate.json`：遠端合成檢查、C1 parity 收據及 D-A 時間估計。

## 下一步／停止條件

1. 本次抽樣時間估計完成後停止，未執行全池重算。
2. E1 commit 前不訓練、不計算模型表現指標；外部資料保持未觸碰。後續若 lineage 名單更新，以主模型 commit 版本為準。
