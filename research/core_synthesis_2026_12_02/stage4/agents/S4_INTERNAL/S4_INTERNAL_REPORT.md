# S4_INTERNAL：凍結 ViT 內部訊號的時序異常偵測 pilot

## 結論摘要

- **【事實】主訊號未通過預登記擴大判準。**40 條 DEV-A pilot 上，跨層軌跡曲率相對 `RAW_k3` 的平均組級 VUS-PR 差為 **−0.359**（組級 paired-bootstrap 95% CI **[−0.460, −0.253]**），方向與預期相反，遠未達 `+0.02` 門檻。預登記決策是**不擴大到剩餘 DEV-A**。
- **【事實】兩個候選訊號也低於 `RAW_k3`。**attention entropy 差為 −0.334（95% CI [−0.432, −0.235]）；high-norm 差為 −0.492（95% CI [−0.588, −0.390]）。
- **【事實】toy 的 repeat5 沒有崩潰。**三來源的 repeat5−single 主訊號 VUS-PR 差皆為正，平均 **+0.100**；符合預登記機制預期，但不代表真實資料有偵測增益。
- **【推論／Stage 5 建議】**不值得把這三個未訓練的 scalar rank 訊號直接投入主模型或再擴大資料評估。Stage 5 若本來就抽取中間層特徵，可將它們列為低優先級、可移除的 feature ablation；本 pilot 不證明可訓練方法無法學到有用的內部訊號。
- **【事實】資源**：共完成 **11,017 forwards / 25,000**；pilot 9,541、toy 1,476。pilot 沿用已完成的遠端輸出，toy 用 GPU；未使用 DEV-B、INCART、MCM 或 Stage 1 CONFIRM。

## 問題、訊號與評估契約

**【事實】**固定 backbone 是 OpenCLIP ViT-B-16-plus-240（LAION-400M e31，權重 SHA 前綴 `8fb26589`），凍結推論。使用 lab 共用 `Own` 前處理、240×240 灰階折線圖、窗長 240／stride 60；每個 window 一次 encoder forward，取 layer 4/8/12 residual-stream patch states（經共享 `ln_post`）。

預登記主訊號為同一 patch 的跨層軌跡曲率：先將三層 patch embedding 各自 L2 normalize，令 `d1=z8−z4`、`d2=z12−z8`，raw 值為 `1−cos(d1,d2)`；再以同序列最多 400 個均勻抽樣參照窗，在相同 patch 座標做 leave-one-out empirical mid-rank，轉成雙尾異常分數。此設計**使用同序列其他 windows 校準典型值，但不搜尋相似 patch、不做 kNN**。

另依預登記測試 layer-12 patch-to-patch attention entropy，以及 layer-12 patch 高範數上尾 rank。三訊號共用 i96 P-only `15×15 → 240 點` readout、逐點覆蓋平均；指標為 lab 的 TSB-AD VUS-PR（`sw=100`）及 AUC-PR。40 條依凍結 seed `202712070401` 分層抽樣：MULTI 27、UCR 10、NONUCR 3，每組一條；實際結果與樣本名單逐列相符，40 組唯一。樣本 SHA-256：`be6b7581a97e36360fc6ab14f3edc2d6f5d5a4c0a1e06b1c88fc9e8a552fece2`。

所有差值以資料組為單位、10,000 次 paired bootstrap、percentile 95% CI。主要擴大條件原訂為全體主訊號−`RAW_k3` 平均至少 +0.02 且 CI 下界 >0；結果明確不符合。

## 文獻先例與新穎性界線

**【事實】**一般「ViT 中間層／attention／層間變化可作 OOD 或 anomaly signal」已有先例：

- **BLOOD**（Jelenić et al., ICLR 2024）直接以 Transformer 層間轉換平滑度作 OOD 訊號，主要是 NLP。
- **Mysteries of the Deep**（NeurIPS 2025）使用 frozen vision/VLM 中間層做 OOD，並以 ID 分數 entropy 選擇／融合層。
- **X-Mahalanobis**（NeurIPS 2025）融合預訓練 Transformer 的多層表示，以 Mahalanobis 分數做 OOD；論文摘要列出 zero-shot 與 fine-tuning 設定，但摘要未釐清 zero-shot 分布估計所需資料。
- **AttEntropy**（BMVC 2024）使用 segmentation Transformer 的 patch-wise attention entropy；Cultrera et al.（ICCVW 2023）則訓練 autoencoder 重建 ViT attention heatmap 作 OOD。
- 影像異常方向另有 frozen-ViT teacher/student feature-transfer、ADTR／DADF 等需額外正常資料訓練的方法。**DVT-AD**（Wong et al., ICASSP 2026）的 Crossref 書目與題名確認其為 simple self-distillation 視覺 UAD；本次未取得全文，不推斷其更細的內部機制。
- **ViT4TS** 已是直接 TSAD 先例：折線圖、frozen CLIP 最後層 patch tokens、同序列跨窗 cross-patch matching，再回投成點分數；與本實驗的「單窗內部 scalar 訊號先打分、同序列典型值校準」不同。

**【推論】**不能主張首次使用 ViT 中間層、attention、或 layerwise change。較窄的差異是 frozen OpenCLIP 對時序線圖做同 patch 跨層軌跡曲率，再用同序列同座標 empirical rank 校準；本次未確認完全相同的 TSAD 配置。即使未訓練訊號有正面結果，也只能支持具體組合差異，不足以宣稱一般性的 layerwise novelty。來源及細節見 [`LITERATURE_NOTES.md`](LITERATURE_NOTES.md)。

## Pilot 結果

### 平均 VUS-PR 與候選訊號

| 方法／訊號 | 40 條平均 VUS-PR | 相對 RAW_k3 組級平均差 | 95% CI |
|---|---:|---:|---:|
| RAW_k3 | 0.682 | — | — |
| RAW_x30 | 0.691 | — | — |
| PCW_k3 | 0.684 | — | — |
| 主訊號：trajectory | 0.322 | **−0.359** | **[−0.460, −0.253]** |
| attention entropy | 0.348 | −0.334 | [−0.432, −0.235] |
| high-norm patch | 0.190 | −0.492 | [−0.588, −0.390] |

平均 VUS-PR 為逐序列平均；因抽樣每組一條，與組平均相同。差值 CI 為預登記的組級 paired bootstrap。AUC-PR 候選訊號平均（描述性）：trajectory 0.135、attention entropy 0.162、high norm 0.052；這裡沒有列 RAW 基線 AUC-PR 對比，避免臆造缺失的對照欄位。

### 預登記對比與分層差值

| 對比（前者−後者） | 組數 | 平均 VUS-PR 差 | 組級 bootstrap 95% CI |
|---|---:|---:|---:|
| 全體 trajectory − RAW_k3（主要） | 40 | **−0.359** | **[−0.460, −0.253]** |
| MULTI trajectory − RAW_x30 | 27 | −0.420 | [−0.533, −0.308] |
| UCR trajectory − PCW_k3 | 10 | −0.609 | [−0.770, −0.433] |
| MULTI trajectory − RAW_k3 | 27 | −0.381 | [−0.485, −0.276] |
| UCR trajectory − RAW_k3 | 10 | −0.366 | [−0.562, −0.167] |
| NONUCR trajectory − RAW_k3 | 3 | −0.143 | [−0.602, +0.643] |

NONUCR 僅 3 組，區間很寬；不據此做族群勝負結論。

### VUS-PR 平均名次

名次 pool 固定為 `{trajectory, RAW_k3, RAW_x30, PCW_k3}`，每條序列內 VUS-PR 越高名次越好（名次 1 最好），再以組級 bootstrap：

| 方法 | 平均組級名次 | 95% CI |
|---|---:|---:|
| trajectory | 3.725 | [3.500, 3.925] |
| RAW_x30 | 1.850 | [1.575, 2.125] |

配對名次差 trajectory−RAW_x30 = **+1.875**（95% CI **[+1.550, +2.175]**）；較高代表 trajectory 名次較差。

## Toy：none／single／repeat5

**【事實】**照 `e21a_toy.py` 使用同三個正常來源、相同前綴、pattern seed、60 點平滑噪音（3 SD）及注入位置；每個來源均跑 none、single、repeat5。none 無正標註，因此 VUS-PR 不定義；single/repeat5 結果如下：

| 來源 | single trajectory VUS-PR | repeat5 trajectory VUS-PR | repeat5−single |
|---|---:|---:|---:|
| 253_SVDB_id_17_Medical | 0.918 | 0.998 | +0.080 |
| 237_SVDB_id_1_Medical | 0.290 | 0.463 | +0.172 |
| 172_MITDB_id_3_Medical | 0.951 | 0.998 | +0.047 |
| **平均** | — | — | **+0.100** |

三來源皆高於預登記的 −0.05 容忍線，故 repeat5 機制檢查通過。**【限制】**toy 是受控注入診斷，不是對真實異常偵測效能的獨立證據。

## 執行、部分輸出與 forward 帳

**【事實】**重新查核時遠端其實已有完成的 pilot：`pilot_results.jsonl` 共 40 列，`full_pilot.log` 顯示 `pilot rows=40 pending=39`；首列沿用先前 smoke 已完成結果，其餘 39 列已完成。pilot 結果逐列匹配凍結名單，故直接沿用、不重跑。pilot 用 CPU、`nice -n 10`；40 筆 ledger 共 9,541 forwards。

Toy 先有一次 preflight 失敗：因前置 import `lab.py` 時尚未設定遠端 `S4LAB_CACHE`，誤沿用本機暫存路徑；encoder 尚未執行，**0 forwards**。清除確認屬本代理的殘留 slot4 lock、修正環境變數順序後，以 `nohup setsid` 在背景重啟，另以 detached monitor 記錄狀態。啟動時 GPU 無計算程序、host available memory 117 GiB；取得 `gpu_slot4.lock`，CUDA preflight 為 NVIDIA GB10，encoder `S4LAB_DEVICE=cuda`，每程序顯存比例上限 0.08。9 個 toy variants 成功，共 1,476 forwards，exit status 0，完成後釋放鎖。

**Ledger 欄位更正：**成功 toy 所用的歷史 `run_internal.py` 將 ledger 的 `device` 寫死為 `cpu`、`gpu_seconds` 寫死為 0，因此 9 筆原始 toy ledger 的這兩欄不代表實際裝置或 GPU 計時。CUDA 使用由 `S4LAB_DEVICE=cuda`、CUDA preflight、共用 `lab.py` 將 encoder 建於該 device，以及 slot4 owner/釋放紀錄交叉確認。未量得可信 GPU-seconds，故不報 GPU 秒數；已在共享 ledger 另追加一筆 **0-forward metadata correction**，沒有改寫原始 run rows。`run_internal_executed.py` 保留成功 toy 的原始程式；交付的 `run_internal.py` 修正未來的裝置與計時記錄。

| 項目 | forwards |
|---|---:|
| Pilot（含沿用 smoke；不重複計算） | 9,541 |
| Toy（3 來源 × 3 variants） | 1,476 |
| 失敗 preflight | 0 |
| **合計** | **11,017 / 25,000** |

ledger 中 49 筆實驗執行（40 pilot + 9 toy）共 11,017 forwards；另有 1 筆零 forward metadata correction。所有逐視窗 arrays 留在 `~/core2612/S4_INTERNAL/out/`，本地交付逐序列結果、toy、摘要、遠端 ledger 篩選副本與執行記錄。

## 判定

- **【事實】**主訊號擴大門檻未過；其 95% CI 全在 0 以下。兩個預登記候選亦未優於 RAW_k3。按預登記決策停止於 40 條 pilot。
- **【推論】**在本次 OpenCLIP／線圖／同序列 rank-calibration 設定下，凍結 ViT 的簡單內部軌跡曲率、attention entropy 與高範數訊號，沒有帶來可用的真實 TSAD 增量；repeat5 toy 通過不能抵銷此負面 pilot 結果。
- **【Stage 5 建議】**不建議獨立投入更多 encoder forwards、擴大全 DEV-A 或將這些 scalar 直接接入主模型。若 Stage 5 的可訓練方法自然產生中間層表示，可做一次低優先級、嚴格配對且可移除的 feature ablation；須以訓練模型本身的驗證判定，不能把本 pilot 當作正向先驗。

## 產物

- [`PREREGISTRATION.md`](PREREGISTRATION.md)：凍結方法、對比與判準
- [`pilot_sample.csv`](pilot_sample.csv)、[`pilot_selection_manifest.json`](pilot_selection_manifest.json)：抽樣清單與 hash
- [`pilot_results.csv`](pilot_results.csv)、[`pilot_results.jsonl`](pilot_results.jsonl)：逐序列 pilot 分數
- [`toy_results.csv`](toy_results.csv)、[`toy_results.jsonl`](toy_results.jsonl)：toy 分數
- [`pilot_summary.json`](pilot_summary.json)、[`pilot_summary.contrasts.csv`](pilot_summary.contrasts.csv)：CI、名次、forward 摘要
- [`execution_metadata.json`](execution_metadata.json)、[`logs/`](logs/)：執行與 ledger 欄位更正證據
- [`LITERATURE_NOTES.md`](LITERATURE_NOTES.md)：先例與來源

本工作未 commit／push。
