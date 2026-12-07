# S4_TRANS：token-space transition surprise — 結果與停止報告

**日期：2026-12-07**  
**結論：未啟動 289 列 DEV-A 全量。** 新增的運算資源 screen 於 **2026-12-07T13:01:55Z** 評估，結果未通過：toy 條件通過，但三列 pilot 唯一 MULTI 組的 `TS_RAW_K20 − RAW_X30` VUS-PR 為 **−0.209528**。因此依追加門檻停止。這不是全 DEV-A 的正式負結果；全量主要對比及其 10,000 次組級 bootstrap CI 均未計算。

## 決策與揭示時間

- 【事實】原方法、全 DEV-A 主要對比及 DEV-B 判準先於 toy 與 DEV-A 新分數凍結，見 [`preregistration.md`](preregistration.md)。
- 【事實】因遠端 CPU 滿載，於 **2026-12-07T12:39:09Z** 追加全量執行的資源 screen；當時尚未查看指定環境、合規 CPU 配置之 `pilot_cpu3` 指標。追加條件為：pilot 的 MULTI 組級 `TS_RAW_K20 − RAW_X30` 點估計嚴格大於 0，且 repeat5 toy 至少 2/3 個來源的 `TS_RAW_K20` 比 `PCW_K3` 高至少 0.10 VUS-PR。
- 【事實】toy 結果在新增 screen 前已看過；故 +0.10 是後加的 screen 操作門檻，不是 toy 執行前預登記的效應量。先前錯誤 interpreter 的三列輸出位於遠端舊路徑 `out/series_metrics.csv`，曾被查看但已排除；另一次指定 venv、1 主執行緒＋3 workers 的輸出位於 `out/pilot_venv/`，因超過 CPU 配額而排除且未查看指標。只使用合規的 `out/pilot_cpu3/`。
- 【事實】screen 評估後，預登記只補充被排除試跑的路徑與揭示紀錄，門檻與數值未變；`resource_gate.json` 同時保存評估當時的預登記 SHA 與補註後的最終 SHA。
- 【事實】沿用既有三列 pilot 名單：每層取 DEV-A 清單首列，非隨機抽樣；MULTI 僅一組。因此 pilot 效果是單組描述性 screen，不能作推論。
- 【推論】此 screen 的負結果表示目前不值得在 CPU 滿載時投入 289 列全量計算，也不支持直接進 DEV-B；它不能證明整體 DEV-A 的平均效果為負。

## 方法與計算限制

- 【事實】使用 ViT4TS 固定 layer-12 cache、240 點視窗、stride 60；前文檢索以每窗 patch-token 平均向量的 cosine 排序，RAW／PCW 各自在自己的空間取近鄰。對近鄰前文的後繼窗計算 OEWK patch 距離，再以第 3 小距離及原 `lab.readout` 評分；context 缺失或候選不足時 fallback 至 RAW-x30。
- 【事實】只直接讀取既有 `L12` cache，cache miss／格式錯誤會跳過；runner 不呼叫 encoder。toy 與合規 pilot 的 `n_forward=0`、GPU 秒數為 0，未訓練、未讀 DEV-B 標籤。
- 【事實】合規 pilot 使用指定 venv、CPU、`nice -n 10`；主程序 1 thread、2 個指標 workers（各 1 thread），配置上限共 3 CPU threads。遠端逐窗 NPZ 留在 `~/core2612/S4_TRANS/out/`。
- 【事實】pilot 使用環境：NumPy 1.26.4、pandas 2.3.3、PyTorch 2.13.0+cu130、SciPy 1.16.3、scikit-learn 1.7.2。

## 結果

### E20 RAW-x30 parity（pilot 三列）

| 指標 | 比較列數 | 最大絕對差 | 平手數（atol 1e-12） |
|---|---:|---:|---:|
| VUS-PR | 3 | 1.11×10⁻¹⁶ | 3/3 |
| AUC-PR | 3 | 2.78×10⁻⁶ | 2/3 |

【事實】RAW-x30 VUS-PR 與 E20 三列完全一致至數值精度，支持 pilot 評分路徑 parity。

### repeat5 toy

| 來源 | PCW-k3 VUS-PR | TS(raw,K=20) VUS-PR | 差值 |
|---|---:|---:|---:|
| 253-SVDB-17 | 0.693887 | 0.992272 | +0.298385 |
| 237-SVDB-1 | 0.090047 | 0.951482 | +0.861435 |
| 172-MITDB-3 | 0.299048 | 0.481122 | +0.182074 |

【事實】3/3 來源的差值皆超過新增 screen 的 +0.10 門檻。repeat5 的 PCW-RR 相較 single 亦同向上升：0.7960→0.8387、0.9241→0.9610、0.7223→0.8554，與 E21-A1 toy 記錄一致。  
【推論】這支持「重複異常可能使 PCW-k3 遮蔽、轉移分數可在合成例中緩解」的機制假說；但對 RAW-x30 的表現並不一致：三來源 `TS_RAW_K20 − RAW_X30` 約為 −0.0074、+0.1214、−0.5184。toy 不足以證明真實資料的整體優勢。

### 三列 DEV-A pilot

| 分層／序列 | RAW-x30 VUS-PR | TS(raw,K=20) VUS-PR | 差值 |
|---|---:|---:|---:|
| MULTI：169-Daphnet-1 | 0.370759 | 0.161232 | **−0.209528** |
| UCR：140-MSL-1 | 0.951261 | 0.951261 | 0.000000 |
| NONUCR：145-MSL-6 | 0.788173 | 0.775994 | −0.012179 |

【事實】三列皆成功評分、無 cache miss；MULTI 只有一個組，主要 pilot 點估計為 −0.209528，未達嚴格大於 0 的 screen 條件。toy 條件通過，但兩項必須同時成立，因此最終為 **`STOP_BEFORE_FULL_DEV_A`**。

## 對研究假說與 DEV-B 的意義

- 【推論】目前證據是混合的：repeat5 toy 相對 PCW-k3 有一致改善，但 toy 相對 RAW-x30 不一致；現有唯一 MULTI pilot 組也呈明顯負差。這足以依資源規則停止全量，不足以推斷 289 列 DEV-A 的組級平均效果。
- 【假說】若異常主要表現為「相似前文之後出現不符合歷史轉移的視窗」，token-space transition surprise 仍可能補足非條件視窗稀有度；本次 pilot／toy 不能判定此假說在真實資料整體成立。
- 【事實】原先唯一主要判準仍是全 DEV-A MULTI 的 `TS_RAW_K20 − RAW_x30` 點估計至少 +0.015，且 95% paired group-bootstrap CI 下界 >0。因全量未執行，該點估計與 CI **未估計**。
- 【結論】依新增運算 screen，**目前不進 DEV-B**；這是資源停止決策，不是原全量統計判準的正式否決。沒有 DEV-B 標籤或確認性結果。

## 文獻定位

【事實】轉移式異常偵測已有直接概念先例：Series2Graph 以有向子序列轉移圖偵測異常，並處理 recurring anomalies；analog forecasting 已有以相似前態的後繼估計未來的先例。DAMP 處理重複異常被 Matrix Profile 遮蔽的 twin-freak 問題；NormA、SAND 以正常子序列模型／原型作參照；NCAD 屬 contextual anomaly detection 家族。故本研究不主張「轉移異常」原理新穎；較窄的實作差異是凍結 ViT4TS layer-12 幾何、前文近鄰檢索、後繼 OEWK 距離與 lab readout。

參考文獻與 DOI 見 [`preregistration.md`](preregistration.md)。

## 可重現產物

- 預登記：[`preregistration.md`](preregistration.md)
- runner／toy／分析器：`s4_trans_run.py`、`s4_trans_toy.py`、`s4_trans_analyze.py`
- DEV-A pilot 名單與 E20 parity baseline：`pilot_list.csv`、`e20_baseline.csv`
- toy：[`out/toy_final/toy.csv`](out/toy_final/toy.csv)、`toy_summary.json`
- 合規 pilot：[`out/pilot_cpu3/series_metrics.csv`](out/pilot_cpu3/series_metrics.csv)、`run_summary.json`、`resource_gate.json`、`sha256_manifest.csv`
- 遠端逐窗陣列與逐序列 JSON：`~/core2612/S4_TRANS/out/toy_final/`、`~/core2612/S4_TRANS/out/pilot_cpu3/`

未啟動 289 列 DEV-A runner，故沒有 289 列全量 metrics、組級 bootstrap 結果或全量逐窗分數。遠端舊路徑 `out/series_metrics.csv` 是已排除的三列錯誤 interpreter pilot，並非全量結果。
