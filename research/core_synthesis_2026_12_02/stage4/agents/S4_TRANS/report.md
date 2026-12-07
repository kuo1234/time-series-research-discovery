# S4_TRANS：token-space transition surprise — 結果與停止報告

**日期：2026-12-07**  
**結論：未啟動 289 列 DEV-A 全量。** 更正後 40 列 pilot 完整通過資料檢查，但 MULTI 的 `TS_RAW_K20 − RAW_X30` 組級點估計為 **−0.031616**，未達嚴格 `>0` 的資源 screen；依更正後預登記停止。此為 pilot 篩選負結果，不是全 DEV-A 的正式負結論。

## 決策與揭示時間

- 【事實】原方法、全 DEV-A 主要對比及 DEV-B 判準先於 toy 與 DEV-A 新分數凍結，見 [`preregistration.md`](preregistration.md)。
- 【事實】主模型於 **2026-12-07T13:10:56Z** 更正三列 screen，因其 MULTI `n=1` 組不足以作資源去留依據；完整曝光紀錄、新門檻與 40 列抽樣方式見 [`preregistration.md`](preregistration.md)。
- 【事實】toy 與三列 pilot 數字均已曝光；錯誤 interpreter 的舊輸出曾被看過並排除，指定 venv 但超過 CPU 上限的另一輪 pilot 指標未查看且排除。
- 【事實】40 列清單於 13:14Z、在查看新指標前固定；新增門檻只使用這次合規的 40 列 pilot。
- 【事實】40 列 pilot 完成於 13:51:58Z；slot5 在完成後已釋放。摘要、逐列結果與輸出雜湊保存在 `out/pilot40_cuda_slot5/`。
- 【推論】三列 screen 只能描述那一組，不代表 25 組 pilot 或 289 列整體；本報告的停止決策依更正後 25 組結果。

## 方法與計算限制

- 【事實】使用 ViT4TS 固定 layer-12 cache、240 點視窗、stride 60；前文檢索以每窗 patch-token 平均向量的 cosine 排序，RAW／PCW 各自在自己的空間取近鄰。對近鄰前文的後繼窗計算 OEWK patch 距離，再以第 3 小距離及原 `lab.readout` 評分；context 缺失或候選不足時 fallback 至 RAW-x30。
- 【事實】只直接讀取既有 `L12` cache，cache miss／格式錯誤會跳過；runner 不呼叫 encoder。toy、CPU 三列 pilot 及 40 列 pilot 的 `n_forward=0`；未訓練、未讀 DEV-B 標籤。
- 【事實】40 列 pilot 使用指定 venv、GPU slot5、`nice -n 10`；啟動前 GPU 計算程序 5 (<6)、`free -g` available 77 GB，slot5 無鎖。配置為主程序 1 thread＋2 個單 thread 指標 workers（CPU 上限 3）；累計 GPU 計算 1,139.43 秒，run 完成後 lock 已釋放，未超過一小時。逐窗 NPZ 留在 `~/core2612/S4_TRANS/out/`。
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

【事實】3/3 來源的差值皆超過「已被更正取代」之舊 screen 的 +0.10 門檻。repeat5 的 PCW-RR 相較 single 亦同向上升：0.7960→0.8387、0.9241→0.9610、0.7223→0.8554，與 E21-A1 toy 記錄一致。此 toy 條件不屬目前 40 列 pilot 去留門檻。  
【推論】這支持「重複異常可能使 PCW-k3 遮蔽、轉移分數可在合成例中緩解」的機制假說；但對 RAW-x30 的表現並不一致：三來源 `TS_RAW_K20 − RAW_X30` 約為 −0.0074、+0.1214、−0.5184。toy 不足以證明真實資料的整體優勢。

### 歷史三列 DEV-A pilot（門檻已由主模型取代）

| 分層／序列 | RAW-x30 VUS-PR | TS(raw,K=20) VUS-PR | 差值 |
|---|---:|---:|---:|
| MULTI：169-Daphnet-1 | 0.370759 | 0.161232 | **−0.209528** |
| UCR：140-MSL-1 | 0.951261 | 0.951261 | 0.000000 |
| NONUCR：145-MSL-6 | 0.788173 | 0.775994 | −0.012179 |

【事實】三列皆成功評分、無 cache miss；當時單組 MULTI 點估計為 −0.209528。這是歷史結果，不再決定是否跑全量。

### 更正後 40 列 DEV-A pilot（唯一資源 screen）

| 對比／描述臂 | 組級點估計（VUS-PR） | 列數／組數 | 正／負組 |
|---|---:|---:|---:|
| **MULTI：TS(raw,K=20) − RAW-x30** | **−0.031616** | 25／25 | 4／9（另 12 組為 0） |
| UCR：TS(raw,K=20) − PCW-k3 | −0.383605 | 10／10 | 2／8 |
| 全體：TS(raw,K=20) − RAW-k3 | +0.002622 | 40／40 | 21／19 |

【事實】40/40 列 status=`ok`、40 個唯一 group、無 cache miss；樣本中已曝光的 140-MSL-1 保留並標記。共 9,480 個 query windows；fallback 數為 TS-RAW-K20 449、TS-PCW-K20 449、TS-RAW-K5 213、TS-PCW-K5 213。E20 parity：RAW-x30 VUS-PR 最大絕對差 3.05×10⁻⁶（35/40 在 1e-12 內相同）；AUC-PR 最大差 3.13×10⁻⁶。  
【事實】rank-fusion 臂 `RANKAVG_TS_RAW_K20_RAW_X30` 的組平均 VUS-PR：全體 0.636558、MULTI 0.742822、UCR 0.373272、NONUCR 0.631807。UCR／全體對比與 fusion 都是描述性次要結果，不參與去留門檻。  
【事實】主要 pilot estimate −0.031616 不大於 0，故新資源 screen **未通過**；沒有計算 pilot CI，也不啟動 289 列全量。

## 對研究假說與 DEV-B 的意義

- 【推論】toy 證據混合：repeat5 相對 PCW-k3 一致改善，但相對 RAW-x30 不一致；40 列 pilot 的 MULTI 組級點估計為負，依預先更正的資源規則停止，但仍不足以推斷 289 列整體效果。
- 【假說】若異常主要表現為「相似前文之後出現不符合歷史轉移的視窗」，token-space transition surprise 仍可能補足非條件視窗稀有度；本次 pilot／toy 不能判定此假說在真實資料整體成立。
- 【事實】原全量主要判準仍為 MULTI 組級 `TS_RAW_K20 − RAW_X30 ≥ +0.015` 且 95% paired group-bootstrap CI 下界 >0。40 列 screen 未通過，故全量估計、CI 均未計算。
- 【結論】依更正後資源 screen，不投入 289 列全量，也不進 DEV-B；這不是對完整 DEV-A 效果的正式統計否決，未讀 DEV-B 標籤。

## 文獻定位

【事實】轉移式異常偵測已有直接概念先例：Series2Graph 以有向子序列轉移圖偵測異常，並處理 recurring anomalies；analog forecasting 已有以相似前態的後繼估計未來的先例。DAMP 處理重複異常被 Matrix Profile 遮蔽的 twin-freak 問題；NormA、SAND 以正常子序列模型／原型作參照；NCAD 屬 contextual anomaly detection 家族。故本研究不主張「轉移異常」原理新穎；較窄的實作差異是凍結 ViT4TS layer-12 幾何、前文近鄰檢索、後繼 OEWK 距離與 lab readout。

參考文獻與 DOI 見 [`preregistration.md`](preregistration.md)。

## 可重現產物

- 預登記：[`preregistration.md`](preregistration.md)
- runner／toy／分析器／pilot sampler：`s4_trans_run.py`、`s4_trans_toy.py`、`s4_trans_analyze.py`、`s4_trans_sample_pilot.py`、`s4_trans_pilot_analyze.py`
- DEV-A pilot 名單與 E20 parity baseline：`pilot_list.csv`、`e20_baseline.csv`
- 更正後 pilot 樣本與抽樣記錄：`pilot40_list.csv`、`pilot40_sampling.json`
- toy：[`out/toy_final/toy.csv`](out/toy_final/toy.csv)、`toy_summary.json`
- 歷史三列 pilot：`out/pilot_cpu3/series_metrics.csv`、`out/pilot_cpu3/resource_gate_3row_superseded.json`
- 更正後 pilot：`out/pilot40_cuda_slot5/series_metrics.csv`、`run_summary.json`、`pilot40_analysis.json`、`sha256_manifest.csv`
- 遠端逐窗陣列與逐序列 JSON：`~/core2612/S4_TRANS/out/toy_final/`、`~/core2612/S4_TRANS/out/pilot40_cuda_slot5/`；歷史三列 pilot 保存在 `out/pilot_cpu3/`

未啟動 289 列 runner，因此沒有全量 metrics、組級 bootstrap 或全量逐窗分數。遠端舊路徑 `out/series_metrics.csv` 是已排除的三列錯誤 interpreter pilot，並非全量結果。
