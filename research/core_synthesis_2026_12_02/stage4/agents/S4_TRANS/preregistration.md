# S4_TRANS 預登記：token-space transition surprise

**狀態：方法、主要分析與主判準先於 S4_TRANS toy 與 DEV-A 新分數凍結；另於 2026-12-07T12:39:09Z 追加下方計算資源門檻。** 該追加門檻在有效 venv pilot 指標揭示前寫入；toy 結果已看過，先前一輪錯誤 interpreter 的 pilot 也曾被查看，但已判作無效且不納入判斷。遠端工作目錄為 `~/core2612/S4_TRANS/`；資料僅限 DEV-A 的 `e20_list.csv`，不讀 DEV-B 標籤、不 encode、不訓練、不換 backbone。

## 假說與文獻定位

現有 OEWK／PCW／x30 主要估計單一視窗在序列中的非條件稀有度。若相似前文通常不接續目前視窗，則以相似前文所接續的視窗作條件參考，應讓「重複但出現在不合預期脈絡」的異常仍有高分。這是待檢驗假說，不預設為真。

Series2Graph（Boniol & Palpanas, PVLDB 2020）已將子序列嵌入為圖，使用有向循環圖中的子序列群間轉移做異常偵測，並明確處理 recurring anomalies；因此「用轉移而非只看單一子序列稀有度」有直接概念先例，本研究不主張此原理新穎。DAMP（Lu et al., *Data Mining and Knowledge Discovery*, 2023）指出 Matrix Profile 的 twin-freak 問題，透過 left-discord 首次出現規則處理重複異常；它不是以前文近鄰的後繼距離作條件預測。NormA（Boniol et al., VLDB Journal 2021）與 SAND（Boniol et al., PVLDB 2021）以正常行為子序列模型／原型作參照；不等同於本實驗的固定長度 token-space 前文檢索與後繼打分。Analog forecasting 的近鄰類比預測（Lorenz, 1969）已有「近鄰狀態的後繼用來估計未來」的基本先例；forecast-residual/conditional anomaly detection 亦是既有方法家族。較窄的實作差異是凍結 ViT4TS layer-12 patch-token 幾何、OEWK 跨位置距離及 lab readout，不據此宣稱新偵測原理。

參考：
- Boniol & Palpanas, “Series2Graph: Graph-based Subsequence Anomaly Detection in Time Series,” PVLDB 13(11), 1821–1834 (2020), https://doi.org/10.14778/3407790.3407792
- Lu et al., “DAMP: accurate time series anomaly detection on trillions of datapoints and ultra-fast arriving data streams,” *The VLDB Journal* 37, 627–669 (2023), https://doi.org/10.1007/s10618-022-00911-7
- Boniol et al., “Unsupervised and Scalable Subsequence Anomaly Detection in Large Data Series,” *The VLDB Journal* 30, 909–931 (2021), https://doi.org/10.1007/s00778-021-00655-8
- Boniol et al., “SAND: Streaming Subsequence Anomaly Detection,” PVLDB 14(12), 2867–2870 (2021), https://doi.org/10.14778/3467861.3467863
- Lorenz, “Atmospheric predictability as revealed by naturally occurring analogues,” *Journal of the Atmospheric Sciences* 26(4), 636–646 (1969), https://doi.org/10.1175/1520-0469(1969)26%3C636:APARBN%3E2.0.CO;2
- Carmona et al., “Neural Contextual Anomaly Detection for Time Series,” IJCAI 2022, 2843–2851, https://doi.org/10.24963/ijcai.2022/394

## 凍結方法

1. 使用原 lab 設定：Own、240 點視窗、stride 60、layer-12 patch token、`lab.readout`、mini-lab VUS-PR (`sw=100`)、均勻取至多 400 個參考視窗。只讀既有 token cache；cache miss 跳過、記錄，絕不 forward。
2. 對起點 `t` 的視窗 `w_t`，context 是起點恰為 `t−240` 的視窗；不存在則不造值。從 lab 的均勻參考視窗中，保留具有恰好 `+240` 後繼窗的候選前文 `r`。上下文相似度固定為「每窗 225 個 patch token 的向量平均，再取 cosine similarity」。RAW 與 PCW 各自在自己的 token 空間檢索前文；PCW 固定用現有 `pw(tokens, .1)`。
3. 為防同一轉移自我匹配，候選前文 `r` 及其後繼 `s(r)` 均不得與 query `w_t` 或 context `c(w_t)` 時間重疊（視窗相隔 `<240` 即重疊）。此排除比只排除 `r` 更保守，作為方法定義固定，不依結果更改。
4. 近鄰數 `K∈{5,20}` 固定。依 context cosine 排序取前 K 個候選，分數是 query 的每個 patch 對 K 個 successor 視窗做 OEWK 距離（對各 successor 225 個 patch 取最小 cosine 距離，再取 K 個視窗距離中的第 3 小），然後走同一 `lab.readout`。不因 K 不足而縮小 K。
5. 開頭無 context、或符合排除條件的候選少於 K 時，該窗以同一 RAW `x30` 的 patch-grid 分數 fallback，並在逐窗陣列及逐序列 CSV 標記原因；不填 0、不默默丟窗。RAW/PCW TS 均使用此規則。
6. 一併計算 RAW/PCW TS-K5、TS-K20，以及 RAW/PCW `k3`、RAW `x30` anchor。合併臂固定為逐序列 point score 的百分位 rank 平均：`(rank(TS_RAW_K20)+rank(RAW_x30))/2`，不調權重。

## 評估與事前判準

- 清單：遠端 `S4_MAIN/lab_remote/code/e20_list.csv`，DEV-A 289 條／222 組；保留清單分層 UCR／MULTI／NONUCR。組為 bootstrap 單位，對每組先平均其序列 VUS-PR 差，再做 10,000 次 paired group bootstrap；seed `202712070401`。整體及三分層都報告。
- **唯一主要對比**：MULTI 組 `TS_RAW_K20 − RAW_x30`。最小有意義增量 `δ_min=+0.015` VUS-PR。只有點估計 `≥+0.015` 且 95% paired group-bootstrap CI 下界 `>0`，才判為值得進 DEV-B；否則不進。DEV-A 正結果只作開發證據，不是確認。
- 次要（不得替代主要判準）：UCR `TS_RAW_K20 − PCW_k3`；全體 `TS_RAW_K20 − RAW_k3`。另報 NONUCR 及各臂原始 VUS-PR。
- toy 機制對照先於 DEV-A 新結果：複製 E21-A1 三個來源、none/single/repeat5、相同 source/seed。只檢查 TS 在 repeat5 的表現是否較 PCW-k3 不易崩潰；toy 僅是機制診斷，不可取代 DEV-A 判決。

任何 cache miss、無有效分數或資料完整性問題均顯式記錄；不讀 DEV-B 標籤，不依中途 DEV-A 效能改方法定義、選 K 或更動全樣本主要判準。下列新增條款只作明示的計算資源停止門檻。

## 追加計算資源門檻（2026-12-07T12:39:09Z）

這是因遠端 CPU 已滿載而追加的「是否值得花資源跑全量」screen，不改寫上方已凍結的全 DEV-A 主要判準，也不把 pilot 當確認性證據。新增時間與揭示狀態如本文首段所述：此規則在指定 venv 的合規 pilot 指標被查看前加入；先前 interpreter 不符的一輪 pilot（遠端舊輸出 `out/series_metrics.csv`）曾被查看但不納入。其後另有一輪指定 venv、但配置為 1 主執行緒＋3 workers（超過 CPU ≤3 限額）的 pilot（`out/pilot_venv/`）已結束；其指標未查看，因資源配置不合規而排除，screen 只使用後續 `out/pilot_cpu3/`。toy 數字已被查看，因此 `0.10` 是依新增資源 screen 明確化的操作門檻，不得描述成 toy 執行前預登記的效應量。此處沿用先前已建立的三列 pilot（每層取清單首列，非隨機抽樣），MULTI 只有一組；screen 僅用作運算資源閘門，不作推論。

只有同時符合下列條件才啟動 289 列 DEV-A 全量：

1. 三列分層 pilot 中，MULTI 子集以組為單位的 `TS_RAW_K20 − RAW_X30` VUS-PR 點估計嚴格大於 0。pilot 僅一個 MULTI 組，因此此值是單組描述性 screen，不作推論。
2. toy 的 repeat5 三個來源中，至少兩個來源的 `TS_RAW_K20` VUS-PR 比 `PCW_K3` 高至少 0.10；此為「明顯優於」的操作定義，用以排除微小差值／數值平手。

任一條件未過、pilot/toy 分數不可用，或完整性/cache 狀態不允許計算時，停止全量並報告停止原因；不得以此資源 screen 取代或改寫原本全量分析的預登記判準。
