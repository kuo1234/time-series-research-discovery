# S4_TRANS 預登記：token-space transition surprise

**狀態：方法、主要分析與全量主判準先於 S4_TRANS toy 與 DEV-A 新分數凍結。** 原 2026-12-07T12:39:09Z 三列 pilot 資源門檻已於 2026-12-07T13:10:56Z 由主模型更正並取代；40 列抽樣 seed、算法及新篩選判準記在本文末段，且先於 40 列抽樣與新指標揭示。遠端工作目錄為 `~/core2612/S4_TRANS/`；資料僅限 DEV-A 的 `e20_list.csv`，不讀 DEV-B 標籤、不 encode、不訓練、不換 backbone。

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

## 原追加計算資源門檻（2026-12-07T12:39:09Z；已被更正取代）

此版本只作歷史紀錄，不再決定是否跑全量。它使用三列非隨機 pilot、MULTI 僅一組；toy 條件 3/3 通過，但 MULTI `TS_RAW_K20 − RAW_X30` 為 −0.209528，故當時曾記為停止。主模型指出 n=1 組不足以作去留 screen，並以下方 40 列規則取代。

當時的 toy 門檻（repeat5 至少 2/3 來源，`TS_RAW_K20 − PCW_K3 ≥ +0.10`）及 pilot 門檻（MULTI 點估計 >0）均保留在這裡作審計，但已失效：

### 已曝光結果（更正時點紀錄）

- toy repeat5 `TS_RAW_K20`／`PCW_K3`／差值 VUS-PR：253-SVDB-17 `.992272/.693887/+.298385`；237-SVDB-1 `.951482/.090047/+.861435`；172-MITDB-3 `.481122/.299048/+.182074`。相對 RAW-x30 的 TS 差值依序約 `−.007380/+.121360/−.518371`。
- 三列 pilot（亦即先前錯誤 interpreter 試跑曾曝光的三個序列）：169-Daphnet-1 MULTI，RAW-x30 `.370759`、TS `.161232`、差 `−.209528`；140-MSL-1 UCR，`.951261/.951261/0`；145-MSL-6 NONUCR，`.788173/.775994/−.012179`。此三列為清單各分層首列，非隨機樣本，MULTI 僅一組。
- 先前錯誤 interpreter 的數字已看過並排除；其後指定 venv 但使用 1+3 CPU threads 的 pilot 指標未查看，亦因超出 CPU ≤3 配額而排除。

## 門檻更正（主模型，2026-12-07T13:10:56Z）

主模型指出上述三列 pilot 的 MULTI `n=1` 組，點估計沒有足夠資訊決定是否投入 289 列全量。以下抽樣設計與門檻在任何新的 40 列 pilot 指標揭示前凍結；已曝光資料如上節完整列出。

### 40 列 pilot 抽樣（先登記，後抽樣）

- 清單：`e20_list.csv`，SHA-256 `7089885e41384d712b02d80facc3b2cee09428646aecab6f57a38a2eb2c0f029`。
- 固定 seed：`202712071311`。
- 配額：MULTI 25、UCR 10、NONUCR 5。每個 group 全 pilot 至多抽一列。
- 可重現算法：以 `numpy.random.default_rng(seed)`，依序對 MULTI、UCR、NONUCR 各層的清單列做隨機排列；逐列掃描，已選過的 group 跳過，直到該層達配額；依此順序不得改變。任何配額無法滿足即停止、不看分數。
- 已曝光三列（169-Daphnet-1、140-MSL-1、145-MSL-6）若依上述隨機抽樣抽中，保留並在 `pilot40_list.csv` 標記 `previously_seen=true`；不因已曝光而替換或重抽。其他列標 `false`。
- 抽樣完成後先保存 `pilot40_list.csv`、seed、manifest hash、各層列數與 group 唯一性檢查，再計算任何新指標。該 40 列樣本不因結果重抽。
- 實際抽樣紀錄：`2026-12-07T13:14:00Z` 完成，40 列／40 個唯一 group，分層數為 25/10/5；`pilot40_list.csv` SHA-256 `71efebe3ea961c3786ba0c05e48eb6a5167ed68205c961cd916daf9664b2712b`，`pilot40_sampling.json` SHA-256 `be95fe7e7d68797264f29db7602fcd96689d2e4f43e9da6a17bc6c6f6ae22f72`。抽中一列已曝光序列（140-MSL-1 UCR），標 `previously_seen=true`；另兩列未抽中。記錄以上內容時尚未查看任何 40 列 pilot 指標。

### 新篩選門檻（取代前一節資源 screen）

- **唯一去留 screen：** 40 列中 MULTI 的 `TS_RAW_K20 − RAW_X30` VUS-PR 組級點估計嚴格 `>0`，才啟動 289 列 DEV-A 全量。每組先平均其序列差，再對組等權平均；由於抽樣強制每組最多一列，MULTI 有 25 個不同組。
- screen 不要求 pilot CI，也不把 pilot 當確認性證據。若分數不完整、cache miss／invalid 導致無法按 40 列評估，fail-closed 停止並報告，不以剩餘列補抽。
- 次要診斷（不參與是否跑全量）：UCR `TS_RAW_K20 − PCW_K3`、全體 `TS_RAW_K20 − RAW_K3` 的組級點估計，以及合併臂 `RANKAVG_TS_RAW_K20_RAW_X30` 的 VUS-PR；並報逐列結果、status、fallback、parity。使用 `s4_trans_pilot_analyze.py` 計算這些已列明統計量；pilot 不做 bootstrap CI。
- 若 screen 通過，才執行原預登記的 289 列全量；原主要判準完全不變：MULTI 組級 `TS_RAW_K20 − RAW_X30 ≥ +0.015` 且 95% paired group-bootstrap CI 下界 `>0` 才值得進 DEV-B。
- 計算遵守共用 brief：CPU 最多 3 執行緒；僅當 GPU 程序數 `<6`、`free -g` available `≥20 GB` 且成功取得 slot4／5 lock 時才用 GPU。GPU lock 每次持有不超過一小時並於階段間釋放；否則 CPU `nice -n 10`、最多 3 threads。
