# S4_GRAPH：layer-12 視窗相似圖連通性探索報告

## 摘要

- **【事實】**只使用 DEV-A；40 條預先抽樣、涵蓋 40 個不同 group（MULTI/UCR/NONUCR = 27/10/3），40/40 有快取且可評分。
- **【事實】**全程讀取既有 layer-12 token；新增 encoder forward = 0、GPU 秒數 = 0，使用遠端 CPU。
- **【事實】**預登記主要對比 MULTI 的 RAW-PPR − RAW-x30 = **−0.384 VUS-PR**，95% 組級 paired-bootstrap CI **[−0.494, −0.269]**；27 組中 3 正、24 負。
- **【事實】**UCR 的 RAW-PPR − PCW-k3 = **−0.160**（95% CI [−0.368, 0.026]）；全體 pilot 的 RAW-PPR − RAW-k3 = **−0.236**（95% CI [−0.349, −0.116]）。
- **【事實】**主要判準未通過，依預登記停止；**沒有**執行全 DEV-A，也未碰 DEV-B、INCART、MCM 或 Stage 1 CONFIRM。
- **【事實】**toy 的 3/3 single 注入 RAW-PPR VUS-PR 為 1.00；repeat5 僅 2/3 為 1.00，另 1/3 降至 0.053，未證明對重複異常穩健。
- **【推論】**mutual-kNN 連通分量與 random-walk 異常分數都有先例；Series2Graph 已直接處理重複子序列異常。近期 CCOF 預印本更與 mutual-kNN／小連通分量評分接近，因此不能主張「首次以全域連通性抓重複異常」。
- **【推論】**本次固定設定不值得投入完整 DEV-A 或主模型開發；結果支持停止此方法線，而非宣稱所有圖方法均無效。
- **【假說】**此設定可能因 RAW 圖碎裂、最大連通分量錨點及斷開節點的高分飽和而失去排序力；這是診斷方向，不是本 pilot 已證實的因果解釋。

## 問題與方法

### 預登記假說

相同異常的重複副本可能彼此相似、在視窗相似圖中形成小群，卻與序列主體缺少強連結。因此，以序列主體為起點的全域圖可達性分數，可能同時找出單次與重複異常，並勝過局部近鄰罕見度。此為待檢驗假說，不預設圖分數會勝出。

### 固定實作

每個 240 點視窗（stride 60）為一個節點；只讀快取的 ViT4TS/OpenCLIP ViT-B-16-plus-240（`laion400m_e31`）layer-12 patch tokens（15×15、896 維），分別對 RAW 與 PCW 建圖。距離為 OEWK-style coarse patch-set 距離：將 15×15 token 以不重疊 3×3 平均池化為 5×5，逐 token L2 normalize；每個方向計算各 patch 對另一窗 25 個 patch 的最小 cosine distance，取最差 3/25 距離平均，再將兩方向平均。建立近鄰時排除相隔小於 240 點的重疊視窗。

固定使用 mutual 10-NN 無向圖，自調 RBF 權重
`exp(-d²/(sigma_i*sigma_j))`。唯一主臂為 **RAW-PPR**：以最大連通分量為均勻 teleport source，restart probability = 0.15，視窗異常分數為 `−ln(PPR + 1e−12)`。事前列定的診斷分數為 RAW/PCW component-size 與 bottleneck/minimax path，以及 PCW-PPR；不以結果換主臂。視窗分數填入其覆蓋的 240 個點，重疊部分取平均。詳細固定規格與修訂歷程見 [`preregistration.md`](preregistration.md)。

**預登記修訂：**在任何 pilot 序列指標出現前，因遠端 GPU 名額全滿且完整 225-token 距離不適合 CPU 預跑，將 patch-set 距離固定改為上述 5×5 coarse-token 版本。正式 toy 與 pilot 均使用此版；早期 full-resolution toy smoke/preflight 的部分輸出全部排除，不納入結果。

### 資料與統計

- pilot 從 DEV-A 固定清單以 seed `202712070401` 分層抽取 MULTI/UCR/NONUCR = 27/10/3，先抽不同 group，再從每個 group 隨機抽一條序列；逐序列名單固定於 `pilot_sample.csv`。獨立重建的 `pilot_sample_reproduced.csv` 與原名單 SHA-256 相同。
- 評分沿用 lab 指標實作：TSB-AD VUS-PR（`sw=100`），並輸出 AUC-PR 與 top-1。E20 比較基線採 i96 P-only readout、最多 400 個均勻參考窗；圖臂依預登記將所有滑動視窗作為節點，分數直接依 240 點視窗填值並對重疊窗平均，沒有額外抽樣參考窗。故輸出指標一致，但參照機制／節點數不等同於 E20 的距離計算。
- 逐 group 配對差值以 10,000 次 bootstrap 重抽 group，seed `202712070402`，報 percentile 95% CI。pilot 每個 group 恰有一條抽樣序列。
- 預登記 go 條件：MULTI `RAW-PPR − RAW-x30` 至少 +0.015、95% CI 下界 > 0、正向組數多於負向組數；任一條不符即停止全量評估。

## 結果

### Toy 機制檢查

正式 toy 完成 3 個指定來源 × none/single/repeat5，共 9/9 筆；9 筆均命中 layer-12 cache。`none` 沒有正例標籤，VUS-PR 欄位為空值（非 0）。注入配方、來源、seed 沿用 E21-A1，正式 toy 結果及 baseline join 見 `toy_rows.csv`、`toy_comparison.csv`。

| 來源 | 介入 | RAW-PPR | RAW-x30 | RAW-k3 | PCW-k3 |
|---|---:|---:|---:|---:|---:|
| SVDB 253 | single | 1.000 | 0.985 | 0.979 | 0.949 |
| SVDB 237 | single | 1.000 | 0.918 | 0.918 | 0.918 |
| MITDB 172 | single | 1.000 | 0.985 | 0.986 | 0.971 |
| SVDB 253 | repeat5 | 1.000 | 1.000 | 0.947 | 0.694 |
| SVDB 237 | repeat5 | **0.053** | 0.830 | 0.290 | 0.090 |
| MITDB 172 | repeat5 | 1.000 | 0.999 | 0.492 | 0.299 |

single 的三個來源都達 1.00，但既有 RAW-x30 也已很高。repeat5 中兩筆圖分數為 1.00，然而一筆大幅失敗；RAW-x30 在另兩筆本來就接近 1.00。故這個小型、人工介入 toy 只顯示方法對來源敏感，不支持「全域圖能穩健解決重複異常」的機制主張。三個 graph score（PPR/component/bottleneck）在每個 single toy 都為 1.00；repeat5 的 RAW component 與 bottleneck 在三來源分別為 1.00、0.051、1.00，與 PPR 的失敗模式一致。

### 預登記 DEV-A pilot

| 預登記對比 | groups | 方法 A 平均 | 基線 B 平均 | A−B | 95% 組級 paired-bootstrap CI | 正 / 負 / 平 |
|---|---:|---:|---:|---:|---:|---:|
| **主要：MULTI RAW-PPR − RAW-x30** | 27 | 0.3968 | 0.7806 | **−0.3839** | **[−0.4937, −0.2691]** | 3 / 24 / 0 |
| UCR RAW-PPR − PCW-k3 | 10 | 0.5327 | 0.6923 | −0.1597 | [−0.3681, 0.0264] | 1 / 9 / 0 |
| 全體 RAW-PPR − RAW-k3 | 40 | 0.4123 | 0.6488 | −0.2365 | [−0.3487, −0.1163] | 10 / 30 / 0 |

主要對比的點估計、CI 與正負組數三項均未達 go 條件，且差異方向明確不利於 RAW-PPR。全體 pilot 對 RAW-k3 也呈負差。UCR 次要對比 CI 包含 0，樣本僅 10 組；不據此宣稱確定劣化，但沒有勝出證據。

MULTI 內其餘事前診斷分數相對 RAW-x30 亦未改善：

| MULTI 診斷分數 − RAW-x30 | A 平均 | 差值 | 95% CI |
|---|---:|---:|---:|
| RAW component-size | 0.3307 | −0.4500 | [−0.5708, −0.3189] |
| RAW bottleneck | 0.3234 | −0.4572 | [−0.5731, −0.3326] |
| PCW-PPR | 0.3130 | −0.4677 | [−0.5695, −0.3673] |
| PCW component-size | 0.2238 | −0.5568 | [−0.6671, −0.4439] |
| PCW bottleneck | 0.2245 | −0.5562 | [−0.6664, −0.4433] |

pilot 圖診斷顯示 RAW 圖每序列連通分量數中位數為 8、最大連通分量外節點比例中位數為 0.129；PCW 對應中位數為 2 與 0.0039。這些是圖結構的描述統計，不是效能成因分析。因 PPR 從最大分量 teleport，無法由該 source 到達的分量會取得近乎相同的極高異常分數；這可能造成分數飽和或排序退化，但需另行設計控制實驗才能確認。

### 其他預先產出的排序指標

VUS-PR 仍是唯一主要 go 指標。依共用評估契約一併檢視 AUC-PR，以下是同樣以 group 為單位的 paired bootstrap 10,000 次結果；它們是次要結果，不改變停止判準。

| 對比 | AUC-PR 方法 A | AUC-PR 基線 B | A−B | 95% 組級 paired-bootstrap CI |
|---|---:|---:|---:|---:|
| MULTI RAW-PPR − RAW-x30 | 0.1357 | 0.4639 | −0.3282 | [−0.4482, −0.2039] |
| UCR RAW-PPR − PCW-k3 | 0.4651 | 0.7468 | −0.2817 | [−0.5286, −0.0781] |
| 全體 RAW-PPR − RAW-k3 | 0.2182 | 0.4081 | −0.1900 | [−0.3011, −0.0766] |

UCR 子集各圖分數 top-1 命中為：RAW-PPR 6/10、RAW-component 7/10、RAW-bottleneck 5/10、PCW-PPR 8/10、PCW-component 7/10、PCW-bottleneck 6/10。此批既有 E20 baseline shard 未提供可配對的 top-1 欄位，因此不報 baseline top-1 差異。未依正常前綴估閾值，本實驗也未計算合法操作點的事件召回、point FAR 或 false episodes。

### 完整 DEV-A 決策

`pilot_decision.json` 的狀態為 `PILOT_NO_SIGNAL_STOP`。遵守預登記規則，未執行剩餘 DEV-A；不將 pilot 的負結果外推成 DEV-B 或獨立確認結論。

## 文獻先例與新穎性定位

以下區分直接時間序列先例、一般資料／圖方法，以及近期尚未同儕審查的預印本；本輪檢索不是系統性回顧。

| 先例 | 與本方法的關係 | 可支持的結論／差異 |
|---|---|---|
| Brito et al. (1997), mutual-kNN graph connectivity | 直接研究 mutual-kNN 連通性與聚類、離群值的關係。 | mutual-kNN 的連通分量作為群集／離群線索並非新概念；該文不是 CLIP 時序視窗研究。 |
| CBLOF（He et al., 2003）、LOCI（Papadimitriou et al., 2003） | 前者以小群集相對大型群集的距離評分；後者明確討論並偵測 micro-clusters。 | 將一群相似異常當成群體而非只找孤立點，早已存在；兩者不是此處的 patch-set mutual-kNN/PPR 演算法。 |
| INFLO（Jin et al., PAKDD 2006） | 以近鄰及反向近鄰組成對稱鄰域。 | 對稱近鄰關係不是新成分；其分數為密度比，並非本方法的圖連通／PPR。 |
| OutRank（Moonesinghe & Tan, 2008） | 建立相似度圖並使用 Markov random walk 評分；相關文獻指出 random-walk outlier 方法可找小型異常群。 | 「圖上 random walk 可提升小群體異常」有一般資料先例；本方法在視窗 mutual-kNN 圖上從最大連通分量作 PPR source，圖與 query 錨定方式不同。 |
| Series2Graph（Boniol & Palpanas, PVLDB 2020） | 直接的時間序列子序列圖方法；論文明確主張可找 single 與 recurrent anomalies。其圖節點是低維嵌入中的行為區域、邊代表相鄰模式轉移。 | 「用圖處理重複子序列異常」已有直接 TSAD 先例；Series2Graph 的轉移圖與本研究的逐窗 mutual-similarity 圖不是同一算法。 |
| CCOF（Mahmood & Barnette, 2026-12-04 preprint） | 預印本提出 mutual-kNN 圖上的 local relative-neighborhood 距離比與 connected-component cardinality penalty，並聲稱處理小型 collective micro-clusters。 | 與本研究 mutual-kNN＋連通分量大小概念高度接近；其為**未經同儕審查預印本**，數據是一般點資料，不能當成此 TSAD 實作或效能的驗證。 |
| OddBall（Akoglu et al., PAKDD 2010） | 在既有加權網路上用 egonet 統計與 power-law 偏離偵測異常節點。 | 支持圖結構異常分析是成熟領域；但研究問題是網路 egonet，不是從 patch-token 視窗建圖。 |

**新穎性判斷：**mutual-kNN、連通分量大小、群體離群，以及 random-walk graph outlier 都有先例；Series2Graph 更直接否定「首次以圖偵測重複時間序列異常」的寬泛主張。最多只能把本實作描述為一個特定組合：凍結 ViT4TS layer-12 patch token、coarse OEWK 式跨位置集合距離、排除時間重疊窗、mutual 10-NN，以及以最大分量為源的 PPR。此次 pilot 沒有顯示該組合帶來增量，因此不建議以此作為 Stage 4 主線方法貢獻。

## 限制

1. 40 組 pilot 是 DEV-A 開發樣本，不是獨立確認集；其信賴區間只反映此固定抽樣下 group-paired 差異的不確定性。
2. toy 只有 3 條來源、固定人工 pattern 與 3 個 seed；不能代表自然重複異常的分布。
3. 本方法依賴同一序列的 transductive 自參照，且 RAW/PCW token 空間的圖連通狀態不同；結果不能直接推廣到未見序列或串流即時偵測。
4. 主要報告 ranking 指標 VUS-PR；本 pilot 未做正常前綴校準的操作閾值、FAR、false episodes 或事件召回評估。
5. coarse 5×5 pooling 是預先登記的計算預算修訂；它改變 patch-set 距離的空間解析度。早期 full-resolution smoke/preflight 不可與正式結果合併。
6. prior-art search 有範圍限制；「未找到完全相同的公式組合」不等於證明全球不存在相同方法。

## 結論與投資建議

### 【事實】

- 固定 40 組 pilot 全數有效，且主要對比 RAW-PPR 相對 RAW-x30 為 −0.384，95% CI 全在 0 以下；全體相對 RAW-k3 為 −0.236，95% CI 亦全在 0 以下。數值見 `pilot_contrasts.csv` 與 `pilot_decision.json`。
- 預登記停止條件成立，未跑全 DEV-A。資料／運算摘要、版本及 hash 見 `operational_summary.json`、`artifact_sha256.txt` 與 `stage4_ledger.jsonl`。
- 逐序列圖分數、窗口／逐點陣列均已輸出；遠端 per-window NPZ 保留於 `~/core2612/S4_GRAPH/v2/pilot_arrays/` 與 `toy_arrays/`，共 49 個，雜湊清單在 `array_sha256.txt`。

### 【推論】

- **建議停止此固定 RAW-PPR/連通性方法線，不投資全 DEV-A，也不作主要模型貢獻。**其 pilot 不只未達最小增益，方向還對 RAW-x30、RAW-k3 明顯不利；診斷的 component-size、bottleneck 與 PCW 圖分數也未救回 MULTI 表現。
- 這不是「所有圖式 TSAD 無效」的結論，也不是對所有 backbone／圖距離的否證。若未來要重開，應先有新的、可區別於 Series2Graph/OutRank/CCOF 的具體假說，並另行預登記在可作確認的資料上測試，不應在本 pilot 上調參後宣稱驗證。

### 【假說】

- RAW 圖高碎裂可能讓最大分量外節點被 PPR 近乎同分地推高，損害排序；若後續研究要驗證此機制，必須加入「固定圖、只改 source／dangling 處理」的預先規劃消融，並避免用本 pilot 分數選設定。

## 重現與產物索引

所有大陣列留在遠端。遠端環境為 Python 3.12.3、NumPy 1.26.4、pandas 2.3.3、SciPy 1.16.3、PyTorch 2.13.0+cu130；運算裝置 CPU。使用的原始碼 hash、清單 hash、輸入／輸出 hash 和逐陣列 SHA-256 見 `operational_summary.json`、`artifact_sha256.txt`、`array_sha256.txt`。

主要產物：

- 凍結方法與抽樣：`preregistration.md`、`pilot_sample.csv`、`pilot_sample_reproduced.csv`、`sample_pilot.py`
- 執行／分析程式：`graph_runner.py`、`analyze_results.py`、`analyze_toy.py`、`analyze_secondary.py`
- 逐序列與推論結果：`toy_rows.csv`、`toy_comparison.csv`、`pilot_rows.csv`、`pilot_joined.csv`、`pilot_contrasts.csv`、`pilot_graph_diagnostics.csv`、`pilot_decision.json`、`pilot_auc_contrasts.csv`、`pilot_top1_summary.csv`
- 資料、版本與稽核：`e21a_toy_baseline.csv`、`operational_summary.json`、`toy_run_metadata.json`、`pilot_run_metadata.json`、`pilot_run.log`、`pilot_analysis.log`、`toy_run.log`、`stage4_ledger.jsonl`（agent-local mirror；共享本機與遠端 Stage 4 ledger 亦已追加兩筆）、`artifact_sha256.txt`、`array_sha256.txt`

在遠端 `~/core2612/S4_GRAPH/`、其既有 Python 環境及唯讀 S4_MAIN/lab cache 下，重跑入口如下（不得改變已凍結設定）：

```bash
cd ~/core2612/S4_GRAPH
PY=~/vlm4ts_phase_r/venv/bin/python3
export S4LAB_SP=$HOME/core2612/S4_MAIN/lab_remote/sp
export S4LAB_DEVICE=cpu
export S4LAB_CACHE=$HOME/core2612/S4_MAIN/lab_remote/cache
export S4LAB_LEDGER=$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl
$PY sample_pilot.py ~/core2612/S4_MAIN/lab_remote/code/e20_list.csv \
  v2/pilot_sample_reproduced.csv
$PY graph_runner.py --mode toy --out "$HOME/core2612/S4_GRAPH/v2" --metric-workers 2
$PY graph_runner.py --mode pilot --out "$HOME/core2612/S4_GRAPH/v2" --metric-workers 2
$PY analyze_results.py v2/pilot_rows.csv v2/analysis
$PY analyze_secondary.py v2/pilot_rows.csv \
  ~/core2612/S4_MAIN/lab_remote/code v2/analysis
sha256sum -c v2/array_sha256.txt
```

## 參考文獻

1. M. R. Brito, E. L. Chávez, A. J. Quiroz, and J. E. Yukich, “Connectivity of the mutual k-nearest-neighbor graph in clustering and outlier detection,” *Statistics & Probability Letters*, 35(1), 33–42, 1997. [doi:10.1016/S0167-7152(96)00213-1](https://doi.org/10.1016/S0167-7152(96)00213-1).
2. Z. He, X. Xu, and S. Deng, “Discovering cluster-based local outliers,” *Pattern Recognition Letters*, 24(9–10), 1641–1650, 2003. [doi:10.1016/S0167-8655(03)00003-5](https://doi.org/10.1016/S0167-8655(03)00003-5).
3. S. Papadimitriou, H. Kitagawa, P. B. Gibbons, and C. Faloutsos, “LOCI: Fast outlier detection using the local correlation integral,” *ICDE*, 315–326, 2003. [doi:10.1109/ICDE.2003.1260802](https://doi.org/10.1109/ICDE.2003.1260802).
4. W. Jin, A. K. H. Tung, J. Han, and W. Wang, “Ranking outliers using symmetric neighborhood relationship,” *PAKDD*, LNCS 3918, 577–593, 2006. [PDF](https://www.comp.nus.edu.sg/~atung/publication/pakdd06_outlier.pdf).
5. H. D. K. Moonesinghe and P.-N. Tan, “OutRank: A graph-based outlier detection framework using random walk,” *International Journal on Artificial Intelligence Tools*, 17(1), 19–36, 2008. [doi:10.1142/S0218213008003753](https://doi.org/10.1142/S0218213008003753).
6. L. Akoglu, M. McGlohon, and C. Faloutsos, “OddBall: Spotting anomalies in weighted graphs,” *PAKDD*, LNCS 6119, 410–421, 2010. [doi:10.1007/978-3-642-13672-6_40](https://doi.org/10.1007/978-3-642-13672-6_40).
7. P. Boniol and T. Palpanas, “Series2Graph: Graph-based subsequence anomaly detection for time series,” *PVLDB*, 13(11), 1821–1834, 2020. [doi:10.14778/3407790.3407792](https://doi.org/10.14778/3407790.3407792).
8. S. Mahmood and R. Barnette, “Connected Components Outlier Factor: A Graph-Based Framework for Anomaly Detection,” Research Square preprint, posted 2026-12-04; **not peer reviewed**. [doi:10.21203/rs.3.rs-11719984/v1](https://doi.org/10.21203/rs.3.rs-11719984/v1).
