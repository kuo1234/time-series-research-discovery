# M-G2 外部來源資格稽核：SKAB（docs／metadata-only）

> **回應：** Reviewer 第九輪（PR #66 comment 6732541897），`MG2_DATASET_DISCOVERY_GO_DOCS_ONLY`
> **判定：`MG2_DATA_NOT_READY`**。SKAB 狀態為 `SKAB_CONDITIONAL_CANDIDATE`：不是 `NOT_SUITABLE`，但 metadata 不足以通過資格 gate。
> **本輪只讀了：**
> - GitHub API metadata：repo 資訊、tree（路徑、bytes、blob sha）、README、data README、LICENSE；
> - 本研究各 repo 與 kuo 的檔名，以及文件中的文字提及。
>
> **沒有讀：** 任何 SKAB 的 signal、標籤或由標籤導出的統計（例外見 §1.2，屬既有曝露的揭露）。0 下載、0 encode、0 標籤。
> **附件：** `mg2_source_audit/skab_tree_b2c0d46.json`（固定 commit 的檔案清單）、`mg2_source_audit/skab_window_estimate.csv`（由 bytes 估計的長度）。

## 0. 判定摘要

| 檢查項 | 結果 | 是否阻擋 |
|---|---|---|
| 既有曝露 | 33／34 個異常實驗檔沒有曝露紀錄；**`valve1/1.csv` 已被完整讀過（含標籤計數）**，事前排除 | 否（排除後） |
| 版本固定 | GitHub `b2c0d46`（master HEAD），資料檔與 tag v0.9.0 `80bac4a` 完全相同 | 否 |
| 授權 | repo 為 GPL-3.0；Kaggle 版為 AGPL-3.0；**資料本身的權利未單獨聲明** | 否（本地研究使用、不轉散布原始資料）。發表前須確認 |
| 長度 T ≥ 240 | 依 bytes **估計**為 730–1292 點：全部 ≥ 240，窗口數 9–18 | **是**：實際 row 數未驗證 |
| 取樣／缺值／重複 | datetime 是寫入資料庫的時間，不是取樣時間；名目 1 s；未讀檔案的缺值、重複時間戳 **UNKNOWN** | **是** |
| 獨立 session | 每檔一個實驗；同一個 testbed；session 日期與先後 **UNKNOWN** | **是**（決定 cluster 結構） |
| channel → univariate | 已事前固定 label-blind 策略 P-ALL8（§4） | 否 |
| 與舊樣本重疊 | 固定版 TSB-AD 不含 SKAB；teaser 另存，不使用 | 否 |
| 有效 n 與 CI 精度 | session 層 n = 33 時，CI 半寬約 0.036–0.045；若必須以故障類型為 cluster（3–7），半寬 ≥ 0.08 | **是**（cluster 定義待 session metadata） |
| GT 與 VUS evaluator | `anomaly` 為逐點 0／1，原則上相容；**尚未用合成資料驗證格式** | 否（封存前必驗） |

**阻擋項 B1–B3 都需要讀檔才能解決**，即使只讀 label-blind 的欄位也一樣。SKAB 的 signal 與標籤在同一個 CSV 中，任何 row 或缺值統計都要讀檔，所以超出本輪「不下載、不讀」的範圍。§6 提出唯一的下一步：label 隔離式 ingest，需要 owner 授權。

## 1. 既有曝露清單

### 1.1 掃描範圍與結果

| 範圍 | 方法 | 結果 |
|---|---|---|
| `time-series-research-discovery`，GitHub 上全部 39 個 branch | 本機 ref 與 remote 比對（只有 `research/i65-point-bottleneck` 本機較舊，其餘 SHA 相同），再對全部 ref `git grep -i skab` | 2 份 docs 提及：`research/P1b_dataset_suitability.md`（`495fc30`，Issue #13）、`research/cross_scale_evidence/C1_FEASIBILITY_AND_NOVELTY_GATE.md`（`44cf229`）。兩者都明示「未下載、未讀」SKAB 資料，只盤點 metadata。另有一個 binary `.npz` 的位元組偶然吻合，屬假陽性 |
| kuo1234 的全部 39 個 repo | GitHub code search `skab user:kuo1234`（只涵蓋預設 branch） | 除上述 2 份 docs 外，**`industrial-context-compiler`（Plan B）的 `docs/design/p6_p02/` 有實際讀取**，見 §1.2。`snake-lee` 的命中是 `sb3-contrib` 子字串，屬假陽性 |
| kuo1234 的 issues／PR | GitHub issue search | #13／#14／#30（本 repo，metadata）；Plan B #143／#166／#167／#168（metadata 與 §1.2 的 spot check） |
| 本機授權資料夾（本 repo、planb、xlstm_anomaly 兩個、kaggle_cnc_tool_wear） | `find -iname '*skab*'`、`grep -ril skab` | 只有 P1b 一檔 |
| kuo：`~/home`、`~/datasets`、`~/.claude-science-scratch`、`~/hfbench`、`/tmp`、`$RUN = ~/vlm4ts_phase_r` | `find -iname '*skab*'`；對 `$RUN` 的 json／txt／log／md／py／yaml 做文字 grep | 0 個檔名；`$RUN` 文字 0 筆。`~/home/xlstm_anomaly` 的文字 grep 在 30 s 內逾時，未完成；同 repo 的本機副本與 GitHub 皆為 0 |

### 1.2 Plan B 的既有實際讀取：`valve1/1.csv` 已曝露

Plan B 在 2026-10-18 下載並讀取了 upstream master 的 `data/valve1/1.csv`，紀錄於 `industrial-context-compiler` 的 `docs/design/p6_p02/evidence/source_metadata_2026-10-18.json`：
- 110,330 B，sha256 `fe4493bf…d812`；
- 1145 列，時間戳間隔多數 1 s、少數 2 s，0 缺值，header；
- **並且有 `anomaly`／`changepoint` 的列數計數**。

**本稽核為了建立曝露清單而讀到這份已提交的 JSON，所以研究者也已知該檔的標籤計數。** 本文不轉錄這些數值。

**事前處理：**
- `valve1/1.csv` 永久排除於 M-G2 的任何評估集合。
- 只用來校準 bytes／row 的格式比例，見 §3。
- SKAB 只能稱為「**序列層級未碰（33／34），但 family 有一檔曝露**」，不能稱為完全未讀。這一點必須寫入任何 M-G2 協定。

## 2. 版本、授權與原件

**版本：** SKAB GitHub master HEAD 為 `b2c0d46c2971dcbfe71e26087b6d231998bb91c2`。
- 唯一 release 為 v0.9.0，tag commit `80bac4a`。
- 兩者的 `data/` 下 35 個 CSV 的 blob sha **完全相同**，只差 `data/README.md` 與已刪除的 notebook。
- **固定使用 `b2c0d46`**；逐檔 blob sha 記於附件。

**Kaggle 版本不同：**
- Kaggle `yuriykatser/skoltech-anomaly-benchmark-skab` v1（依 Plan B 的 metadata）：檔名編號不同（`other/9, 11–23` 對 GitHub 的 `other/1–14`），逐檔 bytes 也不同（例如 `valve1/1.csv` 131,848 B 對 110,330 B）。
- 序列化方式至少不同。**不使用 Kaggle 版**，也不混用。

**授權：**
- GitHub license API 與 LICENSE 檔為 **GPL-3.0**；Kaggle 標示 **AGPL-3.0**；README 沒有區分程式與資料的授權。
- **處理：** 採較嚴格的解讀。原始資料與逐點標籤不進入本 repo，只提交彙總統計與 hash。論文使用前須確認資料權利。

**資料檔清單：**
- 34 個異常實驗：valve1 16、valve2 4、other 14；另有 anomaly-free 1 檔。
- README 寫「v0.9 contains 34 datasets with collective anomalies」與「35 individual data files」，兩者以有無異常區分，一致。
- `anomaly-free.csv` 沒有事件，不進入 AP。

**metadata 內部不一致（須在 ingest 時以 label-blind 方式核對）：**
1. `data/README.md` 把 valve1 列為 `1–16`（且 `12.csv` 列兩次）、valve2 列為 `1–4`，但實際檔案為 `0–15`、`0–3`。
2. 因此 README 對 `other/1–14` 各檔的故障子類型描述（洩漏、轉子不平衡、水量、氣蝕、溫度）**對應到哪個檔案無法確認**。
3. README 的欄名是 `RateRMS`，Plan B 讀到的 header 是 `Volume Flow RateRMS`。

## 3. 長度與窗口（由 bytes 估計，未讀檔）

**估計方法：** 以已曝露檔的格式比例 110,330 B／1145 列 ≈ 96.4 B／列，套用到各檔 bytes。這是**估計值，不是 row 數**（見附件 CSV）。

**33 個合格異常檔：**
- T 約 730–1292；
- w240／s60 下的窗口數 n = 9–18。

**重疊排除的影響：** ViT4TS OEWK 使用 k3，並排除 |i − j| ≤ 3 的參考窗口。
- `other/1.csv`、`other/2.csv`（n ≈ 9）各有 3 個 query 的參考數 |V| < 3；全體合計 6／487 個 query。
- 這些 query 適用 MM-D 既有封存的 |V| < 3 規則，不另訂規則。
- 其餘 31 檔的最小 |V| 為 4–11。

**與已讀資料比較：** NABU 最短的序列有 15 個窗口；SKAB 多數檔案為 14–16 個，屬同一量級的短序列。

## 4. channel → univariate 策略（label-blind，事前固定）

**主要策略 P-ALL8：**
1. 每個 session 的 8 個 sensor channel 各自當作 univariate 序列，經同一個 ViT4TS pipeline 計分，並各自對該 session 的系統層級 `anomaly` 標籤算 VUS-PR。
2. Session 層的效果 Δ_s 為該 session 合格 channel 的 (VUS_C − VUS_cos) 平均。
3. **分析單位是 session，不是 channel。** channel 不擴張有效 n，也不挑效果最好的 channel。

**channel 合格規則：** 全程 label-blind，在讀 GT 之前執行並封存結果。
- 若某 channel 在某 session 中標準差為 0、不同值少於 10 個，或含任何非有限值，則該 session × channel 排除。
- 若某 session 的合格 channel 少於 4 個，整個 session 標為 `SESSION_DEGENERATE`。

**時間軸：** 依檔案列序，不重新取樣。不規則間隔（DB-write time）與重複時間戳一律保留原順序。

**不用的欄位：** `changepoint` 與資料夾名稱（會洩漏故障類別）不進入任何計分或分組。分層只用事前固定的資料夾 stratum，見 §5。

**已知風險（列為事前揭露，不是阻擋項）：**
- **R-U：** 標籤是系統層級，不是 channel 層級。對故障沒有反應的 channel 會把兩臂的差異同時拉向 0，降低檢定力，但不造成方向偏誤。
- **R-L：** README 說明 v0.9 只有 collective anomalies，每檔一個異常。若異常區段長，transductive kNN memory 中會有大量異常參考窗口，兩臂的分數可能都接近 base rate。協定需事前定義 `MG2_FLOOR_UNINFORMATIVE`，例如兩臂的 macro VUS-PR 都不超過 base-rate VUS 的一個固定倍數；此時不作有效應或無效應的判讀。
- **R-A3：** 已讀的 A3 上 C − cos 為 −0.031，屬已知的負效風險。協定必須同等報告負效，不得因負效而停止或換資料。

## 5. 有效分組與 CI 精度敏感度

**精度估計：** 以已讀資料中逐序列 C − cos 的 VUS 標準差，作為規劃用的變異量。這只用來估精度，不作 gate。
- NAB：n = 44，SD 0.1317；
- NABU：n = 33，SD 0.1045；
- A3：n = 100，SD 0.1103。

95% CI 半寬約為 1.96·SD/√n：

| 有效 n | 情境 | 半寬（SD 0.105–0.132） |
|---|---|---|
| 33 | session 層獨立，以資料夾分層的 fixed-stratum bootstrap（同 M-G1） | 0.036–0.045 |
| 20 | 若 ingest 後有 session 退化或被排除 | 0.046–0.058 |
| 7 | 以 README 的 7 種故障子類型為 cluster（對應關係目前無法確認） | 0.077–0.098 |
| 3 | 以 valve1／valve2／other 三個資料夾為 cluster | 不可作 bootstrap 推論 |

**解讀：**
- 只有在 session 層近似獨立（同 M-G1 對 NABU 的處理並附 caveat）時，SKAB 才有足以分辨約 ±0.05 效果的精度。
- 若必須以故障類型為 cluster，`INSUFFICIENT_PRECISION` 幾乎必然。
- 8 個 channel 平均後，session 層的 SD 可能比單序列小，但目前無從得知，不據此放寬。

**阻擋項 B2：** 同一 testbed 上的 session 是否在不同日期、是否連續錄製，要看 `datetime` 欄位才知道。這是 label-blind 資訊，但需要讀檔。

## 6. 唯一的下一步：label 隔離式 ingest（需 owner 授權；本輪未執行）

1. **封存腳本與期望值：** 封存 ingest 腳本，以及固定 commit `b2c0d46` 的 35 個 blob sha（附件）。
2. **下載與核對：** 在 kuo 下載 SKAB `b2c0d46` 的 `data/`（35 個 CSV 共 4,392,581 B），逐檔核對 blob sha。
3. **隔離標籤：** 對每個 CSV 立即把 `anomaly`、`changepoint` 欄寫入隔離檔，只記錄 sha256，不印出、不統計。signal 欄另存。
4. **只輸出 label-blind 統計：**
   - row 數、時間戳間隔分布與重複數、各 channel 的缺值、標準差與不同值數；
   - 各 session 的 datetime 起訖，用來決定 session 與 cluster 結構；
   - 欄名核對，以及 README 子類型與檔案的對應能否成立。
5. **evaluator 格式核對：** 用合成標籤向量驗證 VUS evaluator 對 SKAB 格式（長度 T、0／1 逐點）的 parity。
6. **再判定：**
   - 若 B1–B3 都通過，標為 `MG2_SOURCE_ELIGIBLE`，然後才擬一份新而獨立的 M-G2 協定（C − cos 為唯一主要 estimand，H-C1 只作次要；見 `HC1_REVISION_1.md` §5）；
   - 否則標為 `SKAB_NOT_SUITABLE`，並依 Reviewer 的規則，只比較**一個**其他外部候選的 metadata。

**本輪不選第二候選。** 理由：
- SKAB 尚未被判為 `NOT_SUITABLE`；
- 現在挑第二個 family，等於提前在兩個候選中擇優。

## 7. 不做的事

- 不下載、不讀 SKAB 的 signal 或標籤。
- 不改挑看起來比較容易贏的 family。
- 不把 channel 或窗口當作獨立樣本。
- 本文件不授權 M-G2 跑分，PR #66 保持 Draft。
