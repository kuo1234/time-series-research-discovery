# S4_DATA｜歷史曝光盤點、來源重疊與 DEV 分組

## 摘要（14 行）

1. UCR 2021 的 250 條序列整理為 49 個來源群；TSB-AD-U 的 870 條整理為 641 群。
2. Label-free 數值／來源比對得到 45 個跨 UCR–TSB 連通群，兩邊各有 238 條序列相連。
3. 依 `group_id` 與來源 `group_family` 固定切成 DEV-A／DEV-B：群組 379／266，沒有群組跨 split。
4. 序列分配：UCR 121／129；TSB-AD-U 488／382。這兩份均為開發資料，不是獨立確認集。
5. 歷史曝光 registry 收錄 1,890 個資料集／序列身分，涵蓋 14 個資料集鍵；曝光標籤可重疊。
6. NAB 登記 49 條：44 條可與 i96 的 NAB cohort 精確對上，另 5 條來自其他歷史 O1 結果。
7. UCR、TSB-AD-U 目標清單中，分別有 33/250、561/870 條可與歷史 registry 精確對上。
8. SMD 的 784 筆含 720 筆未選 quota；這 720 筆不代表曾渲染、評分或讀取逐點標註。
9. Yahoo A2 的 100 筆是合成 benchmark 序列；不列為自然真實來源證據。
10. 分組只讀 UCR 數值及 TSB 的 `Data` 欄；未讀 TSB 標籤／時間戳，未讀 Stage 4 新確認標註。
11. DEV seed 為 `S4DEV|20261206`；程式重播、69 個歷史輸入 hash、4 個主要輸出 hash 均核對通過。
12. 第一部分三份來源／split／曝光 manifest 保留於 `agents/S4_DATA/`；後續依明確整合要求新增並鏡像 provenance CSV，未覆寫既有 manifest。
13. Provenance 盤點共 97 列，涵蓋 UCR 49 群、TSB-AD-U 23 個來源族群、Yahoo A1–A4、NAB 原始/可見子類、INCART 與 MCM 9 個來源目錄。
14. Yahoo A1–A4 與 TSB 檔案、NAB TSB filename domain 與 NAB 原始資料夾的 crosswalk 不足，均明確標示未能對應；未讀任何標註內容。

---

## 1. 範圍與判讀

本部分完成兩項工作：建立 UCR 2021 與 TSB-AD-U 的來源群組及 DEV split；以及彙整既有研究中可追溯到逐序列／來源身分的歷史曝光。本文的「歷史曝光」是由既有 per-series 結果、資料清單、來源帳本與稽核紀錄回推，不表示每筆序列都曾以同一方式處理，也不保證未登記就等於未曝光。

依 Stage 4 規則，新確認資料仍封存。此處沒有對確認資料讀標註、執行偵測器或渲染；UCR／TSB 的分組掃描只讀既有開發資料數值。歷史 registry 則只整理既有研究產物及帳本，並非重新評估歷史分數。

## 2. UCR／TSB 來源群組

### 輸入與方法

- UCR 輸入：遠端 `UCR_TimeSeriesAnomalyDatasets2021.zip`；TSB 輸入：遠端 `TSB-AD-U.zip`。輸入 ZIP SHA-256 見第 6 節。
- UCR 從檔案數值載入序列；同 basename 的重複成員只有在解析後數值完全相同時才合併，所有 archive member path 仍保留。
- TSB 僅取 CSV 的 `Data` 欄；不取 `Label` 或時間戳。
- 連結證據有兩種：至少 512 點完全相同且非平坦的共同前綴；或 256 點局部 z-normalized 視窗（stride 16）在同一相對位移上至少 4 個視窗吻合，逐窗 normalized RMSE ≤0.015，對齊跨度至少 304 點。局部視窗先以 0.01 精度量化並計 BLAKE2b-128，再用完整向量驗證；超過 50 條序列共用的 hash bucket 不採用。
- UCR 同源版本另依檔名 stem 做保守的語義歸併（如 `DISTORTED`／`NOISE` 前綴及尾端 metadata triplet 正規化）；這是來源家族證據，不把事件邊界值用作數值匹配。
- `group_id` 由排序後的資料集／序列識別字計 SHA-256 產生。它表示連通來源群，不代表每一成員都直接兩兩吻合。

### 結果

| 資料集 | 序列數 | 群組數 | DEV-A 序列 | DEV-B 序列 |
|---|---:|---:|---:|---:|
| UCR 2021 | 250 | 49 | 121 | 129 |
| TSB-AD-U | 870 | 641 | 488 | 382 |

45 個連通群同時包含 UCR 與 TSB-AD-U 成員，共涵蓋 238 條 UCR 與 238 條 TSB 序列。故兩資料集有實質來源重疊，不應當作兩個互相獨立的資料來源計算。完整逐序列 evidence、成員路徑與 `corresponds_to` 見 `groups_v1.csv`；逐序列 split 見 `dev_split_v1.csv`。

## 3. DEV-A／DEV-B 切分

切分單位為 `group_id`，並在每個 `group_family` 內獨立排序：

1. 對每個 group 計算 `SHA256(group_id + "|" + "S4DEV|20261206")`。
2. 依 digest 排序，前 `floor(0.60 × 群數)` 指派 DEV-A，其餘 DEV-B；群數至少 2 時確保兩邊都有群，singleton family 留在 DEV-A。
3. 同一 group 的所有 UCR／TSB 序列共用 split；不逐序列抽樣。

總計 645 群分為 DEV-A 379 群、DEV-B 266 群。獨立重播分配規則結果為 0 個 group mismatch；CSV 的 1,120 筆序列列也沒有任何 group 跨 split。各來源家族的詳細群數分配見 `first_part_summary.json` 的 `group_count_by_family`。

## 4. 歷史曝光 registry

`exposure_registry_v1.csv` 以 `(dataset, series_id)` 去重，保留來源、研究輪次、曝光狀態、證據路徑及補充說明。建置時納入 O1 per-series 結果與 TSB Eva/Tuning 清單、Stage 3 manifest、SMD B0v3 稽核、歷史來源資格帳本，以及可識別逐序列身分的 i96／#99 i98／#101 i100 表格。另對 #103 i102 的合成 fixture 結果表記錄 hash；其列以合成 base 為鍵，沒有可加入真實來源 registry 的序列身分。

| Registry 資料集鍵 | 已登記身分數 | 說明 |
|---|---:|---|
| MSL / SMAP | 27 / 53 | NASA Orion 序列 |
| NAB | 49 | 44 條與 i96 NAB 結果清單精確交集；另 5 條出自其他 O1 歷史結果 |
| SMD | 784 | 40 `ELIGIBLE`、720 `NOT_SELECTED_QUOTA`、24 `DUP_READ` |
| TSB-AD-U | 561 | 561 條均已正規化並精確對上本次 870 條 archive member |
| UCR 2021 | 33 | 精確對上本次 250 條 UCR 清單 |
| Yahoo A1 / A2 / A3 / A4 | 67 / 100 / 100 / 100 | A2 為 synthetic benchmark，不是自然真實來源 |
| TELCO / Seagate Soft Sensing | 12 / 2 | Seagate 以 manifest 記錄的兩個 channel 為單位 |
| SKAB / SWaT | 1 / 1 | SWaT 是 48 個已標註 normal/event cases 的 aggregate 帳本列，非逐檔清單 |

總數為 1,890 個登記身分、14 個資料集鍵。曝光狀態是可重疊的證據標籤，不是互斥分組：摘要列出 `已讀標註` 1,140、`已評分` 983、`已渲染` 828、`標籤存在性預篩` 744 等「身分×標籤」筆數。特別是 SMD 的 720 筆 `NOT_SELECTED_QUOTA` 僅代表來源稽核記錄的標籤存在性預篩，不代表渲染、評分或讀逐點標籤；24 筆 `DUP_READ` 亦與 40 筆 `ELIGIBLE` 分開標示。

歷史逐序列核對亦將兩筆 `ELB_TSBStock_*` 歷史別名映射到對應的 TSB-AD-U archive member，並在 registry notes 保留舊別名。NAB 的 49 是已找到的歷史身分數，不是 NAB 全資料集規模；各曝光標籤也依可追溯產物判定，不能將 registry 空白解讀為從未接觸。

## 5. 限制與路徑

- 這是開發集分組；DEV-B 不是 Stage 4 獨立確認集。歷史曝光序列仍屬已曝光開發資料。
- 數值匹配採保守門檻，常見 hash bucket 會略過，且每序列每 hash 只保留一個代表位置，因此可能漏掉真實重疊。輸出是可稽核的來源證據，不是來源真偽的語義裁決。
- `raw_sha256` 欄位是解析後 little-endian float64 數值陣列的 SHA-256，不是原始 archive member bytes 的 hash；原始 ZIP hash 另列於摘要。
- 曝光 registry 部分來源只有 aggregate 帳本而無逐檔身分；若歷史產物沒有可辨識 series key，也不會憑空補造逐序列曝光紀錄。
- 第一部分依當時 brief 將三份輸出留在 `stage4/agents/S4_DATA/`，未動既有 `stage4/data_manifests/`。其後 provenance 工作明確要求增加共用副本；只新增 `provenance_v1.csv`，未覆寫任何既存檔案。

## 6. 重現性與 SHA-256

遠端掃描使用 `nice -n 10`、OMP/MKL/Numba/OpenBLAS 執行緒數 2，SSH `ConnectTimeout=30`；全程未啟動 GPU 工作。最終掃描輸出 hash 與先前結果相同。

| 輸入 ZIP | SHA-256 |
|---|---|
| UCR 2021 | `ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4` |
| TSB-AD-U | `0c47020d3423723c70773736dbd800369f2b487328becbf339450d1ae5020961` |

- split seed：`S4DEV|20261206`；Python `3.14.6`、NumPy `2.5.3`。
- `scan_groups.py` SHA-256：`13986d10755a4b46711bd4ab74cd44af6db8574e5f4c6fb38b4c7d093311bafd`
- `build_manifests.py` SHA-256：`2270252843b3e0c07a5e42e94efc5c5e42ace1baabaf44a848e67a0db4a6ffaa`
- 歷史證據輸入共 69 個檔案；逐檔 SHA-256 記於 `first_part_summary.json`。本次核對 69/69 相符。

| 主要輸出 | SHA-256 |
|---|---|
| `groups_raw_v1.json` | `262318061aaad7a4b08e8b0adf7d71a59c29933cc1a8903920398d668c472dcf` |
| `groups_v1.csv` | `24bc7a86fbdbeb32b117414389cd330461086b15b5dc476abbf74c877620fa29` |
| `dev_split_v1.csv` | `c01e17421b4c6918577c10fe20db4872e409c1f2fb2ad55283af8f96d8a15573` |
| `exposure_registry_v1.csv` | `6b84def7d9706650c00c35460e43044a7de0923779f670dfb04126deac476619` |
| `first_part_summary.json` | `583c94d9e019963b5822193a3a5ac451dd0c500bc8261179a16fce2ecd094047` |

## 7. 來源 provenance 追加盤點

`provenance_v1.csv` 以 97 列記錄 benchmark source group／子族群、資料來源與異常語意、官方時間軸／取樣資訊、標註與轉換限制及來源 URL。生成器 `build_provenance_v1.py` 只讀 `groups_v1.csv` 的來源鍵、檔名、長度與 group metadata，以及公開文件；未開啟 UCR／TSB 數值或任何標註欄位。

| 覆蓋範圍 | 列數／manifest 數量 | 判讀 |
|---|---:|---|
| UCR Anomaly Archive 2021 | 49 個來源連通群 | 每列依 `group_id`；group stem 來自檔名。Archive 原論文稱整體多數異常為人工構造，但逐群自然/人工來源、原始記錄及事件語意未能確認，故不外推。 |
| TSB-AD-U | 23 個來源族群、870 條；含 228 條 UCR family | 各族群獨立列出；TSB 成員以 sample index 為主，未能普遍恢復原生 timestamp／cadence 或逐條 anomaly label crosswalk。來源首頁明示應回查原始來源。 |
| Yahoo Webscope S5 | A1/A2/A3/A4 各列，已出版類別數 67/100/100/100；另有 TSB curated aggregate 列（259 條） | A1 為 real、A2–A4 為 synthetic 類別；TSB 的 259 條目前僅見 `WebService`/`Synthetic` filename tags（167/92），無法映射至 A1–A4，類別列數不是 TSB 子集數。取樣間隔與 A2–A4 精確生成程序未確認。 |
| NAB | 7 個官方原始子資料夾（58 CSV）+ 5 個 TSB filename domain（28 條） | 官方 corpus 子資料夾各自列出；另列 TSB 可見的 Environment 1、Facility 9、Synthetic 6、Traffic 6、WebService 6。TSB filename domain 不是 NAB 官方原始目錄 crosswalk；跨表映射不足處保留未能判定。原始 NAB 有 timestamps，cadence 依來源而異。 |
| INCART | 75 records／32 patient-Holter groups（1 列 aggregate） | 官方原生 257 Hz、約 30 分鐘；beat annotation 為自動初標後人工校正，不等同原生點異常標籤。patient/group 明細未重開，labels 仍 sealed；DEV 病患互斥仍未證實。 |
| MCM pinned commit | 9 個來源目錄、60 CSV（9 列；既有完整性稽核 56 條通過） | 目錄與檔數由 pinned Git tree metadata 得出。README 說每分鐘或每小時、專家標註時間點異常；本地 label-free 稽核觀察的逐序列 median 間隔為 60–3,600 秒。README 的 67 series/8 domains 與 pinned tree 的 60/9 不一致。 |

異常來源欄採四種保守類別：`observed_real_or_operational`（真實環境/營運量測）、`synthetic_or_injected`（合成、受控注入或攻擊）、`annotated_real_signal`（真實訊號但標籤是臨床/活動/遙測類別或需轉換）、`mixed_or_unresolved`（來源或逐 benchmark 標籤 crosswalk 不足）。此分類描述來源證據，不等同真偽裁決；有疑義時採最後一類。各列的明確證據與限制見 CSV。

生成輸出列數為 97。`agents/S4_DATA/provenance_v1.csv` 與共用 `data_manifests/provenance_v1.csv` 逐位元組一致，SHA-256 為 `17fcf7a0c5373385dc2d8bde598e453fe6aa84a045f5c60d4febb11909f8bbea`。依照追加整合要求只新增該共用檔，未覆寫既有 manifests。

## 8. 結論分級

### 【事實】

- UCR／TSB 群組數、跨來源連結數、split 數及 hash 如第 2、3、6 節；分組 scanner 不讀標註欄位。
- registry 中有 1,890 個可追溯身分，且不同 exposure tags 會重疊；SMD 未選 quota 的狀態已與 eligible／duplicate-read 分開。
- 新確認資料沒有被解封；沒有對其讀標註、渲染或執行偵測器。

### 【推論】

- UCR 與 TSB-AD-U 的 benchmark 清單不能視為相互獨立；跨來源連通群必須整體留在同一 DEV split。
- DEV-A／DEV-B 可用於後續開發、診斷及分支比較，但不能取代來源獨立確認。
- registry 是具來源佐證的曝光下限盤點；未登記不等於未曝光，尤其是只保留 aggregate 帳本的歷史實驗。

### 【假說】

- 以 UCR 檔名家族、精確前綴及局部正規化訊號共同分組，預期能降低同源版本跨 DEV split 的風險；剩餘未連結來源仍可能存在非直接可見的血緣關係。

