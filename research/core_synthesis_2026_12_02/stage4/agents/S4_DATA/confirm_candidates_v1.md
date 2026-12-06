# Stage 4 獨立確認資料候選比較（v1）

日期：2026-12-06  
狀態：**候選決策先行；撰寫本文件時尚未由本任務下載、複製或開啟任何候選確認資料檔。** 既存遠端路徑僅以檔名、大小與先前報告盤點；未讀取候選標註、執行偵測器或繪圖。

## 摘要

1. 【事實】Seagate Soft Sensing 已在 Stage 3 被讀取數值並渲染，兩個通道也進入 CONF3_SEMI；不得再列為獨立確認資料。
2. 【事實】Microsoft Cloud Monitoring（MCM）是目前最接近需求的新增來源：公開版本列有 60 個數值 CSV、9 個 domain，標籤與數值同檔；文件稱為逐時間點標籤。
3. 【事實】MCM 的 60 檔可達序列數門檻，但 9 個 domain 少於至少 10 個獨立 group 的目標；事件長度、有效長度及實際標籤覆蓋皆尚未知。
4. 【事實】PHM 2018 Ion Mill 在 Stage 3 報告中列為未使用；官方 challenge 的目標是預測 time-to-failure（RUL），不是已確認的逐點異常標籤。遠端 cache 有 5 組 test／groundtruth／score 檔名，內容未讀。
5. 【推論】建議 MCM 為主來源、PSM 為條件式補群：若 60 個 MCM 檔可用，另加 PSM 的 25/26 個變數序列可提供最多 85 條單變量 channel streams；但 PSM 全部共用一個 system group，總數最多 10 groups（MCM 9 domains + PSM 1 system）。
6. 【推論】以上數量是文件／路徑層級上限，不是取得後合格數；須先通過 label-free 序列長度、有限值、時間戳／取樣間隔、來源分組與開發資料重疊檢查。PSM channels 不能當成獨立 groups 或獨立統計樣本。
7. 【事實】PSM 有分離的 `test_label.csv`，repo 聲明 sample data 為 CC BY 4.0；其時間標籤是 pooled system 層級，不是逐 channel 獨立標籤。
8. 【事實】VORAUS-AD 的文件描述以整段 robot run 為正常／異常樣本、授權為 CC BY-NC-SA 4.0，且資料量大；與逐點／短事件確認不匹配。
9. 【事實】PHM 2018 的資料使用權利及與 Seagate Soft Sensing 的來源獨立性仍未核定；其官方 challenge estimand 是 RUL，不能僅靠候選檔名視為本輪點異常標註。
10. 【事實】本文件先於本任務候選資料取得；正式取得後只保存原始數值可用檔，標註檔只原封保存與記 SHA-256，不讀取或用於篩選、偵測、評分、視覺化。

## 評選標準

先看來源是否與既有開發曝光相離、可追溯且能合法取得；再看是否能 label-blind 地形成至少 40 條可用序列及 10 個獨立 group、是否有適合時間序列異常偵測的時間點標註、事件粒度、樣本長度與取樣 metadata。群組以原始服務 domain、機台／工具或原始記錄為單位；同一設備的多感測通道不是多個獨立 group。團隊／資料集的平均數不能替代逐組盤點。

「來源在專案文件中被提及」與「已讀其資料／標籤」分開記錄。repo、遠端 cache 與模型預訓練語料的有限檢索不能證明全球未曝光；因此不宣稱模型或資料絕對未見過。

## 候選排名

| 排名 | 候選 | 來源數量與 group 單位（取得前預估） | 標籤／事件適配 | 曝光、權利與主要風險 | 判定 |
|---:|---|---|---|---|---|
| 1 | **Microsoft Cloud Monitoring Dataset**，固定 commit `6a07a53c2fac495fb6831811df4c980d6c04bd10` | Git tree 盤點為 60 個 CSV、9 個 domain；預估 60 條單變量序列、9 群。README／論文提 67 條，與 pinned tree 的 60 檔不一致。 | 文件描述為逐時間點二元異常標籤、真實服務／客戶端 telemetry；事件長度、無異常標籤檔案比例及每序列實際長度未知。`Label` 與 `TimeStamp,Value` 同 CSV，必須只按位元組抽取前兩欄，禁止解析第三欄。 | Stage 4 exposure registry 沒有 MCM 資料序列身分；本 repo 有來源稽核／文獻提及，不能再稱「repo 零提及」。遠端檔名掃描未找到 MCM 命名檔，但不是所有私人 cache 的完整審計。repo MIT 不足以單獨證明資料授權；公開預訓練暴露不能排除。 | **主選，附條件**；單獨未達 10 群。 |
| 2 | **PSM / eBay RANSynCoders** | 文件為 25/26 維 pooled server metrics；以整個 system 為一個 group，而非每 channel 一個 group。與 MCM 合併時，上限約 85 條單變量 channel streams、10 群（9 + 1）；channels 不是獨立統計單位。 | train、test、`test_label.csv` 分檔；標籤是 system 時間點標籤，不是 channel 專屬標籤；逐 channel 評分須將結果限制在同一 PSM group 彙整。事件長度未驗證，對短事件問題較弱。 | README 說 sample data 為 CC BY 4.0；repo／研究文件多次提及 PSM，但未找到本 repo 的原始 PSM 分數證據。來源／機台 cluster、私有 cache hash 與標註語義仍未知；不可稱為完全未曝光。 | **條件式補群來源**；與 MCM 合併前仍須通過 file/hash overlap gate，並事前接受 system-level estimand。 |
| 3 | **PHM 2018 Ion Mill**（遠端 cache 已有唯讀副本） | 官方 challenge 文件稱每個 sensor CSV 為一台 ion-mill tool；現有 cache 有 5 組 `*_test.csv`、`*_groundtruth.csv`、`*_score.csv`。以 tool 為群預估 5 群；這是多變量記錄，不把 sensor channels 當獨立群。 | 官方任務是預測 time-to-failure；`groundtruth` 為 TTF ground truth，`score` 對應 validation data。這與本輪逐點異常標註 estimand 不同；不因存在 groundtruth 檔就假定是 point labels。 | Stage 3 S3_DATA 報告明列未使用，但本地／遠端更完整歷史不能完全排除。資料授權未確認。與 Seagate Soft Sensing 有同一產業關聯；5 個 tool 也可保守合併成同一個 PHM family group。 | **不推薦本輪取得**；保留為不同 RUL 題目的候選。 |
| 4 | **VORAUS-AD** | 論文描述 100 Hz／500 Hz robot runs、不同任務／速度條件；公開資料約 1.1／5.3 GB。run-level 樣本多，但不能把相同 robot/task 的 run 當完全獨立來源。 | anomaly 標記主要為完整 run／sample 類別，非逐點事件標註；無法直接滿足本輪 point/short-event 確認需求。 | Stage 3 報告稱未使用；採 CC BY-NC-SA 4.0。資源、標註粒度與授權限制不利。 | **不推薦本輪確認**；可作另題的 run-level 研究。 |
| 5 | **Seagate Soft Sensing** | 一份 `sensor_data/anonymized.csv`；Stage 3 已使用兩個通道。 | 無法當獨立新確認資料。 | Stage 3 `manifest_conf3_semi.json` 記錄 `s_147`、`s_242`；兩者已被切段、渲染並進入合成介入流程。Stage 3 review 亦記錄早期輸出曾短暫顯示 label 欄。 | **排除：已曝光**。 |
| 6 | **SECOM** | UCI 靜態製程紀錄，多特徵、單筆產品級標籤；不是具連續時間戳的逐點時序。 | 不適用逐點異常定位。 | 標註為批次／產品狀態，來源與測量語義另有缺口。 | **排除：非時間序列**。 |
| 7 | 已讀 benchmark／受限來源（UCR、TSB-AD-U、NAB、Yahoo、NASA、SMD、SWaT 等） | 歷史 registry 與來源資格稽核已列曝光／同源或存取限制。 | 不可作本輪獨立確認。 | 與使用者 Stage 4 規則不符。 | **排除**。 |

## 決策與預先限制

1. **推薦取得順序：MCM（主）+ PSM（補群，附條件）**。MCM 提供單變量逐點標註；PSM 只計一個 pooled-system group，且需在評估中明確保留 system-level label estimand，不能把 channel 數當獨立樣本。
2. 數量上限為 60 個 MCM 單變量序列 + PSM 25/26 個 channel streams、10 群（9 domains + 1 system）。取得後要以**合格**數量重算；若 MCM 少於 40 條可用序列，或最終不足 10 個獨立 groups，便報告未達標，不用已曝光資料填補。
3. 若 PSM 的權利、群組／標籤語義或值域 overlap gate 不通過，不自動改用 PHM；先記錄未達標。PHM groundtruth 是 RUL 目標，不是本輪已核實的 point labels。
4. 本次取得只可讀數值欄、時間欄、檔名／路徑與文件 metadata。標籤檔不得解析；MCM 原始 CSV（含標籤欄）整份保存在封存目錄，只對前兩欄做不解析第三欄的 byte-stream 複製。PSM `test_label.csv` 只原封保存與算 SHA-256，不記標籤檔列數或統計。
5. label-free 完整性檢查只包括列數、值欄有限性／常數性、時間戳順序／間隔、序列長度和開發資料重疊。不得計算 anomaly count、事件長度、label ratio、偵測分數或繪圖。
6. 資料取得後仍須在解封前完成 source manifest、hash、方法／評估契約與 scorer freeze；本候選排名本身不是「已獨立」或「標註品質已驗證」的結論。

## Seagate 稽核記錄

- `stage3/agents/S3_DATA/manifest_conf3_semi.json` 記錄兩個 Seagate base：`sensor_data/anonymized.csv` 的 `s_147` 與 `s_242`；兩者均以值域／ACF 等 label-free 規則選段，之後被渲染成 21 個 view 並進入 fixture 實驗。
- `stage4/agents/S4_DATA/exposure_registry_v1.csv` 將這兩個 channel 登記為「原始數值讀取；已渲染」。
- `stage3/agents/S3_DATA/S3_DATA_REPORT.md` 與 `stage3/reviews/S3_REVIEW_R1.md` 記錄 Stage 3 沒用 Seagate 標籤挑段，但早期 `head -5` 輸出曾短暫顯示 label 欄；這不消除來源曝光。
- 遠端 cache 檔名／大小 inventory 顯示除 `sensor_data/anonymized.csv` 外還有 `time-series-1/2/3` 的 X 與 label 檔。本次沒有開啟這些 label 檔，也沒有把 Seagate 當候選取用。

## 歷史曝光與證據限制

- Stage 4 `exposure_registry_v1.csv` 收錄 1,890 個可追溯資料集／序列身分、14 個資料集鍵；其中沒有 Microsoft Cloud Monitoring、PHM 2018 或 PSM 的序列身分。這是可追溯曝光下限，不是「未曾碰過」證明。
- `research/` 文件搜尋找到 MCM／PSM 的候選資格與文獻討論；因此舊 `SOURCE_ELIGIBILITY.md` 對 MCM「repo 零提及」的表述應以本文件更正：**有 metadata／literature mention，未見本 Stage 4 registry 的資料序列曝光**。
- SSH 唯讀檔名掃描在 `~/datasets`、`~/vlm4ts_phase_r`、`~/core2612` 未找到名稱含 Cloud Monitoring／PSM 的資料檔；它不能發現任意改名資料、所有私人路徑、其他機器或預訓練語料。
- MCM 在 `TimeEval`／近期 cloud benchmark 中已公開使用；PHM 與 PSM 也廣泛發表。模型預訓練語料曝光皆無法排除。

## 來源

- Microsoft Cloud Monitoring repo 與固定版本：<https://github.com/microsoft/cloud-monitoring-dataset/tree/6a07a53c2fac495fb6831811df4c980d6c04bd10>
- Microsoft Cloud Monitoring 來源資格稽核：`research/ecause_2026_11_14/audits/SOURCE_ELIGIBILITY.md`（metadata-only；需遵守本文件更嚴格的封存流程）。
- PHM Society 2018 Ion Mill challenge：<https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2018-b/phm-data-challenge-6>
- eBay RANSynCoders / PSM：<https://github.com/eBay/RANSynCoders/tree/948e61eb579815ff2a6bce721332d8220d59ca47/data>
- VORAUS-AD：<https://github.com/vorausrobotik/voraus-ad-dataset>
- Seagate Stage 3 exposure：`research/core_synthesis_2026_12_02/stage3/agents/S3_DATA/manifest_conf3_semi.json`、`research/core_synthesis_2026_12_02/stage3/agents/S3_DATA/S3_DATA_REPORT.md`、`research/core_synthesis_2026_12_02/stage3/reviews/S3_REVIEW_R1.md`。

## 結論分級

### 【事實】

- MCM pinned tree 的 60 CSV／9 domain、PHM cache 的 5 組 test／groundtruth／score 檔名、PSM 分檔與 Seagate Stage 3 曝光，均由既有 metadata／報告支持；本文件沒有讀取這些候選的標註內容。
- PHM Society challenge 說明將 `groundtruth` 用於 TTF prediction scoring，並將 score 檔列為 validation data；因此 PHM 不能僅依檔名當成逐點異常標註來源。
- 本文件只根據來源文件、歷史 manifest／報告、遠端路徑與 byte-size inventory 形成；它不報告候選資料的 label-free 實測長度、取樣率、數值重疊或可用事件長度。
- 撰寫本文件時，尚未開始本任務的候選資料下載／複製。

### 【推論】

- MCM 是第一優先的資料型態；若要達成至少 10 群，可由 PSM 提供一個 system-level group，但該來源僅適合明確標記的次要／system-level 分析。
- PHM 2018 雖有多個 tool group，卻是 RUL 任務標籤且授權未知，不能用來湊點異常確認組數。
- Seagate 因 Stage 3 已讀值與渲染，不可因先前未用標註就重新當獨立確認集。
- 文件／資料檔是否存在於 cache 不能代表標註暴露為零；只有之後的 label-free overlap audit 能提供本次可核對的值域重疊證據。

### 【假說】

- MCM 的不同 domain 可能提供足夠長度與取樣規律的服務序列，能形成主要的單變量確認資料。
- PHM 同一 challenge 下不同 tool 的數值序列或可作次要異質性 group，但其 fault／TTF 標註未必對應短促 point anomaly；結果可能只適合分開報告。
