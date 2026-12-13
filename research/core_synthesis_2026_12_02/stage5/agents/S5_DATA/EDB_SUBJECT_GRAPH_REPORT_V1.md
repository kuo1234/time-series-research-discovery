# S5_DATA｜EDB 受試者血緣閉合與 E1 gate 草案

日期：2026-12-09

範圍：依 `PREREG_S5_P5.md` §7 六項資格，建立 EDB record-to-subject graph、比較 LTSTDB 未配對來源的保守處理、評估 metadata-only 計算量，並列出 CARE custodian gate。**本輪未查看任何 ST 事件數量／位置文件，未讀 `.atr`／標註陣列，未下載訊號或標註 payload，未計分，也未開始 P5 開發計算。**

## 結論

- EDB 純 `RECORDS` 清單有 90 個 record。把官方重複受試者說明與清單 join 後得到 **79 個 subject groups**；官方範圍中的一個 ID 不在 record list，未建立該節點。
- 33 筆 EDB→QTDB record links 合併為 **30 個 subject groups**。另有一個已知 EDB→LTSTDB 同源受試者，且該受試者是先前搜尋預覽曝光的單位，排除。已證明的排除群共 **31 組**。
- 其餘 **48 組只是 confirmed-only sensitivity 候選，不是 lineage-clean cohort**。LTSTDB 尚有 9 筆 Pisa 同批記錄無法配對；UCR LTSTDB stem 與 TSB-AD-U LTDB 9 檔也沒有 EDB person-level join。依 §7「可能重疊保守排除」，**嚴格情境可認證 eligible = 0**。
- 若只排已證明重疊者，暫留 48 組；9 筆未配對 LTSTDB 記錄至多涉及 9 個尚未證明互斥的候選 subject groups。若它們各對應一位不同、原先未排除的 EDB 受試者，僅就這 9 筆的 count-only 情境會再排 9、餘 39 組；若有重複或落在已排除群，餘數會較高。由於無法指出是哪 9 組，且 UCR／TSB 的未閉合關係可能再減少，39–48 都不是可用名冊。
- **E1 建議：EDB `INELIGIBLE`（本次 metadata 證據狀態）；CARE to Compare `INELIGIBLE`（custodian gate 尚未執行）。** 目前沒有候選通過六項資格，P5 開發計算不得開始。E1 commit 後若有候選通過，依固定規則使用所有合格候選，不作候選間挑選。

## 1. EDB subject graph

### Graph 建立規則與計數

1. 【事實】純 record list 有 90 個 EDB record ID；僅用 record IDs 與官方已記錄的重複受試者群建立節點，沒有開啟 waveform、header 或 annotation 檔。
2. 【事實】七個官方重複群與 record list join 後大小為 **4、4、2、2、2、2、2**。第一個官方 ID 範圍內有一個 ID 不在 record list；不以缺席 ID 補出一筆記錄。其餘未列入重複群的 record 暫按 singleton 建群。結果 **79 群**，與官方 subject 總數相符。
3. 【事實】既有 `edb_qtdb_record_crosswalk_v1.csv` 有 33 個 EDB→QTDB direct record edges。合併重複受試者後，這些 edges 涵蓋 **30 群**；凡同一 subject group 任一 record 有 direct edge，整群排除。
4. 【事實】已知 EDB→LTSTDB shared-source edge 對應一群，亦為本次審查者搜尋預覽曝光的受試者。CSV 只標記 EDB record ID 與 exposure 狀態，**不含 header 文字**；整群排除。
5. 【事實】LTSTDB 文件說明有 10 筆 Pisa 同批來源記錄，但現有 crosswalk 只精確配對 1 筆，另 9 筆沒有 record-level EDB 對照。`edb_subject_graph_v1.csv` 將其餘 EDB 群標為 `POSSIBLE_OVERLAP`，不猜測 9 個受試者 ID。
6. 【事實】只以安全化 stems 摘要檢查本地 UCR manifest，沒有輸出含事件索引的原始檔名：
   - QTDB 類有 **2 個 normalized stems、1 個來源根**；該根沒有出現在本地 33 筆 EDB→QTDB direct-edge 清單，故沒有 EDB person mapping 可建立。此為「未匹配」，不是獨立性的證明。
   - LTSTDB 類有 **3 個 normalized variants、1 個來源根**；無法與任一 EDB subject 精確配對，標為可能重疊。variants 不當成三個獨立來源。
7. 【事實】TSB-AD-U LTDB family 有 **9 檔（8 Eva、1 Tuning）**。現有 metadata 沒有將這 9 檔逐一連到 EDB subject 的 record key；全部標 `POSSIBLE`，不渲染可能帶事件位置語義的 raw filename。

### 保守情境與數量

| 情境 | 操作 | 數量 | 判讀 |
|---|---|---:|---|
| A：排除所有可能來源（§7 正式 gate） | 先排 30 個 QTDB-linked groups 與已曝光／LTSTDB 同源的 1 群。若 9 筆未配對 LTSTDB 各對應一個不同、尚未排除的 EDB group，count-only 餘數為 39；若重複或落在已排除群則更高。但無法辨識要排除的群，且 UCR／TSB 也未閉合。 | **39–48 count-only；0 可認證** | 嚴格 row-level gate 不核准任何剩餘群，因未知連結可能對應任一候選群；39–48 不是可用名冊。 |
| B：只排已證明重疊 | 只排 30 個 QTDB-linked groups 與已曝光／同源的 1 群，暫留其他群；將所有未閉合來源關係保留為風險。 | **48 provisional groups** | 不是 §7 合格 cohort。9 筆未配對 LTSTDB 至多再涉及 9 個不同 group；若 9 筆各影響一個不同剩餘群，count-only 餘數為 **39**，若重複或落在已排除群則較高。目前無法辨認那些群，且 UCR／TSB 未證明是這 9 筆的子集。 |

`edb_subject_graph_v1.csv` 每筆一列，欄位含 EDB record ID、subject group、QTDB/LTSTDB/UCR/TSB relation、搜尋預覽 exposure，以及 A/B 兩種 eligibility 狀態和排除原因。scenario B 標為 `PROVISIONAL_ONLY`，不可當成已核准名冊。

## 2. 依 P5 §7 六項資格逐項判斷

| §7 資格 | EDB | CARE to Compare |
|---|---|---|
| 1. DEV／Stage 4–5 lineage 閉合；可能重疊與已曝光單位排除 | **未通過。** 已排 QTDB 30 群及預覽曝光群；LTSTDB 9 筆、UCR LTSTDB root、TSB-LTDB 9 檔未能完成 person-level join。 | **未證明。** Custodian 必須對 turbine、farm、原始 EDP lineage 及 DEV generic `Power` family 建 source graph；任何不能排除的來源都保守排除。 |
| 2. 逐點／區間標註可依事前規則轉為 point labels | **未通過 E1 gate。** 本輪不讀 ST 事件資訊；需由 steward 提供不向分析者揭露標註內容的 label-conversion 規格，並在 E1 凍結事件類別與 interval-to-mask 邊界規則。 | **未證明。** Custodian 須證明狀態／事件 metadata 可用固定規則對齊時間點，並交由 steward 封存轉換；不檢視資料列或標籤值。 |
| 3. 排除後至少 30 個獨立單位 | **未通過。** strict 可認證數為 0；confirmed-only 的 48／最多 39 是 sensitivity，不是合格 n。 | **未證明。** Gate 需去重後至少 30 個可辯護的設備／系統單位；不得以檔案、事件或重複測量補數。 |
| 4. 單通道及時間窗可 label-free 預先固定 | **尚未通過。** 可提議固定 signal-channel 順序第 0 通道，但須由 custodian 以不含事件資訊的 schema metadata 證明跨記錄順序一致；未證實前不算已定 selector。時間可按 sample index 固定，全長計算代價需先處理，不能看標籤後縮窗。 | **未證明。** Custodian 需確認可跨納入 farm 固定同一實體量／channel selector、cadence、缺失處理與 sample-index window；若無可比 schema，標 INELIGIBLE。 |
| 5. 授權允許用途 | **未通過。** ODC-By 1.0 是 database license；個別 ECG signal／clinical header content 權利仍需確認。 | **未確認。** 需確認 CC BY-SA 4.0 的資料適用範圍、衍生／研究用途，以及上游 EDP 資料與其他第三方內容權利。 |
| 6. HMAC 改名並移除路徑標籤語義 | **尚未執行。** 僅可在獨立 custodian ingress 產生 opaque IDs；已預覽曝光的 subject 不可藉改名恢復 blind。 | **尚未執行。** Custodian 須先取得封閉檔案清單，在 ingress 移除檔名、目錄、事件類別與排序線索，再交 opaque manifest。 |

**候選狀態：EDB `INELIGIBLE`（目前 gate）；CARE to Compare `INELIGIBLE`（尚待 custodian gate）。** 狀態只可在 E1 寫明證據並 commit 前變更；本輪不啟動 P5 開發或任何候選 label-free signal preparation。

## 3. EDB 全長評分的 metadata-only 計算量

### 窗數、forward 與 reference

依 `stage4/agents/S4_MAIN/lab.py`：`W=240`、`S=60`，`starts_of` 以 60 點 stride 排窗並補最後一窗覆蓋尾端。依 `stage5/agents/S5_P4/s5_p4_external_prepare.py`：reference cap `R=400`；`e20_equal_count.py` 對每個 query/reference window 比對 15×15 token grid，再算 k3 與 x30。

| 固定時間範圍 | 每筆點數（250 Hz） | 每筆窗數 | 90 筆總窗數／encoder forwards | encoder GPU 時間線性估計* |
|---|---:|---:|---:|---:|
| 前 40,000 點 | 40,000（160 秒） | 664 | 59,760 | 約 315 秒（5 分 15 秒） |
| 固定前 30 分鐘 `[0, 450000)` | 450,000 | 7,497 | 674,730 | 約 3,557 秒（59 分鐘） |
| 全長 2 小時 | 1,800,000 | 29,997 | 2,699,730 | 約 14,231 秒（3.95 GPU 小時） |

全長資料共 **162,000,000 個 sample points**。`R=400` 時，每筆最多取 400 個 reference windows，90 筆合計最多 **36,000 reference-window entries**。每個 query 最多比較 400 個 reference windows；x30 是取 `ceil(0.3 × allowed_references)` 個最近距離做平均，因此在 400 個 allowed references 時約取 120 個，不是固定取 30 個。實際 allowed 數會因 overlap exclusion 略低於上限。

以 P4 的 all-patch comparison 估算：

- 90 筆全長共有約 **1,079,892,000 query/reference-window pairs**（單一 token space）。
- 每個 pair 比較 225 個 query patches 與 225 個 reference patches，約 **54,669,532,500,000 個 896 維 dot products／token space**，相當於約 **4.90×10¹⁶ multiply-accumulates／token space**；RAW 與 PCW 兩種 space 都計算時約再乘二。
- 單筆全長 query tokens 為 `29,997×225×896`；轉為 float32 約 **24.2 GB**。若同時保留 RAW 與 PCW float32 tensors，host working set 約 **48.4 GB／record**，尚未計入 renderer、distance batches、temporary arrays 與其他程序。需 chunked implementation，不能假設整筆無成本放入記憶體。

### GPU 時間估計的界線

- 使用者提供的參考為 **22,576 forwards／119 GPU 秒**。這正好等於 34 筆、每筆前 40,000 點、每筆 664 個窗口；以該 throughput 線性外推得到表中的時間。
- 此估計是 encoder-forward 的粗估，不是全流程 wall-clock／GPU 時間。現有 ledger 的 `n_forward` 計數對應影像 encoder forwards；上面的 kNN pairwise comparison、PCW transform、renderer、host memory、I/O、分數模型與資料格式轉換**沒有可由 119 秒推出的可靠時間係數**。因此 full length 的 end-to-end GPU 時間可能明顯高於 3.95 GPU 小時，不能承諾完成時間。
- P5 的三個 seeds 若共用凍結 token cache，不應簡單把 encoder 時間乘三；如果每個 seed 重做 encoder，則 encoder 部分約再乘三。實際快取契約要在 E1 寫明。

### 時間範圍與 label-free 可定義性

- **前 40,000 點：** 與 P4 A1 的評分範圍最一致、計算最省，但只涵蓋 160 秒。只靠 metadata 不可能知道此區段是否同時有正／負標籤；若解封後某筆不符合指標可定義性而須排除，unit n 可能低於門檻。
- **固定 30 分鐘 `[0,450000)`：** sample-index 固定、250 Hz 下同為 30 分鐘，計算約為全長四分之一；比 40,000 點保留更多時間上下文，但仍不能保證該區段可計分。
- **全長 `[0,1800000)`：** 最能避免按事件位置裁切，建議作為 E1 的首選時間範圍；需先完成 chunked label-free pipeline 與 resource feasibility review。若做不到，不得在看標籤後改為 30 分鐘或前 40,000 點；只能在 E1 commit 前固定另一段 sample-index 範圍，否則 EDB 維持 INELIGIBLE。
- 三個範圍都必須在 E1 前固定。指標可定義性只能由 label steward 在 freeze 後檢查；可能排除記錄／受試者，須報告排除數並重驗 ≥30，不得用標註位置挑範圍。本報告未查詢或列出任何 ST 事件數量或位置。

## 4. CARE to Compare：custodian gate（只列需求，本輪未執行）

| P5 §7 資格 | Custodian 必須提交的 metadata 證據／gate |
|---|---|
| 1. lineage／曝光 | 對每個 turbine 建 `farm → asset → source files → upstream source` 圖；核對 Stage 4/5 exposure、DEV generic `Power` family 與 EDP upstream；將重複資產、重複資料及可能同源單位整組排除。無法關閉的邊標 possible overlap 並排除。 |
| 2. point-label contract | 只由 custodian/steward 定義可接受的狀態／事件欄位、timestamp alignment、端點規則、未知／衝突值處理及 point-mask 轉換。分析區不得看原始 status/event 欄、事件說明或檔名。 |
| 3. ≥30 units | 先按 lineage 去重，再證明至少 30 個彼此可辯護的獨立設備／系統；說明 turbine 是否可視為獨立單位，以及 farm 內相關性如何處理。若只能把 farm 當單位且不足 30，直接 INELIGIBLE。 |
| 4. label-free channel/time | 以 schema-only 欄位清單核實候選實體 sensor、跨 farm 語義、取樣 cadence、時間戳與缺失處理。E1 指定 deterministic channel selector 和固定 sample-index／時間窗；不可按 fault/status、分數或表現選 sensor/segment。無法訂共同或可分層但預先固定的契約則排除。 |
| 5. rights | 確認 CC BY-SA 4.0 適用範圍、資料及衍生結果使用條件、上游 EDP 及第三方內容權利；保存 release/version、來源、citation 與 legal sign-off。 |
| 6. HMAC | 在 ingress 使用 custodian 獨立 secret 做 HMAC-SHA-256；移除檔名、目錄、asset/source IDs、event/status 語義與 row-order 線索。反向對照留在隔離 vault，分析區只有 opaque IDs。 |

本輪沒有查 CARE 新文件、打開檔案清單或 payload、解析欄位、執行 source graph 或 HMAC。**E1 狀態建議為 `INELIGIBLE`，理由是 custodian gate 尚未執行**；不能以先前 metadata 所示的 turbine/file 數直接宣稱通過資格。

## 5. E1 契約欄位草案

這是供 E1 填寫與簽核的 draft，不代表任何候選已 ELIGIBLE。若條件未證實，E1 應明列 `INELIGIBLE` 和證據缺口；不能空白默認合格。

| 候選／狀態建議 | 通道（label-free） | 時間範圍（sample index） | 標籤轉換規則（先寫規則、封存值） | 統計單位 |
|---|---|---|---|---|
| **EDB — INELIGIBLE（目前）** | 提案：signal-channel 順序第 0 通道；必須由 custodian 以不含事件資訊的 schema metadata 證明所有納入記錄順序一致，否則排除。 | 首選草案：每筆全長 `[0, 1,800,000)`。若 E1 前的 label-free resource gate 不能支持全長，不得標後縮窗；須在 E1 commit 前另選固定區間，否則維持 INELIGIBLE。 | 由 steward 將 E1 預先列明的 ST/T 事件類別區間映射為 `[start,end)` point mask；明定重疊、未知、缺失與其他 annotation 類別處理。這些類別規格本輪未查閱，需 custodian 在不提供事件數量／位置的前提下確認可執行性。 | 病人；同病人多 record 合併為同一 unit，record-level metric 依固定規則等權聚合至 patient-level。 |
| **CARE to Compare — INELIGIBLE（custodian gate 尚未執行）** | 尚未指定。Custodian 必須先證明可按 schema 固定一個共同實體量與 deterministic selector；跨 farm 無可比 selector 即排除。 | 尚未指定。Custodian 先核實 cadence，再由 E1 固定對所有納入資產一致的 sample-index／時間範圍；不得按狀態或 fault 時段裁切。 | 尚未指定。Steward 需把預先允許的 timestamp status/event class 轉為 point mask，凍結端點／未知值／衝突值規則；分析者不接觸原欄或文件路徑。 | 首選 turbine/device，但需證明跨 turbine 的獨立性並保留 farm strata；若可辯護單位只能是 farm，依 ≥30 gate 判 INELIGIBLE。 |

## 證據範圍與時序

- EDB record list：`https://physionet.org/files/edb/1.0.0/RECORDS`（本輪僅請求此純 record-ID 清單）。
- 本地關係：`stage5/agents/S5_DATA/edb_qtdb_record_crosswalk_v1.csv`、`stage4/data_manifests/groups_v1.csv`（UCR stems 僅以安全化 aggregate 方式讀取，未輸出原始事件索引路徑）。
- 契約／程式：`stage5/PREREG_S5_P5.md` §7；`stage4/agents/S4_MAIN/lab.py`；`stage4/agents/S4_MAIN/e20_equal_count.py`；`stage5/agents/S5_P4/s5_p4_external_prepare.py`。
- **E1 尚未由本輪撰寫／commit。** 等 E1 對 EDB、CARE 各自寫出 `ELIGIBLE`／`INELIGIBLE`、六項證據與契約欄位並 commit 後，才可依 P5 時序開始開發計算。本輪未 commit/push。
