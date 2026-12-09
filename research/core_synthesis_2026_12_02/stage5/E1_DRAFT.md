# E1-A 外部候選資格與契約草案

**狀態：DRAFT；未 commit／push。** 本文件凍結前，P5 不得開始任何模型訓練、開發指標或外部評分。本輪未計分；除合成 annotation 測試外，未執行 P5 模型。

日期：2026-12-09

## 決定摘要

| 候選 | E1 狀態 | 決定依據 |
|---|---|---|
| European ST-T Database (EDB) | **INELIGIBLE** | E1-A 已使訓練端已知 QTDB／LTSTDB／LTDB 同源群互斥；但在不解析 `.atr` 的限制下，無法驗證實際標記到 ST/T episode 的映射（資格 2）；個別訊號內容權利亦未確認（資格 5）。HMAC roster 與 signal-0 schema 核對只補足部分資格，不能替代這兩項。 |
| CARE to Compare v6 | **INELIGIBLE** | farm／EDP／DEV `Power` lineage 未閉合；設備獨立性、跨 farm 共通 channel/time 契約及狀態轉點標籤規則未證實。授權 metadata 不足以清除上游來源權利疑義。CARE aggregate exposure 尚待 owner adjudication，且不論其裁定為何，本次已有獨立未通過項。 |

沒有候選通過全部六項資格；E1-A 選擇結果為**不納入外部確認集**。不得用分數、事件數、有效標籤比例或模型效果改變候選資格。

## 1. P5 訓練端血緣排除

清單依 `groups_v1.csv` 的來源 family/stem metadata 與 `e21_list.csv` 配對；join 正規化為 basename、移除末尾副檔名、casefold。排除整個 source group，manifest 的 `name` 僅輸出遠端 custodian key 產生的 HMAC，不輸出原始序列名稱。

| 資料範圍 | 排除前 | 排除 | 排除後 |
|---|---:|---:|---:|
| E21 rows / groups | 523 / 391 | 12 rows / 10 groups | **511 / 381** |
| DEV-A rows / groups | 289 / 222 | 6 / 5 | **283 / 217** |
| DEV-B rows / groups | 234 / 169 | 6 / 5 | **228 / 164** |

DEV-A 沿用凍結的 P4 `fold_id`；DEV-B 沿用 P4 凍結 hash fold rule。

| Split / fold | 排除前 groups | 排除 groups | 排除後 groups |
|---|---|---|---|
| DEV-A 1–5 | 44, 45, 43, 44, 46 | 2, 0, 1, 1, 1 | **42, 45, 42, 43, 45** |
| DEV-B 1–5 | 28, 35, 39, 31, 36 | 1, 1, 2, 1, 0 | **27, 34, 37, 30, 36** |

來源族摘要：manifest 中 LTDB 9 groups（E21 命中 8）；QTDB-derived 2 groups（命中 2）；LTSTDB-derived 3 groups（命中 0）。交集後凍結排除 10 個 source groups、12 列 E21。此名單適用於 P5 全部訓練與開發評估，不改 P4 fold 或任何評估界值。

產物：
- `stage5/p5_training_lineage_exclusion_v1.csv`
- `stage5/agents/S5_DATA/build_p5_training_lineage_exclusion.py`

## 2. EDB 資格與完整契約

### 六項 gate

| E1 §7 資格 | 判定 | 證據／缺口 |
|---|---|---|
| 1. 與 P5 實際訓練資料及已暴露內容血緣互斥 | **通過（依 E1-A 實際訓練池）** | 上節整組移除可識別的 QTDB-derived、LTSTDB-derived、LTDB DEV source groups。EDB subject graph 為 90 records／79 groups；官方重複群與 record list join 後，一個官方範圍 ID 不在 record list，未補造節點。搜尋預覽曝光紀錄只有全庫 aggregate、無 record／subject 身分，owner 已接受，不作特定受試者排除。這一數量不同於 E1-A 原先約 78 群的預期；不把舊 graph 的單筆 reviewer-exposure flag 當成可識別的標註曝光單位。 |
| 2. 標註可依事前規則轉成逐點 label | **未通過** | `.atr` 僅下載並計算 SHA-256，不讀取／解析。已完成的 converter 僅接受 custodian-normalized synthetic NOTE marker；WFDB 通用格式不定義 EDB 的 ST/T aux-note 字串，實際 source-string mapping 未驗證。 |
| 3. 排除後至少 30 個獨立單位 | **數量 gate 通過；候選仍不合格** | 90 records／79 patient groups 中，有 **39 records、39 groups** 符合 canonical signal-0 schema，數量高於 30。尚未作 label-validity 排除；Gate 2、5 未通過，不能形成 eligible cohort。 |
| 4. 單通道／時間規則可 label-free 固定 | **39 筆通過 schema gate，其餘排除** | header-only 核對共 7 個 signal-0 schema classes（record counts：39、18、15、9、4、4、1）；canonical 類別 39 筆。90 筆的 record-line sampling rate／length 均為 250 Hz／1,800,000 samples；51 筆差異只在 signal-0 schema。通道固定為儲存順序第 0 訊號；comment/info lines 不輸出。範圍固定全長 `[0, 1,800,000)`，不裁切、不重採樣；其餘 51 筆 record 整筆排除。 |
| 5. 授權允許用途 | **未通過** | 既有 metadata 記錄資料庫授權為 ODC-By 1.0；個別 ECG signal／header content 的權利及本研究用途仍未確認。 |
| 6. 可用 HMAC 改名 | **技術上完成** | custodian 在遠端私有目錄產生 32-byte secret；roster 僅含 record/group HMAC。secret 不離開遠端 custody。 |

### EDB 若重新審查時的固定契約

- **統計單位：** patient subject group；同一 subject 的 records 不視為獨立樣本。subject group 依官方重複受試者關係合併。
- **channel：** signal index 0。只用不含事件資訊的 WFDB header record line 與 signal-0 schema 核對；不讀取或輸出臨床 comment/info lines。schema 不一致的 record 排除，並報告排除數。
- **範圍：** 每 record `[0, 1,800,000)` sample points，250 Hz（2 小時）；不按標籤裁切、不重採樣。
- **類別：** 只允許 signal 0 上事前映射的 ST 與 T episode；beat 類別不算正類。事件 interval 用半開區間 `[start,end)`；ST/T 重疊採二元 OR。跨 record 不延續 marker 狀態。
- **轉換例外：** 未配對 start 保守延伸至該 record 尾端並計數；未配對 end、非 channel-0 marker、非 NOTE marker、非白名單 aux note 與越界 marker 不產生正例，分別計數。實際 WFDB source string 到 normalized marker 的映射尚未驗證，因此本契約不能令目前資格 2 通過。
- **有效 record：** 解封後若全無正點或全無負點，依 prereg 排除該 record，所有方法使用同一有效集合；重新計算 patient n，需仍 ≥30。
- **改名：** 遠端 custodian HMAC-SHA-256；原始 ID 對照與 secret 留在 vault。
- **狀態：** 因 Gate 2、5 未通過，不執行 label-free signal preparation、模型開發或評分。

### 全長計算量（metadata-only 上限估計）

使用凍結的 `W=240`、stride `S=60`、reference cap `R=400`。以下 39 筆是 schema-only 候選上限，不代表 label-valid records：

| 固定範圍 | 每 record windows | 39 schema-matched records | 90-record 全庫上界 |
|---|---:|---:|---:|
| 全長 `[0,1,800,000)` | 29,997 | 1,169,883 forwards；最多 15,600 reference entries | 2,699,730 forwards；最多 36,000 reference entries |

39 筆時 query/reference-window pairs 約 467,953,200；90 筆全庫上界約 1,079,892,000。相應 encoder-only 線性估計分別約 6,167 秒（1.71 GPU 小時）及 14,231 秒（3.95 GPU 小時）。

39 筆全長共 70,200,000 points；90 筆全庫上界為 162,000,000 points。以每 pair 225×225 個 896 維 patch dot products 計，39 筆約 `2.12×10^16` MAC/token space；90 筆約 `4.90×10^16` MAC/token space，RAW 與 PCW 兩種空間約再乘二。單 record token tensor 約 24.2 GB（float32／一種空間），RAW+PCW 約 48.4 GB，尚未含 renderer／temporary arrays。

時間只外推 encoder forward：以既有 22,576 forwards／119 GPU 秒 throughput 計；不是端到端執行時間。pairwise search、rendering、PCW、I/O 與 chunked-memory overhead 未由該係數估計。不得因成本在看標籤後縮短時間窗。
三個 seeds 若共用凍結 token cache，不乘三；若每個 seed 重做 encoder，39-record schema-only 上限的 encoder 部分約乘三至 5.14 GPU 小時（90-record 全庫上界約 11.86 小時）。實際流程仍需 chunked implementation 與 resource gate。

## 3. CARE to Compare v6 資格與 custodian 審查

### 六項 gate

| E1 §7 資格 | 判定 | 證據／缺口 |
|---|---|---|
| 1. lineage／曝光閉合 | **未通過** | 既有 metadata 指出 farm/device lineage 尚未與 DEV generic `Power` family 完成互斥證明；部分 farm 的上游 EDP 關係尚未逐單位閉合。來源圖未能證明不重疊，依規則保守排除。 |
| 2. point-label contract | **未通過** | 允許看 schema 欄位結構，不看 table rows、label values 或事件位置。狀態欄／timestamp 轉 point-mask 的值域、unknown/conflict 規則未由 steward 封存。 |
| 3. 至少 30 個獨立單位 | **未證明** | Metadata 上限為 36 turbines、3 farms；沒有足夠證據證明 turbine 可作獨立統計單位並處理 farm 內相關性。不能把檔案數作 n。 |
| 4. 固定單通道／時間窗 | **未通過** | 尚未證明跨 farm 有共同實體 sensor、cadence、timestamp 與缺失處理契約；不得依 fault/status 時段選通道或時間窗。 |
| 5. 授權 | **未通過** | Zenodo metadata 記錄 CC BY-SA 4.0；其對上游 EDP-derived data、第三方內容及本研究衍生物的適用範圍未完成 legal sign-off。 |
| 6. HMAC | **未完成** | 候選未通過前不建分析用 asset roster；未把檔名、asset IDs 或 row-order 轉入本地。 |

### CARE 曝光與隔離

`CARE_EXPOSURE_LOG_V1.md` 記錄：廣泛搜尋既有候選摘要時，輸出曾顯示 dataset-level label-category counts。未出現 per-file／per-turbine／per-farm label values 或 event positions；未開啟 CARE payload/table rows。這違反「不看標籤分布」的隔離要求，尚待 owner adjudication；本 draft 不重述數字。CARE 無論如何因上述獨立 gate 缺口維持 `INELIGIBLE`，不再查看任何 label-related material。

CARE custodian schema audit 尚待遠端 ingress 完成；目前只下載封存檔，未讀取其中表格資料列。完成後只讀 header/schema，輸出不含原始欄名、檔名、標籤值或事件位置的 aggregate receipt，再補入本節。

## 4. Converter 與資訊隔離

`agents/S5_DATA/wfdb_st_episode_labels.py` 僅把已解析且已標準化的合成 Annotation 轉成點標籤；不讀 WFDB 檔案。6 項合成單元測試通過：ST/T 起訖、channel-1 排除、beat symbol 排除、open-start 尾端處理、record 邊界重置、非白名單／越界 marker。這些測試不表示已解碼或檢查 EDB annotation。

依據僅為 WFDB **通用格式文件**：header signal specification、annotation time/chan/aux-note 欄位及 NOTE marker 格式。未查閱 EDB dataset 文件。EDB custody 收到 90 records／270 WFDB files（487,662,449 bytes）；90 個 `.atr` 逐檔 SHA-256、不 parse。Header parser 只讀 record line 與 signal-0 schema line，排除訊號檔路徑及 data-derived initial/checksum 欄位，signal-0 描述只留遠端 HMAC；不輸出 comments。annotation hash manifest 與 secret 均留在遠端 custody。

## 5. 產物、限制與時序

- exclusion manifest：`stage5/p5_training_lineage_exclusion_v1.csv`；重建程式：`stage5/agents/S5_DATA/build_p5_training_lineage_exclusion.py`。
- EDB exposure：`stage5/agents/S5_DATA/EDB_EXPOSURE_LOG_V1.md`。
- CARE exposure：`stage5/agents/S5_DATA/CARE_EXPOSURE_LOG_V1.md`。
- WFDB converter 與合成測試：`stage5/agents/S5_DATA/wfdb_st_episode_labels.py`、`test_wfdb_st_episode_labels.py`。
- EDB 名冊與無原始 ID 的 schema receipt：`stage5/agents/S5_DATA/edb_p5_roster_v1.csv`、`edb_header_schema_public_v1.csv`、`edb_roster_receipt_v1.json`、`edb_ingress_receipt_v1.json`。
- EDB／CARE ingress 與 custodian-only schema tools：`stage5/agents/S5_DATA/*custody*.py`、`care_schema_audit_custody.py`；secret 與原始 payload 僅在遠端 `~/core2612/S5_DATA/{edb_custody,care_custody}/`。
- 本文件是 E1 草案，尚未簽核或 commit；在 owner adjudication 與 E1 commit 前，不開始 P5 開發計算。不得 commit/push 本輪變更。

通用 WFDB 格式參考（非 EDB 文件）：<https://physionet.org/physiotools/wag/header-5.htm>、<https://physionet.org/physiotools/wag/annot-5.htm>、<https://physionet.org/physiotools/wpg/wpg_30.htm>。
