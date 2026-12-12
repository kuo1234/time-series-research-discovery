# Stage 4 data manifests

本目錄把第一部分的來源分組、DEV split 與歷史曝光 registry 複製到共用路徑；原始檔仍保留在 `agents/S4_DATA/`。複製檔逐位元組相同，以下 SHA-256 同時可用來核對兩處版本。

`provenance_v1.csv` 是後續明確要求新增的來源 provenance 盤點，涵蓋 UCR、TSB-AD-U、Yahoo S5、NAB、INCART 與 MCM。只使用公開來源文件及檔名／metadata；crosswalk 不足處保留為混合或未能判定，沒有讀取任何標註內容。

| 檔案 | 內容／主要欄位 | 資料列（不含標頭） | SHA-256 |
|---|---|---:|---|
| `groups_v1.csv` | 每條 UCR／TSB 序列的 `series_id`、來源家族、`group_id`、來源路徑、長度、數值 hash、分組證據與對應成員 | 1,120 | `24bc7a86fbdbeb32b117414389cd330461086b15b5dc476abbf74c877620fa29` |
| `dev_split_v1.csv` | 每條序列的 `group_id`、`group_family`、DEV-A／DEV-B 與可重播 split hash | 1,120 | `c01e17421b4c6918577c10fe20db4872e409c1f2fb2ad55283af8f96d8a15573` |
| `exposure_registry_v1.csv` | 歷史資料集／序列身分、研究輪次、曝光狀態、證據路徑與註記 | 1,890 | `6b84def7d9706650c00c35460e43044a7de0923779f670dfb04126deac476619` |
| `provenance_v1.csv` | 來源群／benchmark 子族群、異常來源分類、時間軸/取樣、異常語意、證據 URL 與限制 | 97 | `17fcf7a0c5373385dc2d8bde598e453fe6aa84a045f5c60d4febb11909f8bbea` |

## 分組與 split 規則

- `groups_v1.csv` 涵蓋 UCR 2021 的 250 條序列及 TSB-AD-U 的 870 條序列。值比對只讀 UCR 數值及 TSB 的 `Data` 欄；跨來源連通的 45 個群包含兩側各 238 條序列。
- `group_id` 表示來源連通群；`group_family` 是分層切分所用的來源家族。成員路徑、數值匹配證據及 `corresponds_to` 只作來源稽核，不是標註。
- Split seed 固定為 `S4DEV|20261206`。在每個 `group_family` 內依 `SHA256(group_id + "|" + "S4DEV|20261206")` 排序，前 `floor(0.60 × 群數)` 指派 DEV-A，其餘 DEV-B；群數至少 2 時確保兩邊都有群，singleton 留在 DEV-A。同一 group 不跨 split。
- 結果為 DEV-A／DEV-B 各 379／266 群；UCR 序列 121／129，TSB-AD-U 序列 488／382。DEV-B 仍是開發資料，不是獨立確認集。
- `exposure_registry_v1.csv` 的曝光狀態可以重疊；registry 未列出某身分不代表從未接觸。細節與歷史盤點限制見 `agents/S4_DATA/S4_DATA_REPORT.md`。

## 已存在的 BENCH 序列清單

`dev_series_v1.csv` 在本次複製前已存在，本次未修改。它是 Stage 4 BENCH 的 1,120 條輸入清單（UCR 250、TSB-AD-U 870），含 `T`、`train_end`、事件數與事件長度摘要、數值 hash 等欄位；它不是上述 1,120 列的來源分組表，也不等同 900 條 `--unique-only` 執行範圍。該表屬已曝光的開發資料 manifest，不能作新確認集。

- SHA-256：`3ae502adbe19f7bc30ff7bf1d9e54b2bde1a272ca05a6052e7cfa1a8112f7616`
- 來源：`harness/s4_data.py`；規格見 `harness/HARNESS_API.md`。
- 先前以不覆寫方式新增三份 S4_DATA 複本，沒有覆寫既存的 `dev_series_v1.csv`；本次另新增 provenance manifest，並依明確整合要求以不覆寫方式複製到本目錄。
