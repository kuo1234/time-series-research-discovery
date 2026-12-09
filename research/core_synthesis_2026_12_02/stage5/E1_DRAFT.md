# E1 執行摘要：EDB E1-B／C／D

**狀態：E1-D metadata 判讀已完成；custody 名冊重產與 SHA 收據仍待遠端環境。** 本文件不代表 roster 已重產，也不授權真實解封。

## 決定摘要

| 項目 | 狀態 |
|---|---|
| EDB E1-B：固定第 0 訊號、全長 schema gate、lead-class HMAC | 契約／本機程式已更新；遠端 roster 尚未重產 |
| EDB E1-C：45 段標籤與 record×segment×method score receipt | 本機 custody 工具已更新；僅合成測試 |
| EDB E1-D：歷史曝光與 lineage | 具體可辨認群採保守排除；未閉合的個人層級關係使外部結論固定為 **`TRANSFER_EDB`**，不得稱獨立確認 |
| CARE to Compare | 維持停止；本輪未進行 CARE 工作 |
| 真實 EDB 解封 | **禁止／未執行**；未讀取或解析任何真實 `.atr` |

正式依據為 `PREREG_S5_P5.md` 的 E1（`bcad240`）及 E1-C／E1-D／P-REF-A 修正（`d91d0e4`）。本輪沒有 commit／push。

## 1. E1-D 歷史曝光核查（僅 metadata）

### (i) 與 P5 實際訓練資料互斥

- E1-A 的凍結名單將 **12 列／10 組**從 P5 訓練與開發池移除；P5 池因此為 511 列／381 組。
- 這 10 組含 8 個 LTDB 來源組及 2 個 QTDB-derived UCR 來源組。E1-A 可證明這些具體訓練組已移出本輪 P5 池，但不會消除更早的 Stage 3／4 方法選擇曝光。
- 現有 EDB crosswalk 沒有將 UCR／LTSTDB／TSB-LTDB 的全部來源關係逐人閉合；因此不能把訓練端排除誤寫成整個研究歷史都互斥。

### (ii) 與歷史方法選擇資料互斥

- **Stage 3：** `manifest_conf3_ucr.json`／`S3_DATA_REPORT.md` 的 CONF3_UCR 共 29 個 UCR cases，其中含一個 LTSTDB-root case（`ltstdbs30791ES`）。目前沒有此 root 到 EDB 個別受試者的可用 crosswalk。
- **Stage 4 及 R1–R6：** `groups_v1.csv` 將 QTDB／LTSTDB UCR roots 連到 **5 個來源組**（10 個 UCR Archive rows，另有 10 個 TSB-linked rows）；其中 4 組在 DEV-A、1 組在 DEV-B。`exposure_registry_v1.csv` 記錄這些組曾進入 P3 UCR-WSD 等研究輪次；選擇清單的直接 group-ID 對照為 E5 0 組、E12 1 組、E13 1 組、E21 2 組。R1 另確認 PROTO-12 實際用於方法選擇，且涉及 DEV-B UCR 組。
- 上述資料都沒有精確連回 EDB 個人。故已知曾用來源家族，但不能聲稱歷史方法選擇與 EDB 受試者完全互斥。
- Stage 2 的 repo-local 搜尋未找到這些 exact source stems；Stage 1 在目前工作樹沒有可供逐檔核對的對應目錄。這是檢索範圍的限制，不是「從未曝光」的證明。

### (iii) 未閉合來源關係與具體排除

既有 EDB graph 有 90 records／79 subject groups。只按 graph 的明確關係，並以整個 subject group 為單位：

| 具體排除理由 | Records | Groups |
|---|---:|---:|
| EDB→QTDB 已知 lineage；對曾使用的 QTDB-derived UCR roots 作保守可能重疊排除 | 38 | 30 |
| 已知 reviewer-preview exposure group | 1 | 1 |
| **合計** | **39** | **31** |

第一列代表「來源關係已知、對應到歷史上已用的哪一個 UCR record 尚未證實」，不是宣稱 30 組都曾逐一進入模型。為避免把可能同源者當成乾淨個案，整組排除。上述兩類不重疊。

目前不能定位到特定 EDB group 的關係包括：LTSTDB 其餘 9 筆 Pisa 同批來源記錄、UCR 的 QTDB／LTSTDB roots，以及 TSB-AD-U 的 LTDB 9 檔。它們沒有足以完成 EDB 個人層級 join 的 key；不猜測受試者、不對 48 個未排除群任意分派 lineage。這個缺口觸發 **`TRANSFER_EDB`**：任何後續結果只可稱跨資料集轉移測試，不是獨立確認。

沿用既有 E1-B signal-0 schema 結果（90 筆皆為 250 Hz／1,800,000 點），套用上述 39 筆／31 群具體排除後，預期 roster 為 **51 records／48 groups**。這是既有 metadata 的計數，不是新產生的 HMAC roster 計數；最終值必須由 custody 重產與 receipt 核實。

## 2. 凍結的 EDB 契約

- 第 0 訊號；不按導程名稱排除。lead class 只以 HMAC 作為描述性分層。
- 250 Hz、1,800,000 點；不裁切、不重採樣。
- 每 record 切成 45 段，每段 40,000 點，`[k×40000,(k+1)×40000)`。
- 每段獨立計分與正規化；標籤輸出為 record×segment。段級無正例／無負例的共同有效性由評估器對所有方法一起判斷、排除並計數；unseal 不依標籤內容篩段。
- annotation 結構錯誤時整 record fail-closed 排除並計數。
- score receipt 必須精確涵蓋 eligible record×45 segment×13 method 矩陣；roster SHA、annotation map、converter、unseal code、所有 score 檔及 GitHub 凍結 commit 上的 receipt bytes 均需驗證。
- 若 roster 仍為預期的 51 筆，score matrix 預期為 **29,835 rows**；實際 score receipt 必須與重產後 roster 精確相符。

## 3. 實作、測試與阻擋

- `build_edb_roster_custody.py`／`unseal_edb_p5_after_score_freeze.py` 現在將 30 個 QTDB-linked groups 與 1 個 preview-exposed group 整組排除，預期 formal roster 為 51／48；未加入未知個人關係的猜測性排除。
- unseal 輸出每筆結構合格 record 的 45 個 NPZ segment labels，帶 segment index／sample bounds；ledger 明示 `TRANSFER_EDB`。
- 在沒有網路或真實資料的合成測試中驗證：GitHub receipt bytes SHA、tampered／missing receipt、score-file 缺失、roster SHA 不符、record×segment×method 缺列、segment 標籤切片及 label-structure fail-closed。
- 20 個解封／converter 合成測試通過；`py_compile` 與 `git diff --check` 通過。
- 預期遠端路徑 `~/core2612/S5_DATA/edb_custody`、HMAC key 與 header schema 均不存在；因此尚無符合 E1-B／D 的新名冊 SHA 或新 roster receipt。repo 內舊 `edb_p5_roster_v1.csv` 是不同 schema，舊 receipt 記錄 0 eligible，不能作本版名冊或 score gate。沒有已推送的 score-freeze receipt；真實 EDB 解封仍被阻擋。

## 4. 交付位置

- 正式契約與修正：`PREREG_S5_P5.md` §7。
- lineage metadata：`agents/S5_DATA/edb_subject_graph_v1.csv`、`edb_qtdb_record_crosswalk_v1.csv`、`stage4/data_manifests/groups_v1.csv`、`dev_split_v1.csv`、`exposure_registry_v1.csv`。
- Stage 3／4 使用證據：`stage3/agents/S3_DATA/manifest_conf3_ucr.json`、`stage3/agents/S3_DATA/S3_DATA_REPORT.md`、`stage4/reviews/S4_REVIEW_R1.md`。
- custody 工具及合成測試：`agents/S5_DATA/build_edb_roster_custody.py`、`unseal_edb_p5_after_score_freeze.py`、`test_unseal_edb_p5_after_score_freeze.py`。

本摘要不包含原始 EDB record／subject IDs、annotation 內容或真實標籤。下一個必要 gate 是在授權的 EDB custody 主機重產 HMAC roster 與安全 receipt；在此之前不建立真實 score receipt、不解封、不做 CARE 工作。
