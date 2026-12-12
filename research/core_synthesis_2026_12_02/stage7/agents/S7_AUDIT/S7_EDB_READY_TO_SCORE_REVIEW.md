# EDB `READY_TO_SCORE` 程式審查（S7_EDB_READY_TO_SCORE_REVIEW）

審查日期：2026-12-11。依據：`PREREG_S7_EDB.md` §6 第 5.5 點、§7 第 7 點與修正案 S7-EDB-A1／A2／A3；`stage5/reviews/S5_REVIEW_R11.md` §6、§10。
審查對象：`stage7/agents/S7_EDB/` 於 HEAD `efc8a7e` 的內容（工作樹乾淨，無未 commit 的修改）。以下路徑都以 `research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/` 為根；`PREREG`＝`stage7/PREREG_S7_EDB.md`。

## 0. 範圍與做過的事

- **只讀**。沒有執行 exporter、orchestrator 或 evaluator 的任何入口；沒有開啟任何 EDB 標註、標籤或訊號；沒有 ssh；沒有修改其他檔案；沒有 commit／push。
- 讀過：orchestrator、evaluator、converter、exporter、MDD CLI、`run_s7_edb_audit.py`、`test_s7_edb_preparation.py`（16 項）、凍結收據、sanitized 收據鏈、授權檔、稽核摘要、`stage4/harness/s4_metrics.py::evaluate_one` 的窗長取得方式。
- **做過的機械核對**
  - 用 `git show 6da9b33:./…` 取出 A1 凍結的 converter，SHA-256 開頭 `6f11505d`，與 A1 所記相符；與目前檔案做 diff（見 §Q6）。
  - 核對 core／codebook／稽核入口 3 個 SHA 與 A1 版逐一相同（`3fcc4f27`、`b71fa0b9`、`e905ecef`）。
  - 核對 evaluator、exporter、orchestrator、MDD CLI、測試檔的目前 SHA 與兩份凍結收據相符。
  - 以 `python3 -B -m unittest` 在本機跑兩個測試檔（不寫 bytecode）。結果是 **41 項中 40 項通過、1 項失敗**，見 S-2。
  - 讀取 sanitized 收據鏈與稽核摘要，只做欄位與 SHA 核對；用 orchestrator 自己的函式 `_read_roster`、`_group_pair_digest` 重算名冊與群摘要，與鏈中記載相符。

## 摘要

| 等級 | 項數 |
|---|---|
| 【嚴重】 | 2 |
| 【中】 | 10（M-1～M-8、M-10、M-11；M-9 空號） |
| 【輕】 | 8 |

**結論：`FIX_BEFORE_SCORE`。**

- 正面：A2 要求的各項資料流與規則多數已正確實作並有合成測試——2% 閘門在標籤之前、5% 閘門用 B0 與最終組合的聯集、分母是 INCLUDE 記錄中的可定義段、契約排除不補零、單位門檻用最後納入分析的群數、A3 的 converter 改動沒有動標籤規則。
- 擋住的原因：**orchestrator 在正式環境下不可能放行**（S-1、S-2），而且 R11 §10 清單裡幾項「機器核對」還停在自述欄位或欄位格式。這些都不是計分端接線，是現有工具本身的缺陷；修正會改變 orchestrator 的 SHA，所以需要一輪針對變更檔案的增量審查。
- 計分端接線（Q4）整體尚未實作；那是預期的缺口（依賴最終組合），列在 M-10，不是這次判 FIX 的原因。

---

## 1. 【嚴重】

### S-1【嚴重】GitHub 推送驗證是自我指涉，正式環境永遠通不過
`s7_edb_unseal_orchestrator.py:359-360, 422-423`

- `verify_github_pushed_receipt` 從**分數收據內部**讀 `github_commit_sha` 與 `github_path`，再要求 GitHub 上該 commit 的該檔案位元組**等於本機收據位元組**（`:422`）。
- 收據的內容包含「它自己所在 commit 的 SHA」；commit SHA 由 tree 決定，tree 包含這份收據的內容。這是不動點，實務上不可能成立。
- 所以真實流程只有兩種結果：本檢查永遠 `PrelabelGateError`（fail-closed，但等於沒有正式入口）；或有人注入一個替代 verifier（見 M-2），繞過這一關。
- 測試完全沒有觸及：`test_s7_edb_preparation.py:643-644` 寫入 `"b"*40`，`:719, :829` 以 lambda 取代 verifier；`verify_github_pushed_receipt` 本身沒有任何測試，連使用假的 `opener` 的測試都沒有。
- **建議修法**
  - commit SHA 放在收據**之外**：以獨立的「推送證明」檔（內含分數收據的 SHA-256 與 commit SHA；本身後續再 commit）或命令列參數傳入，並寫進 ledger。
  - 驗證：該 commit 存在；它是 GitHub 預設分支的祖先（現有 `compare` 邏輯可保留）；該 commit 的 `github_path` 檔案位元組等於本機收據；commit 時間早於 ledger 預約時間。
  - 補測試：以假 `opener` 跑完整條 `verify_github_pushed_receipt`，包含「位元組不同」「不是祖先」「HTTP 失敗」。

### S-2【嚴重】orchestrator 會拒絕已 commit 的真實 sanitized 收據鏈；測試現在有 1 項失敗
`s7_edb_unseal_orchestrator.py:688-701`；`test_s7_edb_preparation.py:176-230, 735-757`；`s7_edb_sanitized_receipt_chain_v1.json`

- `validate_prelabel_contract` 要求 `successful_audit.wrapper_sha256`（`:696`）。真實鏈的 `successful_audit` 沒有這個欄位；wrapper SHA 放在 `audit_tools.custody_wrapper_sha256`。我用 orchestrator 自己的 `SHA256_RE` 與同一條件跑過真實鏈：**不通過**。
- 測試的 fixture 自行造出符合 orchestrator 的欄位（`test…:176-230`），所以合成測試全過，真實收據卻不符：fixture 與真實產物的 schema 已經分岔。
- 實際後果：本機跑 41 項測試，`test_incomplete_sanitized_chain_stops_before_github_or_labels`（`:735-757`）失敗。原本它拿「當時仍不完整的公開收據鏈」當負例；收據鏈後來在 `efc8a7e` 補齊，它不再因「不完整」而失敗，改因 `wrapper_sha256` 缺漏而失敗，錯誤訊息與預期不符。
- 這也使兩份凍結收據中的「41 項通過」（`s7_edb_custody_evaluator_freeze_receipt_v1.json`、`s7_edb_signal_exporter_freeze_receipt_v1.json`）不再成立（現在是 40／41）；收據同時仍寫 `sanitized_receipt_chain_status: INCOMPLETE_…`，已過時（見 L-6）。
- **建議修法**
  - 讓驗證器依真實鏈的欄位（`audit_tools.custody_wrapper_sha256`）；不要為了遷就驗證器而改已 commit 的鏈。
  - 測試改為：（a）直接載入**已 commit 的真實鏈**並斷言通過（與真實名冊、群摘要核對）；（b）另寫一個刻意缺欄位的負例；（c）把「不完整」負例改成自造的 `status: INCOMPLETE` 鏈，不再依賴會隨 repo 演進的檔案。
  - 凍結收據的測試數與狀態在修完之後重寫。

---

## 2. 逐項回答

### Q1 orchestrator 是否以機器核對 A2 第 4 點？有沒有繞過路徑？

**已實作並機器核對（`validate_prelabel_contract`，`:466-769`）**

| A2 第 4 點條件 | 實作位置 | 狀態 |
|---|---|---|
| 第一次完整 DEV 判定 ≥ `POSITIVE_SMALL` | `:490-502`（`run_ordinal == 1`、`complete`、`classification ∈ {POSITIVE_SMALL, COMBINATION_EFFECTIVE}`） | 有，但**只檢查自述 JSON**（M-1） |
| 最終組合 ≠ B0 | `:503-508, 526-533`；分數收據的臂清單 `:229-238` | 有（`is_b0` 與臂名；自述） |
| 授權 V2 | `:627-642`；授權檔 SHA 綁在 readiness `:656` | 有 |
| 組合與依賴已凍結 | `:524-560`、`_verify_dependency_hashes :439-463`、角色 SHA 對現行程式 `:561-570` | 有，且嚴謹 |
| 分數收據已 push、以 GitHub SHA 驗證 | `:350-436, 755-760` | **無法通過**（S-1） |
| 一次性 ledger | `:772-802`；`O_CREAT|O_EXCL`；`:1139` | 有，但語義與 D-6 衝突（M-3） |
| 解封前後 hash | 前：`:1078-1112`；中：`:1177-1202`；後：`:1216-1262` | 有，涵蓋收據位元組、標籤檔、依賴、程式角色 SHA、分數與訊號輸入、GitHub 綁定 |

**順序（已核對）**：讀全部收據 → `validate_prelabel_contract` → `validate_score_preflight`（2%）→ 輸出路徑衝突檢查 → 預約 ledger（`:1139`）→ **之後**才呼叫載入標註的函式（`:1143-1150`）。標籤之前的所有閘門都在 ledger 預約之前，順序正確。

**繞過路徑**（程式層；CLI 沒有）
- **M-2【中】** `run_unseal` 公開簽名含 `github_verifier`、`annotation_loader`、`evaluate_one`、`expected_records`、`expected_groups`、`segment_count`、`segment_length`、`custody_root`、`repository`（`:1004-1014`）。任何呼叫端可以傳入假 verifier 與假 loader 來跳過 GitHub 核對、換掉資料來源、縮小名冊要求（`:1049-1056` 依 `expected_*` 關掉 production 名冊檢查）。CLI（`main :1379-1445`）沒有暴露這些參數，但「沒有任何路徑」不成立。建議：把可注入版本改成 `_run_unseal_for_tests`，公開的 `run_unseal` 不接受這些參數，並固定常數。
- **M-2b** `evaluator.evaluate_from_custody`（`s7_edb_custody_evaluator.py:994-1032`）仍是可匯入的裸入口：給它標籤收據與標籤檔就會計分，不檢查 ledger、不驗解封前後 hash。它不能自己產生標籤，所以不是讀標註的路徑，但繞過了 A2 第 4 點。建議刪除，或改成只在 ledger 已有 `UNSEAL_COMPLETED` 事件時才可用（同時是 D-6 的重算入口，見 M-3）。
- **M-2c** `converter.build_label_bundle`（`edb_s7_label_converter.py:104-255`）與 `_load_custody_annotations`（`orchestrator:805-875`）可被直接呼叫產生標籤。這是保管程序問題，程式碼層無法擋；保管人與建模端同帳號時（PREREG §6.5）靠權限與 ledger 補強（見 M-5）。

### Q2 2% 閘門、5% 閘門與 R11 的兩個反例

- **2% 閘門在讀取任何標籤之前**：是。`validate_score_preflight :208-337` 讀完 89×45×臂，檢查段集合完整（`_receipt_file_map :133-139`）、每個分數檔的 SHA 與長度（`:302-307`）、窗長範圍（`:272-274`）、來源訊號 SHA 綁定（`:270-271`）、檔案目錄與清單一致（`:313-314`）、逐臂宣告失敗率 ≤ 2%（`:323-326`）。呼叫位置在預約 ledger 之前（`:1101-1112`）。**符合。**
- **5% 閘門**：`evaluate_score_receipt :659-680`。分子是 B0 與最終組合兩臂失敗段的聯集（`:670-676`），分母是 INCLUDE 記錄中「同時有正例與負例」的段（`definable_segments`，`:573-582`），> 5% 判 `TRANSFER_BLOCKED_COMPUTE`（`:680, 906-907`）。留一法臂各自與 B0 取共同成功段（`pair_summary :682-750`），不影響主要對比的段。**符合 A2 第 2 點。**
- **R11 的兩個反例**
  - 「FINAL 有 2 段 NaN（4.44%）仍通過 5% 閘門」：`test…:708-733`；2 段 NaN 在 orchestrator 預檢被擋（`:308-309, 319-322`），且 ledger 與標籤路徑都沒有建立。通過。（evaluator 內部對非有限分數是 `ValueError`，不計入失敗，見 `:300-301`。）
  - 「B0 與 FINAL 各 2/45 不同段失敗，聯集 8.89%」：`test…:1377-1513`；斷言各臂 2/45、聯集 4/45＋留一法 33 段、狀態 `TRANSFER_BLOCKED_COMPUTE`。通過。
  - 另有 `test…:759-780` 測 `failed_arms` 超過 2%。
- 備註（L-1）：預檢對非有限值零容忍，比 PREREG §6.6／A2 第 3 點的「> 2%」嚴格；評分器必須把失敗段寫成 `failed_arms`，不能留下 NaN 陣列。邊界值（80／81 段）沒有測試。

### Q3 記錄層級 disposition 是否端到端接通？有沒有補零？

- **converter**：`build_label_bundle :104-255`。被排除的記錄只有 disposition 與 parser provenance，**沒有標籤檔**（`:186-195`，`continue` 在寫檔之前）；全域類別（`NEW_STYLE`、`AMBIGUOUS_CHANNEL`）與未知類別丟 `LabelContractBlocked`（`:164-176`）；總體閘門 20%／30 群（`:231-237`）；先寫到暫存目錄再 `os.replace`（`:149-153, 238`），失敗不留部分標籤。
- **evaluator**：`_label_dispositions :192-246` 檢查 `INCLUDE`／`CONTRACT_EXCLUDED` 與具名類別、parser provenance、計數一致；標籤只要求涵蓋 INCLUDE 記錄（`:493-497`）；排除記錄若出現標籤檔就拒絕（`:498-500`）；排除、單類段與計算失敗分開計數（`:534-537, 574-579, 659-665`）。
- **orchestrator**：`_validate_generated_label_provenance :888-909`、`_verify_label_files :912-961` 只對 INCLUDE 的記錄核對檔案清單。
- **端到端測試**：`test…:1215-1375` 走 converter → evaluator，含 AMBIGUOUS_NOTE_EPISODE、UNPAIRED_ST_START、無標記記錄、跨段事件，並斷言排除記錄的 token 不出現在輸出（`:1374-1375`）。**符合 R11-6D。**
- 缺口（見 M-11）：orchestrator 的成功路徑測試（`:782-878`）只有 30 筆全部 INCLUDE、0 筆排除；「含 CONTRACT_EXCLUDED 的記錄走完整個 orchestrator」沒有測。
- 備註：INCLUDE 但沒有任何第 0 訊號標記的記錄（稽核有 9 筆）會得到全零標籤，這是真實的「全正常」，不是補零；它只進單類段計數。

### Q4 EDB scorer 接線：未實作（列為缺口，不影響本次 FIX 的主因）

倉庫中沒有任何程式產生以下收據或執行以下動作：
1. **EDB 版串流計分器**：PREREG §3 與 §7 第 2 點要求以「分段輸入雜湊」取代 S4 artifact 的核對。現有 `stage7/agents/S7_P1/encode_s7_stream.py` 仍呼叫 `validate_s4_artifact_cohort`（`:392-395, 427-442`）；`stage7/agents/` 的其他目錄沒有 EDB 計分程式（以 grep `edb` 驗證，僅命中 `S7_P1` 的 b0 parity 報告）。
2. **兩個獨立程序的位元重現檢查**（PREREG §7 第 2 點，2–3 段合成或非 EDB ECG 樣段）：沒有實作。
3. **分數收據 `S7_EDB_SCORE_RECEIPT_V1` 的產生者**：evaluator 與 orchestrator 只消費它；沒有生成器。
4. **最終凍結收據 `S7_EDB_FINAL_FREEZE_RECEIPT_V1`、DEV 資格收據 `S7_EDB_PREUNSEAL_ELIGIBILITY_V1`、保管邊界收據 `S7_EDB_CUSTODY_BOUNDARY_V1`** 的產生者：同樣只有消費端。
5. **B0 與 DEV pilot 一致的 SHA 核對**：`final_freeze.scorer.b0_compatibility_status` 只是自述字串（`orchestrator:615-625`），沒有連到 `S7_P1/b0_parity.json` 的產物。
6. 窗長：PREREG §3 M-1 要求由建模端在分數凍結時以 `find_length_rank` 計算；orchestrator 只檢查範圍（`:272-274`），產生者不存在。

**M-10【中】** 上列是依賴最終組合與 scorer 的預期缺口，要等組合凍結之後才能審。第二輪 `READY_TO_SCORE` 需要檢視：EDB 計分器程式、這四種收據的產生者與其測試、位元重現檢查結果。

### Q5 保管邊界

- **exporter 從不開 `.atr`**：就程式碼而言成立。`s7_edb_signal_exporter.py` 只讀 `.hea`（`_header_dat_files :65-105`，檢查每個訊號檔都是本地 `.dat`），訊號走 `wfdb.rdrecord(channels=[0], physical=True)`（`:135-140`）；沒有 `rdann`、沒有 `.atr` 字串；匯出收據禁止目錄含 `.atr` 或 `.hea`（`write_export_receipt :219-220`）；收據必須涵蓋完整 89×45，並與實際目錄逐檔核對（`:188-218`）。
- **M-6【中】** 證據只有靜態字串檢查：`test…:361-368` 只斷言原始碼不含 `"rdann("`。這擋不住別名、動態呼叫或 wfdb 內部讀檔。建議在 kuo 上以**執行期證據**補強並寫入匯出收據：（a）把 `.atr` 設為不可讀（或複製一份不含 `.atr` 的目錄）後跑完整匯出；或（b）以 `strace -f -e trace=openat`／`fs_usage` 記錄實際開啟的檔案清單並雜湊；清單中不得有 `.atr`。
- **M-5【中】「建模端沒有標註目錄的讀取權限」沒有實測工具。** orchestrator 只檢查收據欄位的格式（`:571-614`：`status == "VERIFIED"`、布林欄位、`performed_at_utc` 格式、兩個 64 位十六進位字串），不核對任何實測結果；測試的 fixture 以 `"4"*64`、`"5"*64` 當作 command 與 ACL 的雜湊（`test…:87-102`）。倉庫中沒有執行「以建模端身分嘗試讀取標註目錄並被拒」的程式。建議：寫一個保管端的小工具，以建模端身分（或同一帳號的受限環境）嘗試 `open`／`listdir`，記錄 errno、帳號、ACL 與命令本身的雜湊並寫入收據；若同帳號，如實揭露並附補償控制的核對（PREREG §6 第 5 點）。

### Q6 converter 的 A3 更新是否沒有改變標籤規則？

**是，已逐位元組核對。**
- A1 凍結版 `6f11505d…`（`git show 6da9b33:./…` 取出重算相符）與目前 `4b85c4df…` 做 diff：
  - `convert_record` 與 `segment_mask`（含 `load_frozen_codebook`）兩者之間的程式段**逐字相同**（`diff` 無輸出）。
  - 其餘變更全是新增：匯入（`hashlib`、`json`、`os`、`re`、`tempfile`、`dataclass`、`numpy`、`EDBRecordError`）、常數與類別、`_sha256_file`、`_write_npy`、`build_label_bundle`。
- `build_label_bundle` 只呼叫 `convert_record`（`:159`）→ 共用核心 `parse_record`／`point_labels_by_signal`；取 `masks[0]`（第 0 訊號，`:197`）；類別對應與稽核入口一致：先看全域類別（`:166`），歧義優先於未配對（`:178-185`；稽核入口的對應見 `run_s7_edb_audit.py:75-87`）。
- core、codebook、稽核入口的 SHA 與 A1 版相同（見 §0）。
- 所以「稽核 PASS（11/89）仍然有效」的論證成立。
- **M-4【中】相關但不是標籤規則**：稽核時實際把 `.atr` 讀成 `Annotation` 物件的程式沒有被綁定。`run_s7_edb_audit.py:1-3` 明說它不開檔，由呼叫端提供迭代器；收據鏈的 `custody_wrapper_sha256` 與稽核入口 SHA **是同一個值**（`e905ecef…`），而收據鏈所指的 wrapper 路徑也是同一個檔名。換言之，稽核當時的載入程式（`wfdb.rdann` 欄位對應、`aux_note`／`chan` 取法）沒有被鎖定；解封時用的 `_load_custody_annotations`（`orchestrator:805-875`）是**新寫的**，只用 mock 測過。若兩者在 `chan`、`aux_note`（含 `None` 與 NUL 填充）或 `symbol` 的處理上不同，同一份 `.atr` 可能得到不同的 disposition，而 orchestrator 不會察覺。
  - 建議：在標籤產生之後、算指標之前，以**稽核摘要**做三道 tripwire：`contract_excluded_records == 11`（8 歧義＋3 未配對）、`effective_subject_groups_with_signal0_intervals == 62`、各排除類別的記錄數與 `s7_edb_audit_summary_v1.json` 相同（該摘要的 SHA 已綁在鏈中 `successful_audit.audit_summary_sha256`）。不符就停止、不進指標。

### Q7 輸出表、單位門檻、MDD

- **輸出表（A2 第 7 點）**：`evaluate_score_receipt :928-991` 與 `write_group_output_table :1301-1343` 已含：逐群差值、有效 n、群內記錄數與段數（含共同成功段數）、正例率、邊界切開的事件數、排除計數（依類別）、AP（`:778-807`）、lab VUS-PR（sw = 100，`:803-807`）、候選預算召回 1%／5%（`:257-270, 778-824`）、失敗段記 0 與記最壞情形（`:866-889`）、窗長中位數與落到 125 的比例（`:965-972`）、sw = 100／250 敏感度（`:826-862`）。
- **單位門檻**：以最後實際納入分析的群數 `effective_groups = len(group_rows)`（`:753`，只含至少有一個記錄具共同成功可定義段的群），< 30 → `INSUFFICIENT_UNITS`、30–39 → `EXPLORATORY_` 前綴（`_decision :377-394`）。不是稽核的 62。成功路徑測試在 n = 30 得到 `EXPLORATORY_TRANSFER_SUPPORTED`（`test…:839-840`）。**符合。** 缺少 n < 30 與 n = 40 邊界的測試（M-11）。
- **CI 與判定**：10,000 次群重抽、seed 202712100710、百分位 95%（`:891-905`）；端點為 0 視為未大於 0（`:388, 390`）。**符合。**
- **MDD（A2 第 8 點）**：`calculate_mdd :1346-1376` 與 `calculate_s7_edb_mdd.py`：樣本 SD（`ddof=1`）、(1.96 + 0.84)·σ/√n、σ ∈ {.05, .10, .15, .20} 網格、「方差不可移轉」的限制文字。n = 62 時我手算 .017779、.035560、.053340、.071119，與 R11-6G 的表一致。**公式與網格符合。** 缺口見 M-8。

---

## 3. 【中】項

### M-1【中】DEV 判定與其他前置收據是自述 JSON，沒有綁定到已 push 的證據
`s7_edb_unseal_orchestrator.py:490-502, 644-667, 733-738`

- `first_complete_dev_run.classification`、`run_ordinal`、`runner_sha256` 只做格式檢查；沒有任何檢查把它連到 DEV 的實際結果檔，也沒有檢查 runner 已含 S7-A4 第 2(d) 點的 NaN 修正（PREREG §1(a)）。
- 已 push 的分數收據綁定了 `frozen_combination_commit_sha`、`final_freeze_receipt_sha256`、依賴與名冊（`:733-745`），但**沒有**綁定 eligibility、readiness、授權、sanitized 鏈、MDD 的 SHA。這些檔案在解封當天可以被換掉而 GitHub 上的紀錄看不出來。
- `readiness.reviewer_model` 是任何人都能寫的字串（`:647`）；時序（READY_TO_SCORE 必須早於分數凍結）也無法由收據證明。
- 建議：分數收據（會被 push）加入 `eligibility_receipt_sha256`、`dev_result_artifact_sha256`（DEV 結果檔也要 commit）、`readiness_receipt_sha256`、`authorization_sha256`、`sanitized_chain_sha256`、`mdd_receipt_sha256`；readiness 收據綁定本審查文件的 git blob SHA，驗證器檢查該文件最後一行。

### M-2【中】`run_unseal` 與 `evaluate_from_custody` 的程式層繞過
見 §Q1。

### M-3【中】一次性 ledger 與 PREREG §6 第 8 點（D-6）衝突，且沒有重算入口
`s7_edb_unseal_orchestrator.py:790-802, 1139-1150, 1286-1298`；`s7_edb_custody_evaluator.py:994-1032`

- 任何例外（包括載入階段在**第一次開啟 `.atr` 之前**就發生的，例如金鑰檔、`wfdb` 匯入、RECORDS 清單的問題）都寫入 `label_access_started: True`（`:1294`），而 ledger 一旦存在就永遠被拒（`:791-792`）。D-6 明說：標籤打開之前的失敗可以機械式修正並記錄；標籤打開之後只能「對同一批凍結分數重算」。
- 目前沒有任何入口可以「重算」：orchestrator 被 ledger 擋住，`evaluate_from_custody` 是不受控的裸函式（M-2b）。
- 首次對真實資料跑 `_load_custody_annotations` 失敗的機率不低（M-4），一次失敗就把唯一的機會用掉，只能手動刪 ledger，這反而破壞一次性。
- 評估階段才會發現的檢查（例如訊號收據多出名冊以外的項目：`_receipt_file_map :99-140` 對 `export_directory_files` 直接 `return entries`，跳過完整格網檢查，評估器在 `:486-487` 才檢查）也會用掉 ledger。
- 建議：
  - ledger 事件區分 `label_access_started`：只有在第一次 `rdann` 被呼叫時才設為 true；
  - 之前的失敗允許追加 `RETRY_AFTER_PRELABEL_FAILURE`（記錄例外類型與當時程式 SHA）；
  - 之後的失敗只允許走受 ledger 控管的 `recompute_from_persisted_labels` 入口：重新驗證收據、使用已持久化的標籤與分數、不重新讀標註、寫入 ledger；
  - 預檢補上訊號收據的完整格網檢查（`set(signal_map) == roster × 45`）。

### M-4【中】標註載入程式與稽核時的載入程式沒有被綁定、也沒有 tripwire
見 §Q6。

### M-5【中】權限實測工具不存在
見 §Q5。

### M-6【中】exporter 的「不開 `.atr`」只有靜態證據
見 §Q5。

### M-7【中】評估結果不可跨程序重現（雜湊種子）
`s7_edb_custody_evaluator.py:203, 246, 684, 703-705, 782, 893-896`

- `_label_dispositions` 回傳的 `included` 是 `set[str]`（`:203, 214, 246`）；`pair_summary` 以 `for token in included_tokens`（`:684`）迭代，依序建立 `per_record`、`grouped`、`group_rows`，最後以 `primary_pair["groups"].values()` 組成 bootstrap 的 `group_differences`（`:893-896`）。字串的雜湊值隨 `PYTHONHASHSEED` 變，所以每個程序中群的順序不同；bootstrap 以固定 seed 產生相同的索引矩陣，套在不同順序的陣列上會得到**不同的 CI 端點**（點估計只有浮點加總順序的差）。`definable_keys` 也是 set（`:654-658`），影響 AP 與 lab VUS-PR 的加總順序。
- 這違反 D-6 的「修正前後的結果都保留、對同一批凍結分數重算」所需的可比性，也使 PREREG §6 第 6–8 點的重現性無法驗證。
- 本項由程式閱讀推論；我沒有實跑 evaluator。確認「集合迭代順序隨 `PYTHONHASHSEED` 改變」是 Python 的已知行為，我用兩個種子跑過一個等價的小例子，順序確實不同。
- 建議：所有聚合前 `sorted(...)`（記錄、群、`definable_keys`）；加測試：在兩個不同 `PYTHONHASHSEED` 的子程序中跑同一個合成輸入，比較整份輸出 JSON 的 SHA-256。

### M-8【中】MDD 在任何 EDB 分數之前寫入，但 orchestrator 不強制
`calculate_s7_edb_mdd.py:21-40`；`orchestrator:466-769`；`PREREG §4, §6 第 6 點、A2 第 8 點`

- PREREG §6 第 6 點要求最小可偵測差列入分數收據；orchestrator 的 `validate_prelabel_contract` 沒有任何檢查 MDD 收據是否存在或是否綁在已 push 的分數收據（`grep -n mdd` 只命中 `calculate_mdd` 函式本身）。
- 輸入的 `S7_EDB_DEV_GROUP_DIFFERENCES_V1` 沒有產生者；n 是命令列手填的整數（`--effective-edb-groups`），沒有與稽核摘要的 62 綁定；輸出沒有雜湊綁定 DEV 結果檔（有 `dev_artifact_sha256`，但沒有任何人檢查）。
- 建議：把 `mdd_receipt_sha256` 納入分數收據（M-1），orchestrator 驗證其存在、`dev_artifact_sha256` 與已 commit 的 DEV 結果檔一致、`effective_edb_groups` 等於稽核摘要的 62。

### M-10【中】計分端接線缺口
見 §Q4（預期缺口）。

### M-11【中】orchestrator 測試太薄
`test_s7_edb_preparation.py:458-889`

orchestrator 只有 5 個測試（NaN 閘門、不完整的收據鏈、2% 失敗、成功路徑、MDD）。沒有覆蓋：
- DEV 判定 `NO_GAIN`／`run_ordinal != 1`／`is_b0 == true`／組合與臂不一致；
- 授權欄位被改、readiness 缺席或綁定舊 SHA、依賴被改、程式角色 SHA 不符、權限收據不完整；
- 第二次執行被既有 ledger 拒絕；
- 解封後輸入被改（標籤檔、收據、依賴）；
- 含 CONTRACT_EXCLUDED 的記錄走完整個 orchestrator；
- 單位門檻 n < 30、n = 30–39、n ≥ 40 的判定；
- 2% 邊界（80／81 段）；
- 真實鏈的載入（S-2）與 `verify_github_pushed_receipt`（S-1）。

---

## 4. 【輕】項

- **L-1** 預檢對非有限值零容忍（`orchestrator:308-322`），比 PREREG §6 第 6 點嚴格；將來的計分器必須把失敗寫成 `failed_arms`。文件中寫明；補 80／81 段邊界測試。
- **L-2** `verify_github_pushed_receipt` 的原始檔抓取沒有帶 token（`:416-418`），私有倉庫會失敗；repo 名稱含 `.` 的正則（`:372-375`）會誤判。建議改用 `GET /repos/{r}/contents/{path}?ref={commit}`（Accept raw）。
- **L-3** PREREG §5 的輸出有三項沒有出現在摘要（`evaluator:928-991`）：依導程的描述性分層（名冊沒有導程欄位）、被排除記錄的異常點與事件比例（排除記錄沒有標籤，本質上無法產生）、成本與牆鐘時間。請以具名修正案宣告不產出，不要沉默略過。
- **L-4** `failed_worst_case` 固定為 −1.0（`evaluator:867`）；這是最悲觀的上界，沒有在 PREREG 定義。寫入輸出的 `semantics` 欄位。
- **L-5** `custody_root` 可由命令列改變（`orchestrator:1018-1034`），ledger 的 canonical 路徑隨之改變；建議把期望的 custody 路徑寫死或綁入授權檔。
- **L-6** 兩份凍結收據過時：測試通過數寫 41；`computation_failure_categories` 只列 5 類，而評估器有 6 類（多 `score_computation_failure`）；evaluator 收據仍寫 `sanitized_receipt_chain_status: INCOMPLETE_…` 與 `readiness_review_status: PENDING…`。修完 S-2 後重寫。
- **L-7** 最終凍結收據只透過分數收據間接受 GitHub 驗證，沒有單獨驗證「已 push 且早於分數收據」（PREREG §6 第 4、6 點的時序）。
- **L-8** 沒有記錄解封前閘門失敗的次數與原因（D-6 要求「可以機械式修正並記錄」）；建議以不含標籤資訊的附加日誌記錄例外類型與當時程式 SHA。

---

## 5. R11 §10 清單的對應

| R11 §10 項 | 狀態 |
|---|---|
| 完成 custody record disposition 接線 | **完成**（converter → evaluator 有端到端測試；orchestrator 路徑少 CONTRACT_EXCLUDED 測試，M-11） |
| 補 labels 之前的 2% 分數預檢 | **完成**（順序、檢查項與測試都正確；L-1 為備註） |
| 完成 Stage 7 專用正式入口 | **未完成**：S-1、S-2 使它在正式環境不可能放行；M-1、M-2、M-3 |
| 固定 5% 閘門的分母與聯集規則 | **完成**，並有反例測試 |
| 補 sanitized header／audit 收據鏈 | 收據鏈已 commit，**但 orchestrator 不接受它**（S-2）；載入程式未綁定（M-4） |
| 完成 EDB scorer 接線、權限與 exporter 收據 | scorer：**未實作**（M-10）；權限實測工具：**不存在**（M-5）；exporter：工具完成，缺執行期證據（M-6） |
| 預先固定所有輸出表與單位門檻 | **大致完成**；L-3 的三項需具名宣告 |
| 在任何 EDB 分數前寫 MDD 與 σ 敏感度 | 公式與網格**完成**；未被強制（M-8） |
| 同步資訊狀態與審查程序 | 曝光日誌已追加 A0-D1 交叉引用（`EDB_EXPOSURE_LOG_V1.md` 最末列）；本審查即具體一致性審查 |

## 6. 修正順序建議（FIX 之後的增量審查範圍）

**第一輪（評分前必修；修完才有意義做計分端審查）**
1. S-1：推送證明改為收據之外；補 `verify_github_pushed_receipt` 的假 opener 測試。
2. S-2：驗證器對齊真實鏈；測試改載入真實鏈；凍結收據重寫。
3. M-1、M-8：把 eligibility、DEV 結果檔、readiness、授權、鏈、MDD 的 SHA 綁進會被 push 的分數收據。
4. M-2、M-3：公開入口不可注入；重寫 ledger 事件語義與重算入口；訊號收據格網預檢。
5. M-4：三道 tripwire（11／62／類別計數）。
6. M-7：聚合排序與跨 `PYTHONHASHSEED` 測試。
7. M-5、M-6：權限實測工具與 `.atr` 執行期證據的程式（可以先寫，執行在計分前）。
8. M-11：補上述缺漏的測試。

**第二輪（組合凍結之後）**：M-10 的計分器接線、四種收據的產生者、位元重現檢查，以及最終的 `READY_TO_SCORE`。orchestrator 的 SHA 會因修正而改變，readiness 收據綁定 SHA，所以第一輪修完需要對**變更過的檔案**做增量審查（預期是 orchestrator、evaluator、converter 不變、測試檔、新增的權限與證明工具）。

FIX_BEFORE_SCORE


---

## 增量審查（719025f）

審查日期：2026-12-11。範圍：上面 `FIX_BEFORE_SCORE` 的 S-1、S-2、M-1～M-8、M-11 與保管邊界，以及 commit `719025f` 的修正有沒有引入新問題。計分端接線（EDB 版計分器、跨程序位元重現，M-10）依指示不審。以下路徑以 `research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/` 為根。

### 0. 做過的事與限制

- **只讀**。沒有執行 exporter、orchestrator、權限探測；沒有開 EDB 標註或訊號；沒有 ssh；沒有改其他檔案；沒有 commit／push。
- 讀過：`git diff ac0b6d8 719025f` 涉及的 evaluator、exporter、新增的權限探測工具；orchestrator 全文（2,426 行）；測試檔的新增與改寫部分；修正報告；兩份凍結收據。
- 機械核對
  - converter `4b85c4df`、core `3fcc4f27`、codebook `b71fa0b9`、稽核入口 `e905ecef` 與 `ac0b6d8` **逐一相同**，標籤規則與稽核 PASS 不受修正影響。
  - 兩份凍結收據中的 evaluator、orchestrator、exporter、權限探測、MDD CLI、兩個測試檔的 SHA，與目前檔案**全部相符**；收據仍標示 `unseal_capability_present: false`、真實匯出與真實權限探測都未執行。
  - 在本機以 `python3 -B -m unittest test_edb_annotation_core test_s7_edb_preparation` 實跑：**52/52 通過**（核心 25＋準備 27）。上一輪的 1 項失敗已不存在。
  - 對照 `agents/S7_A4/s7_a4_eval.py:1791-1830`：orchestrator 檢查的 Phase 1 結果欄位（`schema`、`outer.summary.decision`、`final.combination`）與實際輸出一致。

### 1. 逐項判定

| 項目 | 判定 | 摘要 |
|---|---|---|
| S-1 推送驗證自我指涉 | **已解決** | 見 §2.1 |
| S-2 真實收據鏈被拒、測試失敗 | **已解決** | 見 §2.2 |
| M-1 前置收據自述、未綁定 | **大致解決**（殘留【輕】） | 見 §2.3 |
| M-2 公開入口可注入、裸 evaluator | **已解決**（殘留【輕】） | 見 §2.4 |
| M-3 ledger 與 D-6 衝突、無重算入口 | **部分解決** | 見 §2.5、N-4、N-5 |
| M-4 載入程式未綁定、無 tripwire | **大致解決**（殘留限制） | 見 §2.6 |
| M-5 權限實測工具 | **部分解決** | 見 §2.7、N-2 |
| M-6 exporter 只有靜態證據 | **已解決**（程式面；證據待實際匯出產生） | 見 §2.8 |
| M-7 雜湊種子造成的不可重現 | **已解決**（測試靈敏度弱，N-7） | 見 §2.9 |
| M-8 MDD 不被強制 | **部分解決，並引入新的不相容** | 見 §2.10、N-1 |
| M-11 orchestrator 測試太薄 | **部分解決** | 見 §2.11、N-3 |
| 保管邊界（exporter 不開 `.atr`、建模端權限） | exporter 已解決；權限部分解決 | 見 §2.7、§2.8 |

### 2. 逐項說明

#### 2.1 S-1【已解決】
- 推送證明改為獨立檔 `S7_EDB_SCORE_PUSH_ATTESTATION_V1`（`s7_edb_unseal_orchestrator.py:413-457`），分數收據含 `github_commit_sha`／`github_path` 會被拒（`:1018-1019`），不動點已消除。
- `verify_github_pushed_receipt`（`:460-579`）檢查：commit 存在、commit 時間、預設分支祖先（`compare` 狀態 `ahead`／`identical`，`:536-538`）、以 `contents?ref=<commit>` 取回的位元組等於本機收據，並對 Phase 1 結果、DEV 資格、readiness、授權、sanitized 鏈、MDD 收據逐一比對遠端位元組（`:1024-1044`）。留一個差異也會拒絕。
- 測試 `test…:601-751` 以**真實 git repo**＋假 opener 跑完整驗證，涵蓋成功、位元組不符、非祖先、HTTP 失敗，並包含含 `.` 的 repo 名稱（L-2 也解決，改用 contents API）。
- 殘留見 N-6（`attested_at_utc` 為自述，時序檢查實質上只擋「晚於現在」）。

#### 2.2 S-2【已解決】
- `_validate_sanitized_chain`（`:609-700`）改讀 `audit_tools.custody_wrapper_sha256`，並多做三件事：核對 `audit_summary_sha256` 與目前稽核摘要位元組一致（`:679-685`）、`status == PASS`、`successful_audit_ledger_entry_count == 1`；鏈的位元組必須等於解析後內容（`:695-700`）。
- 測試 `test…:753-777` 載入**已 commit 的真實鏈與名冊**（重算群配對摘要）並通過；負例改為自造的 `status: INCOMPLETE`（`:1156-1178`），不再依賴會隨 repo 演進的檔案。我實跑確認 52/52。

#### 2.3 M-1【大致解決】
- 已做到：分數收據必須含 `eligibility_receipt_sha256`、`dev_result_artifact_sha256`、`readiness_receipt_sha256`、`authorization_sha256`、`sanitized_chain_sha256`、`mdd_receipt_sha256`（`:1005-1017`），且 `dev_result_artifact_path` 對得上（`:1020-1023`）；這些檔案都以遠端位元組驗證；DEV 判定與最終組合改為對照 Phase 1 結果檔（`:758-778`），不再只信 eligibility 自述。
- 殘留【輕】：`first_complete_dev_run.run_ordinal`、`runner_sha256`、`reviewer_model` 仍是自述字串（`:747-757, 944`）；沒有檢查 runner 是否為含 S7-A4 第 2(d) 點 NaN 修正（`classify_primary_result_strict`）的版本，也沒有把 readiness 綁到本審查文件。可接受，建議在 readiness 收據的 `reviewed_sha256` 之外加一個 `review_document_git_blob_sha`，並在 eligibility 收據記錄 runner 的 git commit。

#### 2.4 M-2【已解決】
- 公開 `run_unseal`（`:1827-1880`）不再接受 loader、verifier、metrics、名冊規模、custody 根目錄或 repo；固定常數；測試 `test…:1120-1127` 以簽名檢查守住。`evaluate_from_custody` 已刪除；evaluator 的入口改名 `_evaluate_score_receipt`，CLI 仍被禁用。CLI 以互斥旗標區分首次解封與重算（`:2365-2375`）。
- 殘留【輕】：`_run_unseal_impl`、`_run_unseal_for_tests`、`_recompute_from_persisted_labels_impl`、`converter.build_label_bundle` 仍可匯入，只靠底線慣例。同帳號下程式碼無法強制（M-2c 仍是保管程序問題，見 N-2）。

#### 2.5 M-3【部分解決】
- 已做到：ledger 事件分為 `UNSEAL_ATTEMPT_RESERVED`／`LABEL_ACCESS_STARTED`／`UNSEAL_ATTEMPT_FAILED`／`RETRY_AFTER_PRELABEL_FAILURE`／`UNSEAL_COMPLETED`／`RECOMPUTE_*`（`:1089-1157, 1624-1639, 1797-1819`）。`LABEL_ACCESS_STARTED` 在**第一次 `rdann` 之前**寫入（`:1205-1206`，每筆記錄前呼叫），所以載入金鑰、匯入 wfdb 等失敗不會用掉唯一一次機會；重試必須是同一份凍結輸入（`:1130-1138`）；有 `flock`＋`fsync`，目錄與檔案權限檢查。標籤打開之後只能走受控重算（`:1883-2217`）：輸入雜湊必須等於 ledger 記錄、標籤收據雜湊必須等於 ledger、重算前後的摘要都記錄。測試 `test…:1180-1253` 涵蓋重試與標籤後消耗。
- 未完全解決，見 N-4（重算路徑受雜湊綁定，不能承載實作缺陷修正）、N-5（訊號收據格網預檢未補）、N-8（預約前失敗不記錄）。

#### 2.6 M-4【大致解決】
- `_validate_audit_tripwire`（`:1269-1332`）在標籤產生之後、算指標之前，檢查被排除記錄數＝11、含第 0 訊號區間的群數＝62，以及各排除類別的記錄數、歧義／未配對的主因記錄數都與凍結稽核摘要一致（`:1663-1666`；重算路徑也執行，`:2104-2107`）。測試 `test…:779-824` 用實際摘要檢查，含負例（群數 61）。
- 殘留限制：載入程式 `_load_custody_annotations` 仍沒有被稽核當時的程式綁定，tripwire 只能抓到**會改變排除結果**的差異；若載入差異只影響 INCLUDE 記錄的區間內容（例如 `aux` 修剪），不會被發現。另外 tripwire 失敗時標籤收據尚未寫入（`:1663` 在 `:1676` 之前），ledger 的 `label_receipt_sha256` 為 `None`，等於唯一一次被用掉且無法重算——這是 fail-closed 的合理結果，建議在修正案中寫明。

#### 2.7 M-5 與保管邊界（權限）【部分解決】
- 新增 `s7_edb_custody_permission_check.py`：以執行者身分嘗試開啟並列出標註目錄，記錄 errno、uid、ACL 摘要與工具 SHA，不寫入檔名。收據的狀態有 `VERIFIED`／`SAME_IDENTITY_LIMITATION`／`ACCESS_NOT_DENIED`（`:76-82`）；不把同身分當作已拒絕，這點正確。orchestrator 要求權限收據已凍結在依賴清單與最終凍結收據中（`:844-911`）。
- 缺口見 N-2：探測只涵蓋「開目錄與列目錄」（`:62-66`）；真實流程多半是同一身分，此時只能靠手動設定 `same_identity_compensating_controls_verified: true`，而工具永遠輸出 `False`（`:99`）。測試 fixture 本身就用 `SAME_IDENTITY_LIMITATION`＋手填 `True`（`test…:108-116, 190`）。

#### 2.8 M-6【已解決（程式面）】
- exporter 以 `sys.addaudithook` 在匯出期間記錄所有 `.hea`／`.dat` 的開啟，遇到任何 `.atr` 開啟直接拋 `PermissionError` 並計數（`s7_edb_signal_exporter.py:42-124`）；收據含 `runtime_open_evidence`（逐檔 SHA-256、位元組數、`annotation_open_attempt_count == 0`），且要求**每筆名冊記錄都有 `.hea` 與 `.dat` 的證據**（`:295-336`）；orchestrator 預檢同樣要求（`orchestrator:180-224`）。
- 限制：這是 Python 行程內的證據，不是作業系統層級的阻擋（子行程、ctypes 不受涵蓋）；且尚未在真實資料上執行。這符合我當時建議的「執行期證據」，匯出時產生的收據才是證據本體。

#### 2.9 M-7【已解決】
- evaluator 所有聚合改為排序：記錄、群、`definable_keys`、AP、候選召回、sw 敏感度、失敗敏感度、bootstrap 的群差值向量（diff 的 `-482/+481`、`-531/+530`、`-651/+651`、`-681/+680`、`-704/+703`、`-791/+808`、`-840/+861`、`-882/+910`、`-891/+920` 各 hunk）。我逐一檢查 diff 後沒有發現遺漏的 `set`／`dict.values()` 迭代影響數值。
- 測試弱點見 N-7。

#### 2.10 M-8【部分解決，並引入新的不相容】
- orchestrator 現在要求 MDD 收據 `schema == S7_EDB_MDD_V1`、`effective_edb_groups == 62`、`dev_artifact_sha256 ==` Phase 1 結果的 SHA，且 MDD 收據 SHA 綁在分數收據並以遠端位元組驗證（`:974-980`）。
- 但**提供的 MDD 工具產不出能通過這道檢查的收據**，見 N-1。

#### 2.11 M-11【部分解決】
- 新增測試涵蓋：GitHub 驗證（4 種情形）、真實鏈、tripwire、重試與消耗、固定簽名、成功路徑改為 89 筆／11 筆排除／62 群並接續重算、雜湊種子。52/52 通過。
- 缺口見 N-3：多數 orchestrator 前置閘門沒有負例測試。

---

## 3. 新發現與殘留問題

### N-1【中】MDD 工具與 orchestrator 互相矛盾，正式路徑無法產生合格的 MDD 收據
`calculate_s7_edb_mdd.py:21-43`（本次未修改）；`s7_edb_unseal_orchestrator.py:974-980`；`agents/S7_A4/s7_a4_eval.py:1791`

- orchestrator 要求 `mdd_receipt.dev_artifact_sha256 == phase1_result_sha256`，而 Phase 1 結果的 `schema` 是 `s7-a4-phase1-result-v1`。
- MDD CLI 要求輸入檔 `schema == S7_EDB_DEV_GROUP_DIFFERENCES_V1`、含 `group_differences` 欄位（`:33-38`），並把「輸入檔」的 SHA 寫入 `dev_artifact_sha256`（`:41-43`）。
- 兩者不可能同時成立：把 Phase 1 結果直接餵給 CLI 會被拒；先導出一個群差值檔再餵 CLI，則 `dev_artifact_sha256` 是導出檔的 SHA，不等於 Phase 1 結果的 SHA，orchestrator 會拒絕。倉庫裡也沒有從 Phase 1 結果導出 `S7_EDB_DEV_GROUP_DIFFERENCES_V1` 的工具。測試 fixture 是手寫的 MDD 收據（`test…:141`），所以沒有發現。
- 修法：新增（或擴充 CLI）「由 Phase 1 結果的 `outer.oof` 導出逐群差值」的步驟，MDD 收據同時記錄 `phase1_result_sha256` 與 `derived_group_differences_sha256`，orchestrator 檢查前者；`effective_edb_groups` 也由稽核摘要讀取，不要手填。這項不依賴最終組合與計分器，現在就可以修並測。

### N-2【中】權限邊界在「同一身分」的情形下沒有實質檢查；探測範圍也偏窄
`s7_edb_custody_permission_check.py:62-82, 99`；`orchestrator:844-911`

- **同身分路徑只靠手填欄位。** PREREG §6 第 5 點與修正報告都承認可能同帳號／同代理。此時 orchestrator 接受的條件是兩份收據的 `same_identity_compensating_controls_verified` 都為 `True`；探測工具永遠輸出 `False`，所以 `True` 必須手改（改的是被雜湊凍結的檔案，但內容沒有任何機器可核對的定義）。同時 `boundary.status` 在此情形仍必須寫 `"VERIFIED"`（`:878`），標示會誤導。
- **探測只測開目錄與列目錄。** 目錄若只有「執行」權限（無讀取），開啟會失敗而被判 `VERIFIED`，但已知檔名（EDB 的記錄名稱是公開的）仍可直接開啟。建議在受保護目錄放一個**非標註**的 canary 檔，探測以建模身分嘗試 `open(canary)` 與 `stat`，再加上對目錄本身的 `access()`。
- 建議：以具名修正案明列「補償控制」的可檢查項目（例如：只有 orchestrator 路徑能到標註、ledger 與雜湊綁定、exporter 執行期證據），收據用 `*_ATTESTED` 命名；同身分時主張範圍寫成「已揭露、未強制」，不使用 `VERIFIED`。這是政策決定，主模型接受並寫明即可，不需要改工具以外的行為。

### N-3【中】orchestrator 的前置閘門缺少負例測試
`test_s7_edb_preparation.py:600-1430`

目前的負例只有：NaN、2% 失敗、不完整收據鏈、GitHub 4 種情形、標籤後消耗、簽名檢查。沒有測：
- DEV 判定為 `NO_GAIN`／`run_ordinal != 1`／`is_b0 == true`／Phase 1 判定或最終組合與 eligibility 不一致；
- 授權欄位被改；readiness 缺席或綁定舊雜湊；依賴或程式角色 SHA 被改；
- 權限收據不完整（含同身分但補償控制為 `False`）；
- MDD 收據不綁 Phase 1 或群數不是 62；
- 分數收據缺少任一綁定雜湊、仍含 `github_commit_sha`；
- 第二次執行被既有 ledger 拒絕、重算在輸入被改後被拒絕；
- 單位門檻 n < 30、30–39（`EXPLORATORY_`）、≥ 40 的判定（只有 `test…:1764` 一個 INSUFFICIENT）；
- 2% 邊界（80／81 段）。
這些閘門是這個工具存在的理由；每一道至少要有一個會失敗的測試，否則改壞了也沒人知道。

### N-4【中】受控重算受雜湊綁定，無法承載「確認的實作缺陷修正」
`orchestrator:2037-2077, 1883-2217`；PREREG §6 第 8 點

- 重算前會重新執行完整前置檢查，其中包含「evaluator 與其他程式的 SHA 必須等於最終凍結收據中的角色雜湊」（`:831-843`），而最終凍結收據的雜湊已被分數收據綁定並 push。所以只要 evaluator 為了修缺陷而改一個位元組，重算就會被拒。
- 結果：受控重算只能處理**暫時性失敗**（例如記憶體、I/O），對同一份程式重跑會得到相同輸出；D-6 允許的「修正確認的實作缺陷並對同一批凍結分數重算」沒有可用路徑。
- 另外：重算次數沒有上限、不要求記錄原因（`:2134-2150`）；已經 `UNSEAL_COMPLETED` 之後仍可無限重算。因為程式與輸入都被鎖定，重算輸出相同，風險不高，但紀錄上看不出為什麼重算。
- 建議：在修正案中寫明這條路徑的適用範圍（僅暫時性失敗）；缺陷修正需要具名修正案、新的 evaluator SHA、新的 readiness 與（若必要）新的最終凍結；重算 CLI 加必填的 `--reason`，寫進 ledger；重算前後的摘要都保留（現在已保留）。

### N-5【輕】訊號收據的完整格網檢查仍未補
`orchestrator:225-230`（`_receipt_file_map` 對 `export_directory_files` 直接回傳，不驗格網）；`evaluator:487-488`

上一輪建議在預檢補 `set(signal_map) == roster × 45`；現在仍沒有。缺漏的鍵在計分迴圈會 `KeyError`（標籤之前，仍 fail-closed）；**多出**名冊以外記錄的鍵則要到 evaluator 的 `_validate_keyset` 才會 `ValueError`，那時 ledger 已預約、標籤已讀。匯出工具本身會擋（`write_export_receipt` 要求完整 89×45），所以機率低，但預檢應自己驗。

### N-6【輕】幾處自述欄位
- `attested_at_utc` 由證明檔自述（`:456`），`commit_time > attested_at` 的檢查（`:530`）實質只擋「晚於現在」。
- `reviewer_model`、`run_ordinal`、`runner_sha256`（見 M-1 殘留）。
- `boundary.status == "VERIFIED"` 在同身分情形的語義（見 N-2）。
- 建議把 push 時間改用 GitHub 回傳的 commit 時間與 ledger 預約時間比較（commit 時間必須早於預約時間）。

### N-7【輕】雜湊種子測試的靈敏度弱
`test_s7_edb_preparation.py:1439-1578`

測試中的假指標對所有記錄回傳固定的 0.4／0.6，所以群差值全部相同，bootstrap 與群平均對輸入順序不敏感；這個測試設計要抓的排序缺陷，在這個資料上不會顯現（AP 因標籤位置略有不同，只可能在浮點末位出現差異）。本項由程式閱讀推論，我沒有用舊版 evaluator 對照實跑。建議讓假指標隨記錄位置產生不同的差值（例如依 `row` 或標籤雜湊產生確定性的偽隨機數），再比較兩個 `PYTHONHASHSEED` 的整份輸出雜湊。

### N-8【輕】ledger 的邊角
- 預約 ledger 之前的失敗不記錄（`:1443-1570` 的 `PrelabelGateError`），L-8 只做了一半；沒有「閘門被擋幾次、為什麼」的紀錄。
- 若行程在預約後、寫入 `UNSEAL_ATTEMPT_FAILED` 前被強制終止（例如 SIGKILL），ledger 只有 `RESERVED` 事件，之後 `reserve_one_time_ledger` 因找不到 `failed` 事件而永遠拒絕（`:1124-1138`）。fail-closed，但需要人工處理，建議寫進操作手冊。

### N-9【輕】兩份凍結收據的狀態
兩份收據都已更新到 52 項測試與新的 SHA（我核對全部相符），且仍標示 `PENDING_INCREMENTAL_EXTERNAL_SONNET_READ_ONLY_REVIEW`。這份增量審查完成後需要更新該欄位；而 N-1～N-5 的修正會再次改變 orchestrator、測試、（可能的）MDD 工具的 SHA，收據需再重寫一次。

---

## 4. 結論與下一步

- **已解決**：S-1、S-2、M-2、M-6（程式面）、M-7；**大致解決**：M-1、M-4；**部分解決**：M-3、M-5、M-8、M-11。converter／core／codebook／稽核入口沒有被動到，稽核 PASS 不受影響。
- 判定為 `FIX_BEFORE_SCORE` 的原因只有一個真正的功能性缺陷（**N-1**：正式路徑產不出合格的 MDD 收據，不手改收據就無法解封），加上守門測試不足（N-3）。N-2、N-4 是需要主模型決定並寫入修正案的政策項，不一定要改程式；N-5～N-9 是小修。
- **建議的最小修正集**（修完即可再做一次小範圍增量審查）
  1. N-1：MDD 導出與收據的綁定（工具＋測試，與計分器無關）。
  2. N-3：為每一道前置閘門補一個負例（含單位門檻邊界、2% 邊界、第二次執行被拒、重算輸入被改）。
  3. N-2、N-4：以具名修正案寫明同身分的補償控制與重算的適用範圍；探測工具加 canary 檔（可選，但建議）。
  4. N-5：預檢補訊號收據格網檢查；N-7：讓雜湊種子測試有鑑別力；N-6、N-8 視情形處理。
- 修完之後，計分端接線（M-10）才是下一階段的審查對象；`READY_TO_SCORE` 需要等計分器與四種收據的產生者完成後才能判定。

FIX_BEFORE_SCORE


---

## 增量審查 2

審查日期：2026-12-11。範圍：保管人對 N-1、N-3、N-5～N-9 的修正與修正案 S7-EDB-A4 的實作（最新 commit `d05f264`）。計分端接線（M-10）依指示不審。以下路徑以 `research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/` 為根。

### 0. 做過的事與限制

- **只讀**。沒有執行 exporter、orchestrator 入口、權限探測或 guard；沒有開 EDB 標註或訊號；沒有 ssh；沒有改其他檔案；沒有 commit／push。
- 讀過：`derive_s7_edb_dev_group_differences.py`、`calculate_s7_edb_mdd.py`、`s7_edb_model_access_guard.py` 全文；`git diff 719025f HEAD` 的 orchestrator 與權限探測；PREREG A4；新增與改寫的測試。
- 機械核對
  - converter、core、codebook、稽核入口、evaluator、exporter 的 SHA 與 `719025f` **逐一相同**；稽核 PASS 與標籤規則不受影響。evaluator 沒有改動，所以 N-7 只在測試面處理。
  - 兩份凍結收據中的 orchestrator、evaluator、MDD CLI、導出工具、guard、權限探測、測試檔、PREREG 的 SHA 與目前檔案**全部相符**，測試數寫 63。
  - 在本機以 `python3 -B -m unittest test_edb_annotation_core test_s7_edb_preparation` 實跑：**63/63 通過**。
  - 對照 `agents/S7_A4/s7_a4_eval.py:1011-1022`：導出工具讀取的 `outer.oof` 欄位（`id`、`group_id`、`B0_VUS-PR`、`combo_VUS-PR`、`delta_VUS-PR`）與 Phase 1 實際輸出一致。

### 1. 逐項判定

| 項目 | 判定 |
|---|---|
| N-1 MDD 與 orchestrator 不相容 | **已解決**（殘留【輕】R2-1） |
| N-3 前置閘門負例 | **已解決**（殘留【輕】R2-6） |
| N-2 同身分邊界（A4 §1） | **大致解決**（殘留 R2-3、R2-4） |
| N-4 受控重算（A4 §2） | **部分解決**（R2-2【中】、R2-5） |
| N-5 訊號收據格網預檢 | **已解決** |
| N-6 自述時序 | **已解決**（留下接受的自述欄位） |
| N-7 雜湊種子測試靈敏度 | **已解決** |
| N-8 ledger 邊角 | **已解決**（R2-7 為小事） |
| N-9 凍結收據狀態 | **已解決** |

### 2. 逐項說明

#### 2.1 N-1【已解決】
- **導出**：`derive_group_differences`（`derive_s7_edb_dev_group_differences.py:19-84`）只讀 Phase 1 結果的 `outer.oof`，要求 `id` 不重複、`group_id`、三個指標有限、`delta == combo − B0`（容差 1e-12）、至少 2 個來源群；每群取記錄差的 `fsum` 平均、依群 ID 排序輸出，群 ID 與記錄 ID 不輸出（測試 `test…:756-758` 驗證）。輸出含 Phase 1 結果 SHA 與導出工具 SHA。
- **MDD 收據**（`calculate_s7_edb_mdd.py:16-93`）：CLI 會**重新導出**並與輸入檔逐項比對，不符就拒絕且不寫收據（`:42-50`）；再核對稽核摘要 `PASS` 且 `effective_subject_groups == 62`，n 由稽核摘要讀取，不再手填。收據含 `phase1_result_sha256`、`derived_group_differences_sha256`、`derivation_tool_sha256`、`mdd_tool_sha256`、`audit_summary_sha256`。
- **orchestrator 一致性**（`s7_edb_unseal_orchestrator.py:1048-1106`）：導出檔的 schema、工具 SHA、Phase 1 SHA、`group_count`、檔案 SHA；MDD 收據的上述各欄位；並以導出向量**重算** `sigma_dev`、`mdd_from_sigma_dev`、`sensitivity_grid` 與收據逐項比對。導出檔 SHA 綁入分數收據，並以遠端位元組驗證（`:1196-1210` 附近的 `additional_files`）。
- **竄改測試**：`test…:716-773` 竄改導出向量，CLI 拒絕且不產生收據。orchestrator 的 MDD 竄改負例見 R2-6。
- 殘留【輕】R2-1：orchestrator 本身**不重新導出**，見下。

#### 2.2 N-3【已解決】
- `test_prelabel_gate_negative_matrix_fails_closed_and_is_logged`（`test…:1429-1565`）以 13 個情境走 `_run_unseal_for_tests` → `_run_unseal_impl` → `_validate_prelabel_contract` 的**同一條正式路徑**（只有 GitHub verifier 與標註 loader 被換成假的），每個情境都斷言：丟出指定的 `PrelabelGateError`、loader **沒有被呼叫**、ledger 第一行是 `PRELABEL_GATE_FAILED` 且 `label_access_started` 為 `False`。情境涵蓋：DEV `NO_GAIN`、`run_ordinal` 不為 1、B0 為最終組合、Phase 1 最終組合不符、授權欄位被改、readiness 角色雜湊被改、依賴檔被改、依賴角色雜湊被改、MDD 的 Phase 1 綁定與群數被改、分數收據缺 MDD 綁定、缺保管根目錄綁定、分數收據含自指的 GitHub 欄位。
- 另有：canary 讀取失敗不被接受（`:1567-1620`）、2% 邊界 80 通過／81 擋下（`:2162`）、單位門檻 29／30／39／40 的判定（`:2278-2303`）、第二次解封被 ledger 拒絕（`:1968-1978`）、重算輸入被改後被拒絕（`:2070-2084`）、未來的 commit 時間被拒絕（`:953-967`）。

#### 2.3 N-2／A4 §1【大致解決】
- **狀態與三項控制在 orchestrator 的機器核對**
  - 權限收據：`SAME_IDENTITY_DISCLOSED` 只有在 `same_account_or_agent` 為真、`same_identity_disclosed` 為真，且 **canary 讀取成功**（`canary_read_succeeded`、`canary_bytes_read > 0`、`canary_sha256` 為 64 位十六進位）時被接受（`:938-958`）。不同身分只接受 `VERIFIED`，並要求目錄與 canary 都被拒絕（errno 為 `EACCES`／`EPERM`）。邊界收據的 `status` 必須等於權限收據的 `status`；不再接受手填的補償控制欄位（探測工具輸出 `None`）。測試 `:1567-1620` 把 canary 失敗改掉後被擋下。
  - audit hook：分數收據必須含 `custody_access_guard_sha256`（等於最終凍結的依賴角色）、`protected_custody_root_sha256`（等於實際保管根目錄的雜湊）、`custody_open_denied_attempt_count == 0`（`:1130-1148`）。
  - 開檔紀錄：`runtime_open_file_paths` 必須是非空、絕對路徑、已排序且不重複的清單；逐一解析後不得落在保管根目錄下；整份分數收據的序列化文字也不得出現保管根目錄字串（`:1149-1160`）。
  - 這三項各自獨立檢查、任一失敗就丟 `PrelabelGateError`，**缺一不可**。guard 角色也加進必需的依賴角色與 readiness 的 `reviewed_sha256`（`:871`、約 `:1035`）。這些檢查對不同身分的情形同樣生效（較嚴格，沒有問題）。
- **probe**（`s7_edb_custody_permission_check.py`）：新增 `--canary-file`，必須在保管目錄內、存在、非 `.atr`、非空；實際 `open(...,"rb").read()`，記錄 errno、位元組數與內容雜湊，不寫路徑與檔名。同身分（以 uid 與目錄擁有者比對）一律記為 `SAME_IDENTITY_DISCLOSED`。
- **可用性與限制**：見 R2-3（探測未綁定真實目錄）與 R2-4（guard 供計分器使用的注意事項）。

#### 2.4 guard 模組能否被之後的計分器正確使用
`s7_edb_model_access_guard.py:20-97` 的介面是 `start_audit(custody_root)` → 模型程式讀輸入與計分 → `stop_audit(audit)` → `audit.evidence()`。`evidence()` 回傳的鍵（`custody_access_guard_sha256`、`protected_custody_root_sha256`、`custody_open_denied_attempt_count`、`runtime_open_file_paths`；多一個 `mechanism`）與 orchestrator 檢查的欄位名稱**完全對得上**，`runtime_open_file_paths` 是排序且去重的絕對路徑字串，滿足 orchestrator 的格式條件；hook 全程序永久安裝、只有 `open` 事件，不遞迴（解析路徑只用 `stat` 類呼叫）。**可以直接用**，但計分器審查時必須確認下列條件（R2-4）：
1. `start_audit` 要在載入**任何**模型輸入、權重與訊號之前呼叫，`stop_audit` 要在最後一次讀檔之後；並把 `evidence()` 的鍵攤平到分數收據頂層，不要巢狀。
2. 只涵蓋**本程序**的 Python 層級 `open`。`multiprocessing`／DataLoader 的 `spawn` 子程序沒有 hook；`fork` 子程序的開檔紀錄只留在子程序的副本，不會回到父程序的證據。計分器若用多程序，需各自安裝並合併證據，否則限制為單程序。
3. 原生程式庫直接讀檔（例如 safetensors 這類 Rust／C 實作、`mmap` 傳 fd）不產生 Python 的 `open` 事件，guard 看不到；`os.scandir`／`os.listdir`／`os.stat` 也沒有被擋（只擋 `open`）。這是已揭露的限制，修正案已寫明「不是作業系統層級的隔離」。
4. `signal_root` 與 `score_root` 必須在保管根目錄**之外**，否則計分器自己讀訊號就被 guard 擋下，或迫使收據出現保管路徑；orchestrator 目前沒有明確檢查這點（只檢查輸出路徑不與它們重疊）。
5. 收據裡的 `runtime_open_file_paths` 是本機絕對路徑（含使用者家目錄、模型檔位置），分數收據會被 push 到 GitHub。請決定是否可公開，或改為只記相對於 repo／模型根目錄的路徑；若改，要與 orchestrator 的「絕對路徑」檢查一起改。

#### 2.5 N-4／A4 §2【部分解決】
- **兩種原因與必填說明**（`_recompute_from_persisted_labels_core_impl`）：`reason` 只接受 `TRANSIENT_FAILURE`／`EVALUATOR_DEFECT`；`reason_detail` 必填且 ≤ 1000 字；暫時性失敗不得帶修正案；缺陷修正必須帶修正案名稱與 diff 檔（`:2209-2226`）。原因、說明、修正案、diff SHA、舊／新 evaluator SHA 都寫入 `RECOMPUTE_STARTED`／`COMPLETED`／`FAILED` 事件與輸出摘要。
- **暫時性失敗**：必須是**尚未完成**的解封（`completed` 為空）、`UNSEAL_ATTEMPT_FAILED` 的 `exception_type` 屬於 `OSError`／`TimeoutError`／`ConnectionError`／`URLError`，且 evaluator SHA 與凍結值相同（`:2366-2382`）。
- **缺陷修正**：只允許 evaluator 依賴改變。`_verify_dependency_hashes` 只對「凍結 evaluator 角色那一個依賴路徑」放行新 SHA（`:592-628`），`changed_roles` 必須恰好等於 `{custody_evaluator: 新 SHA}`（`:897-908`），readiness 的 `evaluator` 欄位以凍結角色值比對；orchestrator、converter、codebook、core、guard 等任何一個改變都擋下。同時機械核對：全部凍結輸入雜湊與 ledger 相同、標籤收據雜湊與 ledger 相同、排除 tripwire（11／62／類別）仍成立、分數收據與逐段窗長指派的雜湊（`:2475-2538`）。修正前後結果都保留（`previous_summary_sha256`、輸出為新檔）。測試 `:1979-2150` 走完整條路。
- **2 次上限**：以 ledger 中 `RECOMPUTE_STARTED` 的數量計（失敗的重算也算一次）；第三次寫入 `RECOMPUTE_BLOCKED`（狀態字串 `TRANSFER_BLOCKED_COMPUTE`）並拒絕（`:2227-2250`）。被驗證擋下、未實際計算的請求記為 `RECOMPUTE_REJECTED`，不計入上限。測試 `:2086-2124`（以注入一個 `RECOMPUTE_STARTED` 事件模擬第二次）。
- 殘留見 R2-2、R2-5。

#### 2.6 N-5～N-9
- **N-5【已解決】**：`_validate_signal_receipt` 加入 `set(entries) == roster × segments`（`:228-237`），測試 `test_signal_preflight_rejects_out_of_roster_segment_key`（`test…:583`）。
- **N-6【已解決】**：ledger 預約時要求 GitHub 回傳的 **commit 時間**早於預約時間，並把 commit SHA 與兩個時間寫入預約事件（`:1252-1330`）；自述的 `attested_at_utc` 不再是唯一時序依據。測試 `test…:953-967`。`reviewer_model`、`run_ordinal`、`runner_sha256` 仍是自述字串，維持【輕】（我上一輪已接受）。
- **N-7【已解決】**：測試的假指標改成隨記錄不同的基準與差值（`test…:2404-2411`），群差值不再全相同，bootstrap 與群平均對順序有鑑別力；以兩個 `PYTHONHASHSEED` 的子程序比較整份輸出雜湊。
- **N-8【已解決】**：預約前的閘門失敗現在寫入 `PRELABEL_GATE_FAILED`（含各輸入雜湊與 orchestrator SHA；`_run_unseal_impl`，`:2014-2080`），之後可用 `RETRY_AFTER_PRELABEL_GATE_FAILURE` 重新預約；只留下預約事件的中斷維持 fail-closed 並寫入 A4 §3（測試 `test…:969-995`）。
- **N-9【已解決】**：兩份凍結收據的所有工具、guard、導出工具、權限探測與測試 SHA、測試數 63、PREREG SHA 都與目前檔案相符（我逐一重算）；`readiness_review_status` 標為內部增量審查完成、外部審查待辦，這次審查完成後需更新。

---

## 3. 殘留與建議

### R2-1【輕】orchestrator 不重新導出 DEV 群差值
`s7_edb_unseal_orchestrator.py:1048-1105`

orchestrator 驗證導出檔與 MDD 收據彼此一致、綁定 Phase 1 的 SHA，但**沒有**對 Phase 1 結果呼叫 `derive_group_differences` 比對向量；若有人同時改導出向量、MDD 收據與分數收據的綁定並 push，orchestrator 不會發現（CLI 會）。影響限於解讀用的 MDD，不影響判定，所以只列【輕】。建議在 `_validate_prelabel_contract` 加一行：以 `phase1_result` 重新導出並要求等於導出檔，並補一個以 orchestrator 為入口的竄改負例（現在竄改測試只在 CLI 層）。

### R2-2【中】`EVALUATOR_DEFECT` 路徑沒有機械核對「這個 diff 就是這個缺陷修正」，新 evaluator 也沒有被審查
`orchestrator:2364-2393, 897-908, 1017-1036`；`test…:1986-2062`

- `evaluator_defect_new_sha256` 取自**目前磁碟上的 evaluator**（自我指涉），只要與凍結值不同就算「已修正」。
- diff 檔只檢查「存在於 repo 內」，並記錄 SHA；沒有檢查它與新舊 SHA 的關係（測試用的 diff 是一行說明文字）、沒有要求已 commit／push，`amendment_id` 是任意字串，不必出現在 PREREG。
- readiness 的 `evaluator` 欄位在這條路徑使用**凍結值**，也就是 `READY_TO_SCORE` 審查沒有涵蓋新的 evaluator。evaluator 控制判定規則（5% 閘門、CI、單位門檻），缺陷修正與規則改動在機器上無法區分；目前只靠「輸入都沒變」的核對，沒有 evaluator 輸出的差異檢查。
- 建議（任選其嚴格程度，並在修正案寫明）
  1. 要求修正案與 diff 已 commit 並以 GitHub verifier 驗證（沿用推送證明），且 `amendment_id` 必須是 PREREG（雜湊綁定）中存在的標題；
  2. 用凍結 evaluator 的 git blob（由最終凍結的 commit 取得）套用該 diff，結果的 SHA 必須等於新 evaluator SHA；
  3. 要求一份綁定新 evaluator SHA 的增量審查收據（可以是這種審查文件），或在摘要中並列「凍結版 evaluator 的輸出」與「新版輸出」的差異清單；
  4. 若主模型決定接受現狀，請在修正案寫明「缺陷修正路徑的 diff 與新 evaluator 未被機械核對與審查，由修正案文字與保留前後結果負責」。
- 這項不影響計分，但影響解封後的完整性，所以判為【中】。因為修改 orchestrator 會改變它的 SHA，建議與計分端審查一起處理。

### R2-3【輕】權限探測沒有綁定到真實保管目錄
`orchestrator:938-985`；`s7_edb_custody_permission_check.py`

收據的 `annotation_directory_path_sha256`、`canary_path_sha256` 只檢查格式，沒有與實際保管根目錄比對。對任意目錄跑一次探測也會產生合格收據。orchestrator 已經在算 `protected_custody_root_sha256`（分數收據用），建議同樣要求 `annotation_directory_path_sha256 == sha256(custody_root/records)`、`canary_path_sha256` 在該目錄之下（探測工具已知真實路徑，可把雜湊改成「相對保管根目錄」的形式）。canary 檔內容的雜湊也建議在修正案中預先寫下（`canary_sha256` 目前沒有預期值）。

### R2-4【中】guard 供計分器使用的條件
見 §2.4。這些是計分端審查時要核對的清單，不是目前程式的缺陷；其中第 4 項（`signal_root`／`score_root` 必須在保管根目錄之外）建議由 orchestrator 加一條預檢，第 5 項需要主模型決定。

### R2-5【輕】暫時性失敗的適用範圍較窄
`orchestrator:2366-2382`

- 暫時性重算只在「解封**尚未完成**」且最後一次失敗事件是暫時性例外時成立。若解封完成後某次重算（缺陷修正）自己發生 I/O 失敗（`RECOMPUTE_FAILED`），之後無法再以 `TRANSIENT_FAILURE` 重試，因為判斷依據是原始解封的終止事件，而不是最近一次重算的失敗。
- 暫時性類別只以例外類別名稱判斷（`OSError` 等），`PermissionError`、`FileNotFoundError` 等子類別名稱不在清單中。
- 建議：以「最近一次 `UNSEAL_ATTEMPT_FAILED` 或 `RECOMPUTE_FAILED`」為依據，並以 `isinstance` 判斷，或由 ledger 記錄例外的基底類別。2 次上限仍然適用，所以風險不大。

### R2-6【輕】N-3 矩陣仍缺幾個情境
`test…:1429-1565`

- guard 證據的各項子條件：guard SHA 不符、`custody_open_denied_attempt_count > 0`、`runtime_open_file_paths` 含保管根目錄下的路徑或未排序、收據文字含保管根目錄字串。現在只測了「缺 `protected_custody_root_sha256`」。
- orchestrator 入口的竄改導出向量（R2-1）。
- `SAME_IDENTITY_DISCLOSED` 但 `same_account_or_agent == False`，與 `VERIFIED` 但 `same_account_or_agent == True` 的拒絕。
- 預約後、標籤打開之前的失敗再重試，連續兩次後的事件順序（已測）；`RECOMPUTE_FAILED` 的記錄（未測）。

### R2-7【輕】`PRELABEL_GATE_FAILED` 的寫入範圍
`orchestrator:2014-2082`

- 包裝層對任何由呼叫端傳入的 `ledger_path` 都會記錄（包含被「非標準路徑」檢查擋下的情形），並 `mkdir` 父目錄。正式 CLI 固定了路徑，影響很小；建議只在路徑等於標準路徑時寫入。
- 閘門失敗之後，可以用**不同**的分數收據重新預約（`RETRY_AFTER_PRELABEL_GATE_FAILURE` 不比對輸入雜湊）。這發生在標籤之前，且失敗事件已記錄各輸入雜湊，所以可稽核；PREREG §6 第 8 點允許「標籤打開之前的失敗可以機械式修正並記錄」，我接受。請在操作手冊寫明：分數演算法不得因此更動。

### R2-8【輕】狀態欄位
`readiness_review_status` 目前是「內部增量審查完成、外部審查待辦」；這份增量審查完成後請更新。若依 R2-2、R2-4 修改 orchestrator，它的 SHA 會變，兩份凍結收據與 readiness 綁定都需要重寫。

---

## 4. 結論

- N-1、N-3、N-5～N-9 已處理；A4 的三項補償控制在 orchestrator 中**缺一不可**，guard 的輸出格式與 orchestrator 的檢查一致、可以被計分器直接使用；受控重算的兩種原因、必填說明與 2 次上限都已實作並測試。converter、core、codebook、稽核入口、evaluator、exporter 沒有被動到，稽核 PASS 與標籤規則不受影響。63/63 通過。
- 沒有發現會阻擋計分的功能性缺陷。【中】項 R2-2（缺陷修正路徑的核對與審查）與 R2-4（guard 的使用條件）屬於解封前應決定並寫明的事項，**不阻擋**計分端接線的實作；建議在計分端審查時一併處理，若主模型選擇接受現狀，需以修正案明文記錄。
- `READY_TO_SCORE` 本身要等計分器與四種收據的產生者完成後才能判定（M-10）；除計分端之外，工具已就緒。

READY_TO_SCORE_PENDING_SCORER
