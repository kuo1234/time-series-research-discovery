# Opus ONLINE｜自審

## A. 第五次審查 §4.1

| 要求 | 狀態 | 依據 |
|---|---|---|
| donor／target 依實際串接長度計算，#780 K=16 取 16～31 | 已做 | `logic.joint_reference_layout`、`run_preflight.reference_bank_ids(include_self=)`；`test_review5` 的 #780 端到端測試 |
| 條款不允許的組合明確標為不可用 | 已做 | 逐臂原因，例如 `C_self: self_prefix_windows_5_lt_K_16`；`tables.md` T5 |
| 核對 3／55／77 | 已做 | `test_review5.test_review5_reachable_counts_3_55_77`；v2→v3 共 2,200 格全部相同，舊錯誤布局在 v2 實際沒有觸發 |
| 事件內／逾時／未命中＋延遲 | 已做 | `logic.online_event_outcomes`；T1、T1e |
| 同一告警涉及多事件的計數規則 | 已做（規則與單元測試）；真實資料未出現 | 事件層各自判定，告警層只算一次（事件內 > 逾時重疊 > 正常）；E1 每條只有 1 件事件，計數為 0 |
| 主分數 s+239 發布，不用離線 K 或回填 | 已做 | `emitted_at` 不得早於 `ready_at`（否則拋錯）；主政策不使用 NMS |
| 輸出 query_start、ready_at、emitted_at、參考數、門檻、回退理由 | 已做 | lab `windows.csv.gz`；`results.csv` 有 `fallback=none` 與 raw／z 門檻 |
| 未來替換測試 | 已做 | CPU：`test_review5`；GPU：v3 鏈中通過、新驗證器 legacy 核可；新程式另跑一次（REPORT §5b） |
| 先 PLAN、提交推送後才計算 | 已做 | `b464837e`（PLAN）早於任何 v3 數字；第六次補充 `4d6ee474` 早於新表 |
| 舊 v2 逐格對照 | 已做 | `v2_vs_v3.md`：0 格變動 |
| F1 線上 vs ppp、fff；說明與 61.40% 的差距 | 已做 | REPORT §1–§2 |

## B. 第六次審查 §4

| 要求 | 狀態 | 依據 |
|---|---|---|
| 4.1 結構上限 71/109、組等權 46.08% | 已做（自行重算，數字一致） | T0 |
| 4.1 分報可達、可校準、事件內、逾時、漏報 | 已做 | T1、T1e |
| 4.1 校準數（< 100 的 71 條）與正常誤報 | 已做 | T1d、T1 |
| 4.1 單點事件另列 | 已做 | T1b：20 件，可達 0 |
| 規則：按輸入 SHA 去重 | 已做 | T1c（78 個鍵；分「任一切點」與「所有切點」） |
| 4.2 高：每次啟動與續跑都完整驗證證據 | 已做 | `approval.py`；`run_online.check_evidence` 在每次啟動與續跑時重驗；`run_review5.sh` 對既有證據跑嚴格檢查，失敗就停 |
| 原子寫入核准紀錄、SHA 進 manifest | 已做 | `write_approval`（tmp＋fsync＋replace）；`signature.future_replacement_approval` |
| 判定盲點（未計分臂被跳過、空集合 all、負對照） | 已做 | 檢查的臂必須等於已計分臂；因果臂不能為空；fff 必須有反應 |
| 回歸：失敗檔、截斷檔、空臂、負對照失效、改版後舊檔、成功續跑 | 已做 | `test_review6.EvidenceTests`（10 項） |
| 驗本次 v3 證據 | 已做 | legacy 模式 VALID，臂集合與 v3 records 一致；新程式證據與 v3 分數 SHA 綁定（§5b） |
| K=1500 cross → not_run_by_design；94／77 | 已做 | 新程式改標；v3 在 `tables.py` 改標 330 列；`test_review6.K1500Tests`；REPORT §4 列成本，不加跑 |
| 4.2 中：來源檢查改為完整序列＋資料摘要 | 已做 | `source_ledger` 檢查排序後完整相等且無重複，並比對 token SHA；重複 ID 與資料錯位的反例測試 |
| NMS 時刻函數限縮註解 | 已做 | docstring 改為下界、只供回溯；用審查的 201 窗反例做測試 |
| 4.2 中：報表完整性 | 已做 | `completeness()`：每臂 109 個不同 ID、事件列數＝事件數＝三類分類總和＝宣告值、不可評分列有原因；封存差值缺失 0 且最大差 0 才寫「complete and identical」 |
| 規則：窗分數用 float64 逐窗平均 | **未做（偏離）** | v3 不中止；用門檻邊際分析代替（REPORT 偏離 3） |
| 規則：同分範圍 | 部分 | 主政策是門檻，不排名，沒有同分問題；回溯 top-1% 用起點早者優先，沒有另報同分範圍 |

## C. 資料界線

- 只讀 E1 標籤（runner 內部，cohort guard），未讀 E0。PREFIX `series.csv` 只取 E1 ID 的列；PREFIX 點分數封存只開 E1 ID、只讀分數。未來替換證據與成本 gate 不讀標籤（`labels_read=false`）。
- 未碰 Part V、kuo 主機、EDB、CONFIRM、任何封存資料。沒有編輯任何 `PREREG_*` 或 `STAGE12_LOG.md`。

## D. 重現核對（實際跑過）

- 本機與 lab：49 項 CPU 測試、`test_runtime_parity`、`test_prefix` 都通過。
- `tables.py --check`、`compare_v2.py --check`、`check_review6_fr.py --check` 都通過，三者都不寫檔。
- lab 新程式證據鏈（`REVIEW6_EVIDENCE_ONLY=1`）status 0：測試、成本 gate SHA 與內容驗證、GPU 未來替換 PASS、approve、verify；兩個目標的分數 SHA 等於 v3。
- 用新 reporter 重建 v3：`results.csv`、`events.csv` 與原檔位元相同；`windows.csv.gz` 解壓後 SHA 相同。
- B2 重拼接與 PREFIX 封存值逐點差 0（三臂各 106/106 條，無缺失）。

## E. 已知限制與可能錯誤

- E1 已曝光、只有 9 組（3 組各 1 條）、78 份不同輸入；主比較的負差只來自一組，這是探索性描述。
- 「F1 的優勢在誤報」是描述，沒有在相同誤報率下比較召回。若要比，需事先固定誤報率的匹配規則。
- C-self／R-cross 對事件完全不靈敏，機制沒有驗證；也可能是尚未找到的錯誤（ledger 只證明索引與資料來源正確，不證明白化後的幾何合理）。
- v3 由修正前的程式產生：結構性修正（ledger 嚴格化、核准機制）沒有作用在 v3 的執行過程，只以事後 legacy 驗證與新程式分數 SHA 綁定代替。
- B1→B3 把「點拼接 → 窗分數」與「格點」兩個改變合在一步，沒有再拆。

## F. 我認為結論可能錯的地方

- 「發布時刻是最大損失」依賴事件定義：E1 的單點事件有 20 件，它們必然逾時；若換成區間事件為主的資料，B4→B5 的損失會小很多。
- ppp 的事件內召回較高，可能主要是告警多：133/1000 的誤報率下，隨機告警也會命中不少事件。若用等誤報率比較，F1 對 ppp 的結論可能反轉成 F1 較好，不能從本表推斷任一方向。
