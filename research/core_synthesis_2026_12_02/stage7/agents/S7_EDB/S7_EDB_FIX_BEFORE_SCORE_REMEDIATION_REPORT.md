# S7_EDB `FIX_BEFORE_SCORE` 修正報告

日期：2026-12-11  
依據：`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md`  
狀態：**程式修正與合成驗證完成；尚未解除鎖定或進入正式評分。**

## 修正摘要

- **推送驗證（S-1、L-2）**：GitHub commit SHA、路徑及分數收據 SHA 改由獨立推送證明提供，不再寫在分數收據內。驗證器檢查 commit、預設分支祖先關係、時間、收據位元組，以及 Phase 1、DEV 資格、READY_TO_SCORE、授權、sanitized chain 與 MDD 檔案的遠端位元組。補上假 opener 測試，涵蓋成功、位元組不符、非祖先與 HTTP 失敗。
- **前置綁定與鏈驗證（S-2、M-1、M-8）**：機器核對 Phase 1 結果中的 DEV 判定與最終組合、MDD 收據的 Phase 1 SHA 與 62 群分母，以及分數收據對所有指定前置收據的 SHA。sanitized chain 驗證改用真實欄位，並以已提交的鏈、名冊及群配對摘要測試正例；負例使用刻意不完整的合成鏈。
- **受控入口及 D-6 ledger（M-2、M-3、L-5、L-8）**：正式 `run_unseal` 不接受可替換 loader、GitHub verifier、metrics、名冊規模或 custody 根目錄的參數；裸 evaluator 入口已移除。ledger 區分標註存取前失敗與標註存取後失敗：前者可記錄同一凍結輸入的重試；後者只能由受 ledger 管控的已持久化標籤重算入口處理。CLI 以互斥旗標區分首次解封與重算，custody 路徑固定。
- **稽核 tripwire（M-4）**：標籤產生後、計算指標前核對 11 筆契約排除、62 個含 signal-0 區間的群，以及各排除類別計數與凍結稽核摘要一致。
- **權限及 exporter 執行期證據（M-5、M-6）**：新增保管目錄權限探測工具；同一身分的限制如實揭露，不視為已拒絕存取。Exporter 加入 Python 執行期開檔稽核、拒絕 `.atr` 開啟，並將來源檔 SHA／大小證據寫入匯出收據。驗證要求每筆名冊均有 `.hea` 與 `.dat` 開啟證據。
- **跨程序穩定性與成功路徑（M-7、M-11）**：聚合時固定排序；以兩種 `PYTHONHASHSEED` 子程序比較完整合成輸出雜湊。Orchestrator 合成成功路徑覆蓋 89 筆、11 筆排除及 62 群，另測試 ledger 重試／消耗、tripwire、真實鏈與 GitHub 驗證。
- 兩份凍結收據已更新工具與測試 SHA、測試數及狀態；標註／評分未執行的狀態仍維持未執行。

## 驗證結果

- `python3 -B -m unittest -v test_edb_annotation_core.py test_s7_edb_preparation.py`：**52/52 通過**（核心 25、準備測試 27）。
- `python3 -B -m py_compile`：orchestrator、evaluator、exporter、權限探測工具及兩份測試檔通過。
- `git diff --check -- research/core_synthesis_2026_12_02/stage7/agents/S7_EDB`：通過。
- 本次主要檔案 SHA-256：
  - orchestrator：`63e2ababcc6905430f79254da2ff3e762316954331c7ba550e2a6eeb5a1695b1`
  - evaluator：`6922776f7a9415b5e4683f25d5a3b08fc5a4559afa98e950c219ad9c9f15169c`
  - exporter：`8293eedda7d53639d31ad5f08c00575a9e66355c816d3577df206b7852856b71`
  - 測試檔：`0dd158edc620ab5666f3f8744eb29dae94510e6d471f7ac6c7f965dcd9341300`

## 未執行事項與後續門檻

- 未匯出真實訊號、未讀取標註或排除記錄 ID、未產生正式分數、未解封、未重跑稽核、未 commit／push。
- 權限探測只以合成目錄測試；真實 custody 權限仍待保管端執行並提供收據。Exporter 的 runtime 證據也只做合成測試，未執行正式匯出。
- 最終組合產生後的 EDB scorer 接線與跨程序位元重現仍屬後續工作（M-10）。Phase 1 正式結果與對應 MDD 收據尚未提供；兩份凍結收據均標示待增量外部 Sonnet 唯讀審查。**本報告不構成 `READY_TO_SCORE` 或解封授權。**
- 未修改 Stage 5、annotation core、codebook、稽核入口或 converter。
