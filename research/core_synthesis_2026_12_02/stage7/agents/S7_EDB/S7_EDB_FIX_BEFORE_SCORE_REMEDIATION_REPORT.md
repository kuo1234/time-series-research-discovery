# S7_EDB `FIX_BEFORE_SCORE` 修正報告

日期：2026-12-11  
依據：`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md`  
狀態：**程式與合成驗證完成；正式評分／解封仍阻擋。**

## 本輪完成

- **單一系統選擇與 MDD**：選擇器依登錄門檻優先判斷 P2 readout，再判斷 P1 資格，否則 `BLOCKED`；缺少或格式錯誤的 Phase 1／Phase 2 輸入 fail-closed。DEV 群差由所選系統 OOF 列重導出，MDD 綁定 Phase 1、Phase 2、selection 與差值收據。
- **Scorer 固定入口**：新增單一 Python scorer entrypoint。先安裝 process-local open hook，再驗證 final-freeze、契約、依賴雜湊、signal／名冊及選擇收據，最後才載入 scorer 和權重。輸出驗證 89×45 完整格、finite score、arm/window 合約、逐項 SHA 與相對路徑稽核 token；子程序建立仍拒絕。完整 freeze SHA 由入口執行時讀取，避免 scorer contract 與 final-freeze 互相包含而產生循環雜湊。
- **P2 最終系統契約**：P2 scorer contract 必須綁定完整序列上下文、固定三個 seed、ensemble、Phase 1／Phase 2／selection SHA、EDB 窗格、scorer module、固定入口與模型 bundle；inference contract 逐一綁定 seed 權重與上下文 artifact。scorer contract 以 final-freeze descriptor 凍結，不列入自身 dependency inventory。
- **正式前置核對**：Orchestrator 重算選擇與 DEV 差值，核對 scorer contract／score receipt／dependency inventory 及 GitHub 遠端位元組；P2 路徑要求完整 P2 freeze artifact。固定 canary、canonical custody root 與權限 probe 均保留 fail-closed。
- **Evaluator defect 重算**：要求 immutable frozen evaluator、由 frozen source 重建的精確 `git diff`、Sonnet 唯讀核准與獨立 push attestation；GitHub 必須證明 amendment commit 在 default branch，並逐位元核對 evaluator 與 diff。重算實際載入經核准的 evaluator 檔案。
- **合成重放**：兩個獨立 Python 程序以不同 `PYTHONHASHSEED` 重跑 89×45×2 合成 score grid，逐檔 SHA 相同；固定入口另測 hook 先於 scorer import、finite/window/arm 邊界及收據寫入。

## 驗證結果

- `python3 -m pytest research/core_synthesis_2026_12_02/stage7/agents/S7_EDB -q`：**75 tests、98 subtests 通過**。
- `python3 -m py_compile research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/*.py`：通過。
- `git diff --check`：通過。
- 再核對凍結基線 SHA，均未變：
  - Annotation core：`3fcc4f27f53ea4a5945ddbf62aa20002893590b2b49282bc5968dd8f2675d0b6`
  - Codebook：`b71fa0b9c7a58bc3147dddb004bb8aa01640ad845fcd3199226bd7157303d4bb`
  - Audit entry：`e905ecef6856f45cc25c89e2fb5b51b482db319dd7a7f7b5518c1bb467b4e2f6`
  - Converter：`4b85c4df2625fac47cd222fcaa10bdf5083dff3f742ef37647f708780990827f`
- 本輪主要工具 SHA-256：
  - Orchestrator：`bac0482c9c7e52274d8fc26353ac14c1b28f4ed07daf1f735894e1282420d20e`
  - Model-access guard：`736cf18b42fb18936ddcd9a4c2cbf8ed8b77108934630b3e040013da38907d9d`
  - Scorer entrypoint：`23c1777ab947973f1dd7233f77b1e6d285e6e8c29b23520bb5159883744ac459`
  - System selector：`03c82492a57900b23501874276fa69b00abd1a7ea6d092c6aece142fc55b8317`

## 未執行與剩餘 gate

- 未讀取標註或 exclusion ID、未匯出真實訊號、未產生真實 EDB 分數、未解封或重算真實標籤；未 commit／push。
- 尚無可驗證的正式 Phase 1／Phase 2 結果與實際完整 P2 artifact bundle。即使選擇器或 synthetic contract 測試通過，也不能代替這些輸入；正式 gate 仍不得視為 `READY_TO_SCORE`。
- 尚待保管端提供真實 custody 權限／canary 收據，並待獨立外部唯讀審查。此報告不構成評分或解封授權。
