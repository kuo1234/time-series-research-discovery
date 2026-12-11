# S7_EDB `FIX_BEFORE_SCORE` 修正報告

日期：2026-12-11  
依據：`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md`  
狀態：**程式與合成驗證完成；正式評分／解封仍阻擋。**

## 本輪完成

- **單一系統選擇與 MDD**：A7 選擇順序為 P3-RANK → P3-PATH → P2 → P1 資格 → `BLOCKED`；P3 內固定取第一個合格臂，兩臂皆合格時必取 RANK，不按點估計挑臂。缺欄、非有限值或不一致的 P3／INCART 結果 fail-closed。DEV 群差以所選系統 OOF 指標減 B0 重導出，MDD 綁定 Phase 1／2／3、INCART、selection 與差值收據。
- **Scorer 固定入口**：新增單一 Python scorer entrypoint。先安裝 process-local open hook，再驗證 final-freeze、契約、依賴雜湊、signal／名冊及選擇收據，最後才載入 scorer 和權重。輸出驗證 89×45 完整格、finite score、arm/window 合約、逐項 SHA 與相對路徑稽核 token；子程序建立仍拒絕。完整 freeze SHA 由入口執行時讀取，避免 scorer contract 與 final-freeze 互相包含而產生循環雜湊。
- **P2 最終系統契約**：P2 scorer contract 必須綁定完整序列上下文、固定三個 seed、ensemble、Phase 1／Phase 2／selection SHA、EDB 窗格、scorer module、固定入口與模型 bundle；inference contract 逐一綁定 seed 權重與上下文 artifact。scorer contract 以 final-freeze descriptor 凍結，不列入自身 dependency inventory。
- **P3 最終系統契約**：P3 路徑另外綁定選中的 P3 臂、Phase 3 evaluation／INCART 位元組、全池訓練資料、B0／P1 專家、三個 seed 權重、ensemble、完整序列上下文及 45 段推論契約；P3 scorer 與 inference contract 都須對應同一選擇收據。
- **正式前置核對**：Orchestrator 重算選擇與 DEV 差值，核對 scorer contract／score receipt／dependency inventory 及 GitHub 遠端位元組；P2／P3 路徑各自要求完整 final-freeze artifact。固定 canary、canonical custody root 與權限 probe 均保留 fail-closed。
- **Evaluator defect 重算**：要求 immutable frozen evaluator、由 frozen source 重建的精確 `git diff`、Sonnet 唯讀核准與獨立 push attestation；GitHub 必須證明 amendment commit 在 default branch，並逐位元核對 evaluator 與 diff。重算實際載入經核准的 evaluator 檔案。
- **合成重放**：兩個獨立 Python 程序以不同 `PYTHONHASHSEED` 重跑 89×45×2 合成 score grid，逐檔 SHA 相同；固定入口另測 hook 先於 scorer import、finite/window/arm 邊界及收據寫入。P3 selector 的合成負例逐項覆蓋 Holm、P3_EFFECTIVE 門檻、P3−B0／UCR／INCART 守衛、RANK/PATH 固定順序、缺欄與非有限值。

## S7-P3 → S7-EDB 最小產物介面

P3 的 DEV evaluation 與 INCART transfer 介面沿用現有實作者 schema；selector 會自行重算 Holm step-down 值及每臂 decision。**目前沒有可驗證的 P3 全池 EDB final-model bundle／scorer contract；以下 EDB freeze 欄位是供 P3 實作者採用的最小接線契約，不代表已有正式模型產物。**缺檔或契約不符時維持 fail-closed。

### 1. P3 OOF evaluation

- JSON `schema = "s7-p3-oof-evaluation-v1"`，需有 `cohort_n`、`primary_arm_minus_P2`、`holm_family`、`secondary`、`per_id_metrics`。
- `primary_arm_minus_P2` 必須剛好含 `P3-RANK`、`P3-PATH`。每臂需有正確的 `left`、`metric = "VUS-PR"`、`overall` 及 `UCR`／`TSB-MULTI`／`TSB-SINGLE` 三層；每個 summary 含有限 `delta`、`ci95_low`、`ci95_high`、正整數 `n_series`、`n_groups`，且 CI 不反轉。另需 `raw_p_centered_group_bootstrap`、`holm` 與 `decision`。
- `holm_family.arms_in_fixed_order` 必須是 `["P3-RANK", "P3-PATH"]` 且 `alpha = 0.05`；`adjusted_p_values` 必須同時列出兩臂。selector 由 raw p 重算 adjusted p／rank／reject flag 並核對兩處序列化結果，再依 P3 門檻重算 decision。
- `secondary[arm].minus_B0` 必須提供 VUS-PR 的 overall 與三層 summary，作為 A7 的 COMBINATION_EFFECTIVE 與 UCR 守衛輸入。
- `per_id_metrics` 至少需有 `P1`、`B0`、`P2`、`P3-RANK`、`P3-PATH` 的同一完整 ID 集及有限 `VUS-PR`。P1／B0 要與 Phase 1 OOF 相符，P2 要與 Phase 2 P2 per-ID 值相符。

### 2. INCART transfer

- 以臂名為 key 的物件，兩臂都必須存在；各列採現有 `schema = "s7-p3-incart-transfer-v1"`，`contrast` 為 `"{arm} - P2"`、`unit = "patient"`、`custody_owner = "frozen S5-P5 D-B evaluator"`。
- `p5_db_bootstrap` 必須包含 `scope = "INCART"`、正確 `left = arm`／`right = "P2"`、正整數 `n_units`，以及有限 `difference`、`ci_low_2_5`、`ci_high_97_5`（下界不得高於上界）。A7 守衛使用 `difference >= -0.02`。

### 3. EDB final freeze（僅 P3 路徑）

- Final-freeze 收據新增 `p3_edb_contract`，schema 為 `S7_EDB_P3_FINAL_SYSTEM_FREEZE_V1`、狀態 `FROZEN`，並綁定 system ID、selected P3 arm、Phase 1 combination、Phase 1／2／3、INCART、selection SHA、`FULL_SEQUENCE`、45 × 40,000 樣本、seed IDs `20261208/09/10` 與三 seed probability-mean ensemble。
- `artifacts` 僅接受以下角色且各自以 `{path, sha256}` 綁定：`full_pool_training_data`、`b0_expert`、`phase1_expert`、三個 `seed_<id>_weights`、`three_seed_ensemble_bundle`、`full_sequence_context`、`edb_inference_contract`、`scorer_contract`。除 scorer contract 外，每項都須列在 final-freeze dependency inventory；所有檔案須存在於 repository 範圍內並通過 SHA-256。
- `edb_inference_contract` 採 `S7_EDB_P3_EDB_INFERENCE_CONTRACT_V1`，逐項綁定上列選擇／來源 SHA、完整序列範圍、45 段尺寸、三 seed 權重 SHA、ensemble bundle SHA 與 context SHA。
- scorer contract 維持 `S7_EDB_FROZEN_SCORER_CONTRACT_V1`，限定 arms 為 `["B0", "<selected P3 arm>_FINAL"]`，primary contrast 為該臂對 B0，並綁定同一 inference contract、model bundle、EDB 結果 SHA、固定 score entrypoint 與 dependency inventory。Artifact descriptor 路徑相對 repository；scorer contract 內的 `model_bundle_path`、`scorer_module_path` 相對 scorer-contract 所在目錄。
- scorer receipt 必須回傳並綁定 Phase 3／INCART SHA 及相對路徑、selection、MDD、DEV 差值、final freeze、roster、signal 與標準 custody／process 稽核欄位；orchestrator 對選擇、DEV 群差、MDD 與 scorer contract 再驗一次。這些契約本身不構成評分／解封授權。

## 驗證結果

- `python3 -m pytest research/core_synthesis_2026_12_02/stage7/agents/S7_EDB -q`：**82 tests、136 subtests 通過**。
- `python3 -m pytest research/core_synthesis_2026_12_02/stage7/agents/S7_P3/test_s7_p3_synthetic.py -q`：**16 passed、2 skipped**。
- `python3 -m py_compile research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/*.py`：通過。
- `git diff --check`：通過。
- 再核對凍結基線 SHA，均未變：
  - Annotation core：`3fcc4f27f53ea4a5945ddbf62aa20002893590b2b49282bc5968dd8f2675d0b6`
  - Codebook：`b71fa0b9c7a58bc3147dddb004bb8aa01640ad845fcd3199226bd7157303d4bb`
  - Audit entry：`e905ecef6856f45cc25c89e2fb5b51b482db319dd7a7f7b5518c1bb467b4e2f6`
  - Converter：`4b85c4df2625fac47cd222fcaa10bdf5083dff3f742ef37647f708780990827f`
- 本輪主要工具 SHA-256：
  - Orchestrator：`e764467d723cbfa058fcfa23203832b1f39b639ec50f27056faace4323dda984`
  - Model-access guard：`736cf18b42fb18936ddcd9a4c2cbf8ed8b77108934630b3e040013da38907d9d`
  - Scorer entrypoint：`9e08cd8a145ce97de666a841af0ae2822ae0632010f556527224ed06dcd9fd68`
  - System selector：`1da406d59fc8914ba70503044c8cc95ee8affbc699fbd41a1e4a8048614228d6`

## 未執行與剩餘 gate

- 未讀取標註或 exclusion ID、未匯出真實訊號、未產生真實 EDB 分數、未解封或重算真實標籤；未 commit／push。
- 尚無可驗證的正式 Phase 1／2／3 結果、INCART 轉移產物或實際 P2／P3 EDB final artifact bundle。即使選擇器或 synthetic contract 測試通過，也不能代替這些輸入；正式 gate 仍不得視為 `READY_TO_SCORE`。
- 尚待保管端提供真實 custody 權限／canary 收據，並待獨立外部唯讀審查。此報告不構成評分或解封授權。
