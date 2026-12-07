# S5-P1 報告：預先檢查失敗，依規則停止

【事實】本次只讀取預登記指定的 DEV-A 289 條、222 組與其 E21-A1 零訓練 grid/row；沒有讀 DEV-B 標籤、INCART、MCM 或 Stage 1 CONFIRM。沒有做新 encode、訓練、OOF 評分或 bootstrap；未使用 GPU 名額。

## 先決檢查

1. **視窗、欄映射與 soft target：通過。**【事實】289 條共 62,637 個視窗。所有視窗均為 240 點、stride 60，最後尾端視窗從 `T−240` 開始。單元測試確認欄 `j` 對應原始點 `s+16j … s+16j+15`，soft target 為該 16 點標籤平均；邊界 fixture 與逐序列測試全數通過。逐序列證據見 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/checks/geometry_soft_target_checks.csv`。
2. **一折一 epoch smoke test：未執行。**【事實】下述零訓練對照 parity gate 未通過；依硬規則在進入訓練前停止，所以沒有 smoke loss 結果。
3. **零訓練對照 VUS-PR parity：失敗。**【事實】按 E21-A1 的 289 條 grid，以 `lab.readout` 和 lab VUS-PR（`sw=100`）重算 `RAW_k3`、`RAW_x30`、`PCW_k3`、`PCW_x30`，共 1,156 組比較；其中 **578 組**差異超過預登記 `1e−6`，最大絕對差 **0.02344476202498813**。最大差案例：`374_UCR_id_72_Medical_tr_2500_1st_7000` 的 `PCW_k3`，重算 **0.47943377096726236**、E21-A1 row **0.5028785329922505**、絕對差 **0.02344476202498813**。完整逐序列比較見 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/checks/baseline_vus_parity.csv`。

【推論】E21-A1 runner 將 grid 存為 float16（`/home/p76141495/core2612/S4_MAIN/lab_remote/code/e21a_router.py` 的 `arrays[f"{space}_{k}"] = g.astype(np.float16)`），而 row 指標是以記憶體中的原始 `S[k]` 產生；因此用已量化 grid 重算與 row 的指標不一致，與目前觀察相符。這不是把容差放寬或改用其他精度的授權；預登記要求的 `1e−6` parity 未達成，故不採替代計算挽救。

檢查摘要及原始 log：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/checks/pre_oof_check_summary.json`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/checks/baseline_vus_parity_summary.json`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/checks/checks.log`。

## 預登記分析項目（均未執行）

- **主要對比：**M4 − PCW_x30，全體 DEV-A，VUS-PR；未訓練、未計算。
- **四個機制對比：**M1 − PCW_x30（監督讀出）、M3 − M1（時間情境）、M2 − M1（token 讀出）、M4 − M3（novelty 融合）；均未計算。
- **分層：**UCR／MULTI／NONUCR；未計算。
- **事件長度分層：**UCR 與 MULTI 依 manifest `event_len_median` 分短／長兩半；未計算。
- **操作點：**正常前綴 q99.5 校準的 event recall 與 point FAR；未計算。

## 判定

【事實】預登記的先決 parity gate 失敗。按任務硬規則，本次停止於檢查階段；沒有 OOF 指標或組級 bootstrap CSV，也沒有改用其他精度、放寬容差、調整模型或重跑來補救。

【推論】這是**執行前置檢查不相容，不能判為讀出路線的正／負研究結果**。預登記的主要對比判準（點估計 `≥ +.03`、CI 下界 `> 0` 且無分層顯著傷害）因此未評估；不據此宣稱升級或宣稱方法無效。已回報主模型決定下一步如何處置 parity 契約。

## 產物與重現

- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/s5_p1.py`：檢查、cache-only 準備、smoke、逐折逐模型訓練與評估腳本；本次只執行 `checks`，並在 parity gate 失敗時退出。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/run_one.sh`：GPU slot、程序數、可用記憶體檢查與最多一小時執行包裝器；本次未取得 slot。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/build_dev_a_event_manifest.py`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/dev_a_event_lengths.csv`：僅含指定 289 條 DEV-A 序列的事件長度 manifest 子集。
- parity 逐序列 CSV 與幾何測試證據位於 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/checks/`。
- 遠端工作目錄：`/home/p76141495/core2612/S5_P1/`。沒有產生逐點 OOF 分數、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/S5_P1_PER_SERIES_OOF_METRICS.csv` 或 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/agents/S5_P1/S5_P1_GROUP_BOOTSTRAP.csv`。

【事實】執行時使用 `S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt`；檢查階段未呼叫 token encoder。未 commit／push，亦未寫入 `/Users/kuo/Desktop/code/time-series-research-discovery`。
