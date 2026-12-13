# P4-ROUTE 執行與 INCART 準備清單（2026-12-13）

依 `569940f` 的 P4-A1、EDB-A9。這是看過 Phase 1 單元結果後提出的獨立主要比較，
未對跨階段的多重比較校正，不併入 P3 Holm 家族；推論限已曝光 DEV 的巢狀估計。

## DEV

- P4-A1：ROUTE、SERIES 均為 **531,240** 個可訓練參數。SERIES 用產生 ctx32 的
  序列隱向量平均取代 128 維局部向量，串接相同 50 維脈絡，七路權重跨視窗與欄共享。
  APP 仍逐欄計分。兩臂均通過 5 折 × 3 種子置換測試及全池合成空跑。
- LEN 依審查附錄原順序，以其他四折組等權訓練六輸出長度樹；資料庫分開取組等權最佳者
  僅供診斷。kuo sklearn 1.7.2 重播 Phase 1（586 條、286 組），相對 B0 分別
  +0.024994、+0.036351。`vus_pr_contrasts` 含主要、次要與各臂對 B0 的全體及分層 CI。
  只有 ROUTE − P2 參與判定；局部路由及優於長度規則的主張另看對 SERIES、LEN 的比較。

- kuo 實測可訓練參數：P2 530,212 → P4-ROUTE 531,240，**+1,028（約 0.194%）**。
  閘門第一層多 `12 × 64` 個權重；末層多 `4 × (64 + 1)` 個權重及偏置。
  固定順序 B0、R1a、R1b-x30、R1b-k3、R2、B0__T7_k3、APP。沿用 P2 的欄級
  rank logit、APP、train-only 標準化、18 維分數統計後接 ctx32、點機率重建與三種子平均。
- Phase 1 正式 JSON 的 `outer.fold_audit`：第 3 折選 T7，其他四折及全池選 B0。
  所以 P2 第 3 折是 `[T7,B0]`。P4 使用固定六路分數；逐折從中還原 P2 兩槽的
  context scaler，對照實際 P2 訓練記錄的分折、訓練順序、配方、種子、正例權重及步數。
  589 ID token 全量核對，586 ID 依共同遮罩訓練。正式核對在 P2 完成後、首次 fit 前執行。
- kuo CPU `run_p4_unattended.py --synthetic` 通過：合成 P2 預測、正式 S4 指標程式、
  縮小配方的 5 折 × 3 種子與全池 3 種子、權重回載。每折置換外折標籤後，比對所有種子
  模型張量、scaler、ensemble 預測與閘門；分數、閘門與判定 NaN 均拒絕，harm-first 通過。
  另測 P2 狀態原子替換喚醒與失敗停止。合成階段沒有 P4 正式結果。
- `~/core2612/S7_P4_RUN_20261213/`：`code_a1/` PID 3275331 接手 3215650，`run.log`、
  `STATUS.json`；以 inotify 等待 P2 正式完成，不占 GPU。使用共用 slot 6–9 之一，
  0.05 配額、總和 ≤0.95、至多 10 程序、可用 RAM ≥6 GiB。只釋放自己持有的 slot。
  正式輸出 `input_identity.json`、`P4-ROUTE.npz`、`gate_weights.npz`、
  `s7_p4_oof_evaluation.json`、`final/route_<seed>.pt`（含 scaler）。
  各序列先平均視窗與欄、再平均種子；閘門全體與各層為序列等權。
  主要與 B0 對比、AP 使用 10,000 次組級 bootstrap，seed 202712132101。

## P4-A2（597a418）

- kuo 的 `code_a2/` 獨立執行 `run_pt.py`（PID 3999888），以 inotify 等主臂完成。
  `PT/STATUS.json` 記錄 `pt_status`，主臂完成後同步至上層 `STATUS.json`，保留主臂結果。
  `PT/PT.npz` SHA-256：`63efdbb8a6b84627a7186b27a1ea029670fda3f5eda64ca89dd9beab3220f1de`。
  CPU 依正式 589-ID 清單對接資料收據，核對 NPZ 和 float64 x 摘要；逐筆 SHA 在 `PT/scores.json`。
- 逐通道含 d[0]=0，MAD、IQR 都為零的通道貢獻零。七固定專家依原六路後加 PT，
  再接 APP。53 維脈絡、8 路閘門，531,497 參數（相對 ROUTE +3×64+65 = +257）。
  逐點秩取全序列平均同秩 `(rank−0.5)/T`，每窗每欄 16 點中心化後乘 PT 權重，
  加在 sigmoid 後、重疊拼接前，不截斷。零權重測試含跨批、重疊與尾端，逐點完全相等。
- 10 項測試（含 A1）及 CPU 5 折 × 3 種子、全池 3 種子合成串接通過。
  `PT/s7_p4_pt_oof_evaluation.json` 主比較為 PT 臂減 ROUTE，另對 P2、B0，
  以 202712132345 做 10,000 次組級重抽，另列事件長度中位數 1 子集、AP、1% 事件召回。
  此為已曝光 DEV 的獨立比較，未跨階段校正、不併入 P3 Holm 家族，不參加 EDB 選擇。

## P4-A3（取代以上 SERIES 訓練與 PT 尾段規則）

- `code_a3/` 主臂 PID 4003576、PT PID 4003577。SERIES 在每次前向依序列 ID 對同批視窗
  的 hidden 欄求平均，閘門梯度回傳 APP；推論用最終權重對整條序列跨批求平均，只算一組閘門。
- ROUTE − P2 全體 VUS-PR 點估計 ≥ .02 時，用各折各種子 checkpoint 重新推論，
  先平均同序列的 softmax，再混合原七路 logits，最後拼接與平均種子。`mean_gate_control`
  報告 ROUTE 減平均閘門的 VUS-PR、AP 及分層 CI。合成空跑強制走此分支。
- PT 主結果只在覆蓋區加殘差。相同輸出另存 `PT-column-only`（關閉殘差）與
  `PT-A2-tail`（舊外插，僅診斷）。`tail_flips_to_corrected` 比較各自到修正規則的尾段
  入選、退出及翻轉數；點告警取全序列最高 ceil(T/100) 點，同分取較早者，與視窗 NMS 事件召回分開。
  Dot 反例第 279 點由 5.54408 降至 .5。12 項測試及兩條合成空跑通過。

## P4-A6 與平行評估（2026-12-14，早於任何 P2／P3／P4 數字）

- **SERIES straight-through（審查 F1 方案 A）**：訓練前向時，閘門輸入的數值是 `items[s].hidden_mean`（每個 epoch 更新的整序列快取，也是 ROUTE ctx32 用的那一份），寫法是 `hidden_mean + (pooled_batch − pooled_batch.detach())`，所以梯度仍經由當次的 hidden 回傳到 APP。同一個 batch 內，每條序列只能有一個快取平均，否則 fail-closed。測試：取同一序列的 1、2、3 個視窗，閘門都等於推論時的整序列權重（誤差 ≤ 1e-6）；APP 參數有梯度，其他序列的 token 梯度為 0。
- **方案 B 對照（不重訓，一律執行）**：重新載入各折、各種子的 SERIES checkpoint，每個視窗用自己的欄平均特徵算 softmax，再取整序列平均作為權重。輸出 `SERIES-window-mean-gate.npz`；`series_window_mean_control.formal_minus_control` 報告 SERIES 減對照的 VUS-PR、AP，含全體與分層 CI。ROUTE 平均閘門對照改由同一個 `replay_control` 執行。
- **fail-early（F2）**：主臂與 PT 臂在 GPU 預約之前，用載入的 P2 OOF 與 B0 對 20 條固定 ID 重算 VUS-PR，和 P2 評估 JSON 比對（容差 1e-9）。不一致就寫入 `P4_FAILED`／`PT_FAILED`，不開始訓練；收據寫在 `STATUS.p2_crosscheck`。
- **揭露（F3、F4）**：本池 596 筆資料收據的 `x` 全為 1 維，A2 的多通道規則沒有觸發。PT 點殘差的尺度未經訓練（由欄層級學到的閘門權重決定），請把 (a) `PT-column-only` 與主比較並列。
- **平行評估**：做法與驗證見 `S7_P3/S7_P3_IMPLEMENTATION_REPORT.md`（逐位元相同；合成 36 條加速 6.7×）。
- **kuo**：`code_a4/` 主臂 PID 4077879 接手 4003576，PT PID 4077880 接手 4003577，各自沿用原狀態檔，舊狀態存為 `STATUS.pre_par.json`。審查者留下的 `code_a3/.../S7_P1/__pycache__/s7_p1.cpython-312.pyc`，在確認沒有任何程序使用 `code_a3` 後已刪除；`code_a4` 中我自己測試產生的一個 `.pyc` 也已刪除。P4 樹 19 項測試、三條合成空跑均通過。
- **未實作**：P4-A4（排除 OPPORTUNITY 的敏感度、依家族的閘門權重、oracle 比例）與 P4-A5（MSAD 重現等）不在本次任務內，目前的串接不產生這些輸出。

## INCART：只盤點，未搬移、未讀取標籤內容、未推論或評分

**原始 D-B 來源已在 kuo（spark-3994）**。以下相對 `~/core2612/`。已由目錄、
檔案計數與 P5 程式確認位置，尚未驗證內容。缺的是 Stage 7 可用的轉移輸入與最終模型預測，
無須先假設要從其他主機傳檔。

1. [ ] 以 `S5_P4/inputs/incart_s5_cohorts_v1.csv`、`S5_P4/external/INCART/label_free_manifest.csv`
   和 `S4_DATA/confirm_incart_v1/metadata/{numeric_manifest.json,patient_map.csv}` 對接
   `S4_DATA/confirm_incart_v1/numeric_npz/`（75 檔）。在獨立 Stage 7 工作目錄建唯讀來源索引，
   比對 record、patient、通道、長度與來源一致性，沿用 D-B 的前 40,000 點。
2. [ ] 核對 `S5_P4/external/{INCART-S,INCART-remaining}/{grids,zero_shot_scores}`、
   `S5_P4/external/token_cache/`（含 MCM，非全為 INCART）與
   `S5_P5/results/db_incart_scores_summary.json`。舊 P5 專家或預測不能當 Stage 7 輸入。
   只有渲染、權重、layer-12、starts、參考池及精度相符才重用；否則在 kuo 以 S7 流程
   產生 240/60 的 663 個視窗、15×896 欄 token、六路點分數，再依 P2 轉 logit 與脈絡。
3. [ ] 使用各系統全池 scaler、三種子最終權重與完整序列隱狀態平均，重建並平均逐點機率。
   75 筆全部完成後檢查長度、有限性與覆蓋；P1 全池為 B0。不可挪用 DEV OOF。
4. [ ] 由保管端按 `S5_P5/code_s1fix/p5_db_evaluation.py` 的 `_read_custodian_labels`
   核對 `S5_P4/A1/freeze_receipt.json`、`S5_P4/code/s5_p4_a1_evaluate_once.py`、
   `S5_DATA/incart_s5_unseal_roster_v1.csv` 與既有釋出紀錄。INCART-S/P 使用
   `S4_DATA/confirm_incart_v1/unsealed_s5/labels/`（50 檔），其餘用 `unsealed/labels/`
   （25 檔）。使用已釋出的對應前綴，不另解封。舊 `evaluate_db()` 同時依賴 MCM
   與舊模型，須接 INCART-only adapter，不直接執行原整套評估。
5. [ ] 依 D-B 排除單類記錄，對照 `S5_P5/results/d_b_evaluation.json` 與
   `S5_P5/results/development_evaluation/d_b_per_record_metrics.csv` 的共同範圍
   （56 筆、27 位病人）。沿用 `lab.vus_pr(sw=100)` 與 `_unit_bootstrap`：
   病人內平均、病人等權，10,000 次，seed 202712100504。P2−P1、P3−P2 依 A6/A7。
6. [ ] EDB-A9：同批合格記錄、病人內平均後病人等權，兩邊均為全池三種子平均；
   P4-ROUTE − P2 的 VUS-PR 點估計須 ≥ −.020，另報對 B0 的差。未取得結果前為 `NOT_MET_UNAVAILABLE`。
