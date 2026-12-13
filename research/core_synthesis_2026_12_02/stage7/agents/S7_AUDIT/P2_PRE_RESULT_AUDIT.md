# S7 Phase 2：結果出來之前的程式審查（只讀）

- 審查時間：2026-12-14 00:50 CST。此時 kuo 上的 worker（PID 1437420）在 `EVALUATE` 步驟（自 2026-12-13 14:16:57 UTC 起），尚未寫出評估檔。
- 範圍：`stage7/PREREG_S7_P2.md`（含 A1–A3）、`stage7/agents/S7_P2/`、Phase 1 正式結果 `stage7/agents/S7_RUN/phase1_formal/s7_a4_result.json`（SHA `3199e63f…`），以及 kuo 上的 `~/core2612/S7_P2_RUN_20261212/`。
- 讀取限制：沒有讀任何指標數值。Phase 1 結果檔只取選擇欄位、折號與 ID；kuo 上只讀了 `STATUS.json` 的狀態欄位、訓練收據的 ID、雜湊與配方欄位，以及 baseline 分數陣列（用來核對陣列是否相同，沒有計算任何指標）。沒有碰任何程序或檔案。

## 已核實、沒有問題的部分

1. **部署與 repo 一致**【事實】
   - kuo `code/` 下 39 個 `.py`／`.md` 的 SHA-256，全部與 repo 目前的工作樹相同，沒有差異，也沒有缺檔。
   - worker 的命令列是 `…/S7_P2_RUN_20261212/code/stage7/agents/S7_P2/run_p2_unattended.py --worker …`；直譯器是 `~/vlm4ts_phase_r/venv/bin/python`，與 Phase 1 正式執行相同（`a4_unlock_prep_4a71501/formal_command.sh`）。
2. **Phase 1 綁定**【事實】
   - 訓練收據的 `phase1_result_sha256` 為 `3199e63f…`，與 kuo 上的 `formal-output/s7_a4_result.json` 及 repo 中的 `S7_RUN/phase1_formal/s7_a4_result.json` 相同。
   - 收據狀態為 `status=PASS_TRAINED`，A1 的 commit 是 `beffae02…`，token 收據 `n_complete=589`。
3. **巢狀隔離**【事實】
   - 外折 k 的 scaler 只用訓練部分擬合（`p2_pipeline.py:120`）。
   - 傳給訓練器的標籤只有訓練 ID 的（`p2_pipeline.py:125`）。目標值只用訓練 ID 的標籤計算（`p2_model.py:470-476`），pos_weight 與取樣也只用訓練 ID（`p2_model.py:477-487`）。
   - 實際收據核對結果：
     - 45 列訓練紀錄（3 模式 × 3 種子 × 5 折）的 `train_ids`／`test_ids` 都等於該折的切分，train 與 test 沒有交集。
     - 每列 `context_scaler.fit_ids_sha256` 都等於該折的 `train_ids_sha256`。
     - 5 折的 test 合計 586 條，互不重複。
   - 序列脈絡統計（`p2_data.py:601-604`）與 hidden mean（`p2_model.py:304-325`、`578-582`）都只用分數與 token，不用標籤。
4. **專家槽是「排除折 k 後選出的組合」**【事實】
   - 每折的選擇取自 Phase 1 的 `outer.fold_audit`（`p2_data.py:522-547`），並逐 ID 比對 OOF 列（`p2_data.py:543`）。同一個選擇套用到該折的所有 train 與 test ID（`p2_data.py:560`、`565-616`）。
   - Phase 1 的 `fold_audit` 是在去掉折 k 的資料上選出的（`S7_A4/s7_a4_eval.py:990-991`）。
   - 收據的 `phase1_selected_for_fold`：第 3 折為 `T=T7`，其他折全為 None（也就是 B0）。`expert_names` 對 586 條都是 `(P1, B0)`；兩槽相同的有 458 條，不同的有 128 條，正好等於第 3 折的大小。
   - kuo 上抽查陣列：
     - 第 3 折 128/128 條的 `P1::` baseline，與分數庫中的 `B0__T7_k3` 臂完全相同。這就是 Phase 1 用的 `visual_arm_key(None, True)`（`s7_a4_eval.py:144-151`、`52`）。
     - 第 1、2、4、5 折抽 8 條：P1 等於 B0。10 條抽樣的 B0 都等於分數庫的 `B0` 臂。
   - 全池最終選擇只在 `train_final_models`（`p2_pipeline.py:456-552`、`p2_data.py:619-669`）中使用，而且是在評估檔寫出之後（`run_p2_unattended.py:246-249`）。外折路徑上沒有用到全池的最終選擇。
   - T7 是零樣本元件（`COMPONENT_CATALOG.md:44`，學習參數 0），所以第 3 折訓練 ID 上的 T7 分數不含標籤資訊。
5. **共同有效集合與點重建**【事實】
   - 集合固定為 Phase 1 OOF 的 586 條（`run_p2_unattended.py:157-167`），並驗證它與 589 − 3 條零事件構成完整切分（`p2_pipeline.py:202-214`）。
   - P2、APP、gate-only 先把各種子的點機率平均，再計算指標（`p2_pipeline.py:33-51`、`179`）。點對齊依照 S4 的 240/60 拼接與尾端外插（`p2_model.py:392-441`）。
   - P1 與 B0 直接取分數庫的原陣列（`p2_pipeline.py:318-321`）。五組分數都必須涵蓋同一組 586 個 ID，否則報錯（`p2_eval.py:34-39`）。P2 有非有限值時直接報錯，不會靜默剔除（`p2_pipeline.py:166-173`）。
6. **官方 VUS-PR 與 Phase 1 相同**【事實】
   - P2 從 `code/stage4/harness` 匯入 `s4_metrics`，SHA 為 `accf58f9…`；Phase 1 正式指紋 `bindings/s4_metrics_module_sha256` 也是 `accf58f9…`。兩者使用同一個 venv，資料目錄都是 `S4_BENCH/data/series`，分數庫都是 `PILOT/scores`。
   - P2 的 metric row 以 `row.get("train_end", 0)` 作為退路（`p2_eval.py:52-57`）。但 whole-series 的 VUS-PR／AUC-PR 不使用 `train_end`（`stage4/harness/s4_metrics.py:105-157`），而且紀錄本身帶有 `train_end`（`S7_P1/s7_p1.py:1853`），所以沒有影響。
7. **組等權、判定順序、fail-closed**【事實】
   - 平均方式是先在組內平均，再讓各組等權（`S7_P1/s7_p1.py:1659-1675`），與 Phase 1 用同一個函式；bootstrap 10,000 次，seed 202712110701（`p2_eval.py:16-17`）。
   - 判定順序：HARMFUL（全體 CI 上界 < 0，或 UCR 的 CI 上界 < −.05）→ EFFECTIVE → POSITIVE_SMALL → NO_GAIN，最後再一道 raise（`p2_eval.py:174-194`），與 A3 §2 一致。
   - 下列情況都在判定前報錯：NaN、Inf、缺層、空層、CI 端點非有限、low > high（`p2_eval.py:140-171`、`128-129`、`100-101`）。官方 harness 回報錯誤，或 VUS／AP 不完整時，也一律報錯（`p2_eval.py:74-90`）。
   - 已有正式入口的負例測試（`test_s7_p2_synthetic.py:1136-1182`），以及從 Phase 1 選擇到 Phase 2 的端到端外折標籤置換測試（`test_s7_p2_synthetic.py:1573`）。kuo 上的 `tests.log` 顯示 34 個測試全部通過。
8. **配方**【事實】
   - 收據中的配方：AdamW、lr 1e−3、wd 1e−2、10 epochs、每組 256 個視窗、batch 256、pos_weight 上限 50、梯度裁剪 1.0、取最後一個 epoch。這與 §3 一致。
   - hidden mean 每個 epoch 開始時重算一次，與 P5 相同（`p2_model.py:507-512`，對照 `stage5/.../p5_development.py:891-896`）。
   - 欄級 rank-logit 的轉換，與 S5_P2 的公式相同（`p2_data.py:442-466`，對照 `stage5/agents/S5_P2/s5_p2.py:120-129`）。

## 發現

### 【中】【事實】閘門輸入少了 P5 EGR 的 `novelty8`，而且只在程式 docstring 揭露
- P5 EGR 的閘門輸入是 `(hidden, novelty8, ctx44, …)`（`stage5/agents/S5_P5/code_executed/p5_models.py:111-113`；`stage5/agents/S5_P4/s5_p4.py:553`）。`novelty8` 是固定專家 grid 的逐欄 y 平均與 y 最大值（`stage5/PREREG_S5_P1.md:20`）。
- P2 的閘門只看 `(hidden, context38)`（`p2_model.py:113-115`、`158-160`）。省略的理由只寫在 docstring（`p2_model.py:63-66`）。
- 預登記 §2 寫的是「同 P5 EGR 的 forward」（`PREREG_S7_P2.md:24`）。A1 只重新定義了序列脈絡的維度（44 → 38），沒有提到 `novelty8`（`PREREG_S7_P2.md:62-70`）。實作報告、STAGE7_LOG 與既有的 S7_AUDIT 都沒有記錄這項落差（以 grep `novelty` 查無結果）。
- 【推論】影響：P2 的閘門看不到專家在各欄的局部證據，只能依 token 外觀與整條序列的統計來分配權重，表達力弱於 P5 EGR。這不會破壞巢狀估計的有效性，但偏向低估 P2 的增益，所以應作為已知限制揭露。報告時應寫成「P2（不含 novelty8 的 EGR 變體）」，並在出數字之前補一份具名揭露。

### 【中】【事實】INCART 轉移被跳過（已揭露），連帶讓 EDB 的 P2 路徑無法成立
- `run_p2_unattended.py:118` 寫死 `"incart": "SKIPPED: …"`；`p2_eval.py:544-593` 的 adapter 沒有被呼叫。預登記 §5 把 INCART 轉移列為次要描述（`PREREG_S7_P2.md:50`）。
- 【事實】依 S7-EDB-A9，在 INCART 結果齊備之前，條件 (d) 一律是 `NOT_MET_UNAVAILABLE`（`PREREG_S7_EDB.md:419-425`）。所以即使 P2 判為 `READOUT_EFFECTIVE`，EDB 的 P2 路徑在補跑 INCART 之前也不能成立。這不影響 P2 本身的判定，但發布結果時必須一起寫明。

### 【輕】【事實】數值重試被繞過（已揭露），實際影響為零
- `run_p2_unattended.py:207` 直接呼叫 `_train_predict_seed_once`，不經過有重試的 `train_predict_seed`（`p2_model.py:634-671`）。已揭露於 `STAGE7_LOG.md:112-114`。
- 45 個 checkpoint 全部訓練完成，執行也進入了 `EVALUATE`，所以沒有發生 `FloatingPointError`；若發生過，串接會 fail-closed。所以這個落差沒有改變任何產出。
- 收據中 `numerical_retry_count` 全是 `None`，原因是繞過了包裝，並不表示有重試。報告時應寫「0 次數值失敗、0 次重試」，不要寫成欄位缺漏。

### 【輕】【事實】P1／B0 的逐序列 VUS 沒有和 Phase 1 OOF 值做一致性斷言
- 預登記 §4 把 P1 定義為「同一外折、同一序列上的 Phase 1 輸出」（`PREREG_S7_P2.md:42`）。P2 是自己重算 P1 與 B0 的 VUS（`p2_eval.py:279-285`），沒有和 `s7_a4_result.json` 中 `outer.oof[*].combo_VUS-PR`／`B0_VUS-PR` 比對。
- 【推論】輸入已核實一致：同一個 harness SHA、同一個 venv、同一批陣列（見上文第 4、6 點），而且 Phase 1 傳入前也是轉成 float32（`s7_a4_eval.py:525`）。所以預期兩者逐條完全相等。建議結果出來後補做 586 條的逐條相等檢查，作為收據；不相等就要停下來調查。

### 【輕】【事實】讀分數庫時關閉了雜湊驗證
- `run_p2_unattended.py:166` 以 `verify_all_scores=False, verify_fusion=False` 開啟分數庫，讀到的臂不會再和 `meta.json` 的 SHA 比對（`s7_a4_eval.py:324-331`）。
- 【推論】分數庫與 Phase 1 正式執行的 `--score-dir` 是同一個目錄，而 Phase 1 是在完整驗證下讀取的。被改動的風險很低，但目前沒有收據證明 P2 讀到的位元組與 Phase 1 相同。可以事後用 `meta.json` 的 `point_score_sha256` 對 B0 與 `B0__T7_k3` 補驗。

### 【輕】【事實】閘門權重只按層報告，沒有按資料族報告
- 預登記 §5 要求「各層與各資料族」（`PREREG_S7_P2.md:49`），`summarize_gate_weights` 只按 stratum 分組（`p2_eval.py:455-456`）。這是描述性的缺漏，不影響判定，可以事後從 `gate_means/*.npz` 補算。

### 【輕】【推論】判讀提示：P2 − P1 在五分之四的資料上等於 P2 − B0
- 第 1、2、4、5 折（458 條）的 P1 就是 B0，兩個專家槽相同（收據 `identical_expert_slots_by_id`：True 458 條／False 128 條）。在這些序列上，P2 實際上是 {B0, APP} 的二選一閘門，P2 − P1 與 P2 − B0 也只在第 3 折的 128 條上不同。
- 這不是錯誤，但解讀「P2 − P1」時應說明：它主要衡量「監督外觀專家＋閘門」相對 B0 的效果，而不是相對一個有內容的零樣本組合。

### 【輕】【事實】營運面：評估先於全池模型寫出
- 評估檔在 `FINAL` 步驟之前就寫出（`run_p2_unattended.py:246-247`）。若之後全池訓練失敗，`STATUS` 會變成 `P2_FAILED`，但評估檔仍然有效（`run_p2_unattended.py:261-263`）。屆時應依評估檔與訓練收據判斷，不要因為 `P2_FAILED` 就作廢判定。
- `EVALUATE` 已執行約 2.5 小時，是因為 9 組種子各自重算 P1、B0 的 VUS（`p2_eval.py:369-410`）。這是正常的耗時，沒有正確性風險。

## 結論
巢狀隔離、專家槽（第 3 折 [T7, B0]，其他折 [B0, B0]）、586 條共同集合、組等權、與 Phase 1 相同的官方 `s4_metrics`、harm-first 判定、NaN fail-closed，都已在程式與 kuo 上的實際收據中核實，沒有發現會讓判定失效的錯誤。

發布數字時必須附上三項說明：
- 閘門少了 P5 的 `novelty8`，屬於未經具名揭露的規格落差；
- INCART 被跳過，所以 EDB 的 P2 路徑條件 (d) 為 `NOT_MET_UNAVAILABLE`；
- 數值重試被繞過，但實際上沒有發生數值失敗。

P2_RESULT_NEEDS_CAVEAT
