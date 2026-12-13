# S7 INCART 守衛工具（EDB-A8 §3、EDB-A9）

狀態（2026-12-14）：**只有程式與合成測試**。沒有讀過任何 INCART 標籤，沒有算過任何 INCART 指標，也沒有在真實 INCART 資料上推論或編碼。在 INCART 結果產出前，每條路徑的 (d) 一律是 `NOT_MET_UNAVAILABLE`。

只有當某條路徑（P3-RANK → P3-PATH → P4-ROUTE → P2）先滿足 (a)–(c)，才需要真的執行。

## 檔案

| 檔案 | 端 | 作用 |
|---|---|---|
| `incart_contract.py` | 共用（不含標籤） | 常數（40,000 點、240/60、663 窗、15×896、3 種子、門檻 −.020、bootstrap 10,000／seed 202712100504）、A9 對照表、score freeze 的寫入與驗證 |
| `prepare_incart_s7_inputs.py` | 建模端 | 產生 INCART 的 Stage 7 輸入：fp16 token `[663,15,896]`、六路點分數、PT。預設 `--plan` 只印計畫 |
| `incart_model_adapter.py` | 建模端 | 載入某系統的全池最終模型（3 種子＋全池 scaler），逐點推論，平均三個種子，凍結分數。啟動時安裝 audit hook，開啟保管路徑就中止 |
| `incart_custodian_eval.py` | 保管端 | 先驗證 freeze，再讀標籤（P5 D-B 保管路徑的 INCART-only 版本），排除單類記錄，計算 VUS-PR、病人等權差與守衛判定 |
| `test_s7_incart_synthetic.py` | 測試 | 21 項，只用合成資料 |

A9 對照（`incart_contract.GUARD_CONTROL`）：P2 對 P1（P1 全池＝B0）；P3-RANK、P3-PATH、P4-ROUTE 對 P2。另外報告「系統 − B0」與「對照 − B0」作為參考（描述用）。`P4-ROUTE+PT` 可以推論與凍結，但只作診斷，不是守衛路徑。

## 標籤分離

- 建模端（`prepare_*`、`incart_model_adapter`）不 import 保管端模組（有靜態測試）。CLI 在載入任何輸入或權重之前，先安裝 `sys.addaudithook`：只要 `open()` 的路徑經 realpath（含 symlink）解析後落在保管根目錄內，就中止。預設保管根目錄為 `confirm_incart_v1/{raw,sealed,unsealed,unsealed_s5}`、`S5_P5/results/development_evaluation/`、`S5_P5/results/d_b_evaluation.json`。測試涵蓋 symlink 繞道與 CLI 實際被擋下。
- 讀 cohort CSV 時只讀 `record_id, patient_id, cohort` 三欄。`eligible`、`exclusion_reason`、`labels_unsealed_s4` 都由標籤導出，所以不讀。
- 保管端在讀標籤之前，先重新驗證三份 freeze（系統、對照、B0）：receipt、檔案 SHA、逐記錄 SHA、相同記錄集、相同輸入 manifest。只要缺一份或任何一項驗證失敗，就直接回傳 `NOT_MET_UNAVAILABLE`，標籤 loader 不會被呼叫（測試以呼叫次數驗證）。
- 措辭依 A6 R12 §7：「依宣告的程序保管標籤，保管與建模為同一身分，隔離屬於程序內的補償控制」。這不是 OS 級隔離。

## 真的要執行時的步驟（全部在 kuo，依序）

0. **前提**：某條路徑已滿足 (a)–(c)，而且受測系統與它的對照都已有全池最終模型。P2 的 `final/s7_p2_final_training_receipt.json`（3 種子 checkpoint＋`context_scaler`＋`phase1_final_selection`）；P3 的 `<arm>/s7_p3_final_training_receipt.json`；P4 的 `S7_P4_RUN_20261213/final/route_<seed>.pt`＋`STATUS.json`（`P4_COMPLETE`）。P3、P4 路徑都需要 P2 的全池模型作為對照。
1. **輸入（GPU）**：
   - 先跑 1 筆 pilot 量時間，必須用另一個輸出目錄：`python prepare_incart_s7_inputs.py --execute --confirm-gpu-run --limit 1 --output-dir ~/core2612/S7_INCART_PILOT --upstream-src <0be0fc5 src>`。
   - 再跑正式 75 筆（不加 `--limit`，用預設 `~/core2612/S7_INCART_INPUTS_v1`）。
   - `--query-batch 48`、`--ref-batch 512` 為唯一允許的預設值，記入 manifest。來源：`S7_P1/encode_s7_stream.py` 使用 S4 scoring_blocks；`S7_P1/test_s7_checkpoint_cuda.py:66–67`、`S7_P1/S7_P1_REPORT.md:484,516–517` 記錄 48／512。
   - GPU 使用 P4 runner 的 `reservation`：共用 slot 6–9、0.05 配額、總和 ≤0.95、至多 10 個程序、可用 RAM ≥6 GiB。
   - 渲染器是 S4_BENCH 的 `render_views`（kuo＝spark-3994 ARM64），參考池是全部 663 窗。舊 S5 的 INCART grid、score、token_cache 用的是 S4_MAIN lab 渲染、R=400 參考池與舊模型，與 S7 不一致，**不可重用**。
2. **凍結參考分數（CPU）**：
   - `python incart_model_adapter.py --inputs <IN> --out <FRZ> --reference B0`
   - `--reference P1 --final-receipt <P2 final receipt> --final-receipt-sha256 <sha>`。P1 由 P2 receipt 裡的 `phase1_final_selection` 決定：B0 → `B0`，T7 → `B0__T7_k3`，其他選擇 fail closed。
3. **凍結系統分數（CPU 即可，`--device cuda` 也可以）**：
   - `--system P2 --final-receipt ... --final-receipt-sha256 ...`；
   - `--system P3-RANK|P3-PATH --final-receipt <arm receipt>`；
   - `--system P4-ROUTE --p4-final-dir <.../final> --p4-status <STATUS.json>`。
   - 每個種子先用該種子的最終模型計算整條序列的隱狀態平均，再逐窗推論、拼接，最後平均三個種子。各種子的分數另存 `seed_<seed>.npz`，閘門平均存 `gate_means.npz`。
4. **保管端判定**（在所有需要的 freeze 都完成之後才執行）：`python incart_custodian_eval.py --freeze-root <FRZ> --system <P2|P3-RANK|P3-PATH|P4-ROUTE> --out guard_<system>.json`。
   - 輸出 `guard.status`（`MET`／`NOT_MET`／`NOT_MET_UNAVAILABLE`）、點估計、描述用 CI、合格範圍（必須是 56 筆、27 位病人，否則 `NOT_MET_UNAVAILABLE`）與排除的單類記錄。
   - `transfer_block` 的格式與 `S7_EDB/s7_edb_system_selector.py` 讀的 schema 相容：P2 用 `s7-p2-incart-transfer-v1`，P3 用 `s7-p3-incart-transfer-v1`（`{P3-RANK: block, P3-PATH: block}` 組成 `phase3_incart_transfer`）。

## GPU 時間估計（粗估，以第 1 步的 pilot 實測為準）

- 只有第 1 步需要 GPU：75 筆 × 663 窗 ＝ **49,725 個 ViT-B/16+ 前向**，另外每筆還有 S7 的 48 個視覺分數臂（12 個參考變體 × {k1, T7 k1/k3/k5}）。
- 參考數據：S5-P5 在 GB10 上，一條 664 窗序列的 RR 管線約 25 秒；S4_ROBUST 是 289 條序列、4,556 GPU 秒（約 16 秒／條，但 DEV 序列多半更長）。
- 估計每筆約 20–60 秒 GPU，加上約 10–20 秒的 CPU matplotlib 渲染。**75 筆約 0.5–1.5 小時（單一 0.05 slot）**。
- 第 2–3 步是 53 萬參數的小模型：75 筆 × 3 種子 × 5 個系統，在 CPU 上應在數分鐘內完成。第 4 步只用 CPU（VUS-PR 75 筆 × 3 方法）。
- 磁碟：token 約 75 × 663 × 15 × 896 × 2 B ≈ **1.3 GB**；分數約 75 × 7 × 160 KB ≈ 85 MB。

## 會讀到哪些檔案（相對 `~/core2612/`；2026-12-14 已用 ssh `ls` 確認存在，沒有開啟）

- **建模端／輸入（不含標籤）**：
  - `S5_P4/inputs/incart_s5_cohorts_v1.csv`（只讀 3 欄；SHA `28f7dc59…`）
  - `S4_DATA/confirm_incart_v1/metadata/patient_map.csv`
  - `S4_DATA/confirm_incart_v1/numeric_npz/*.npz`（75 檔，共 9.96 MB；鍵限 `x, record_id, patient_id, fs, train_end`）
  - 編碼器權重 `~/.claude-science-scratch/weights/vit_b_16_plus_240-…pt`、S4 harness、0be0fc5 upstream src
  - S7 程式（`S7_P1/s7_streaming_scores.py`、`S7_P4/p4_pt.py`）
- **建模端／模型**：前提一節列出的最終 receipt、checkpoint 與 `STATUS.json`（目前在 kuo 上都還沒有正式版）。
- **保管端（只有第 4 步）**：
  - `S5_P4/code/s5_p4_a1_evaluate_once.py`、`S5_DATA/unseal_incart_s5_after_score_freeze.py`
  - `S5_P4/A1/freeze_receipt.json`、`S5_DATA/incart_s5_unseal_roster_v1.csv`、`S5_P4/inputs/incart_s5_cohorts_v1.csv`
  - `S5_P4/external/MCM/label_free_manifest.csv`（provenance 驗證要用的 metadata；不讀 MCM 標籤）
  - 標籤：`S4_DATA/confirm_incart_v1/unsealed_s5/labels/`（50 檔，INCART-S/P）與 `unsealed/labels/`（25 檔，其餘），取 `[:40000]`。沿用已釋出的前綴，不另外解封。
  - 指標：`S4_MAIN/lab_remote/code/lab.py` 的 `vus_pr(sw=100)`

## 測試

`python test_s7_incart_synthetic.py`：21 項，全部只用合成資料。

- 本機 scratch venv（torch 2.15）：21/21 通過。
- 本機系統 Python（無 torch）：17 項通過，4 項需要 torch 的跳過。

涵蓋內容：

- 病人等權（3 筆 vs 1 筆，結果與記錄等權不同）；
- 單類記錄排除（全 0、全 1，含整位病人消失）；
- 門檻邊界（−.020、0.5−0.52、±1e-7、±1e-9、NaN）；
- 缺 freeze、缺對照、freeze 被竄改、標籤讀取失敗、記錄集不同、標籤長度錯、指標 NaN、全部單類、合格範圍不是 56/27、正式判定拒收合成 freeze → 都回傳 `NOT_MET_UNAVAILABLE`，而且在 freeze 不合格時不讀標籤；
- `_unit_bootstrap` 與 `stage5/.../p5_db_evaluation.py` 原始碼逐鍵相同（以 AST 抽出原函式比對）；
- P2／P3-RANK／P3-PATH／P4-ROUTE／P4-ROUTE+PT 合成最終模型 → 凍結 → 守衛的端到端流程：三種子平均精確相等、不同記錄間不互相影響、確實套用全池 scaler、bundle 的拒收條件；
- audit hook（含 symlink 繞道）與 CLI 實際被擋下。

## A8／A9 selector 介面

`S7_EDB/s7_edb_system_selector.py` 的 `select_system` 新增 `phase4_result`（P4 OOF JSON）與 `phase4_result_sha256`；另傳 `phase4_incart_transfer`（保管端輸出的 `transfer_block`）及 `phase4_incart_transfer_sha256`。`select_from_bytes` 對應使用 `phase4_bytes`、`phase4_incart_transfer_bytes`。舊呼叫端可在綁定 SHA 的 `phase3_result` 內放 `phase4_result`，也可把 P4 transfer block 放在 P4 結果的 `incart_transfer`；嵌入時 SHA 指外層檔案，不可同時提供兩種來源。缺 P4 DEV 或無效證據會停止。

P2 用 `phase2_result.incart_transfer`，P3 用臂名到 block 的映射。無 INCART 結果可省略對應 block（P3 映射可空）或用 `NOT_MET_UNAVAILABLE`；只淘汰該路徑。順序為 RANK → PATH → ROUTE → P2 → P1 → BLOCKED。選中 ROUTE 時 `route=phase1_plus_phase4_readout`、`system_id=PHASE1_PLUS_P4_READOUT`、`contrast_arm=P4-ROUTE_FINAL`；另有 `p4_route_guards` 與兩份 SHA。P4 的 MDD、最終凍結與解封契約仍須依 A8 另行綁定。

所有臂的 `custody_owner` 必須為 `S7 INCART-only adaptation of frozen S5-P5 D-B evaluator`。`p5_db_bootstrap.difference` 為主鍵，`point_estimate` 是相容別名，並存時須完全相等。判定採 ≥ −.020 − 1e-12，CI 僅描述。P1 全池 B0 為無種子的固定分數，其餘使用三種子平均。
