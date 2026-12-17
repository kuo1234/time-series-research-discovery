# Opus ONLINE｜線上 F1 runner 修正與因果重算計畫（第五次審查 §4.1）

日期 2026-12-17。寫於任何新數字之前；提交並推送後才跑 GPU、才讀 E1 標籤。不改任何 `PREREG_*`、不動 Part V、不讀 E0 標籤。

## 1. 問題

1. **donor／query 來源**：自身前綴不足 K 時只串接 `[fit | cross | target]`，donor 應在 K～2K，target 從 2K 起。`run_preflight.reference_bank_ids` 固定給 2K／3K。#780 K=16（自身 5 窗、目標 20 窗）應取 16～31。依 cohort metadata，K=16／64／256 有 3／55／77 條「自身不足、另組可配額、且有測試窗」（已用 `test_review5.py` 核對，與審查一致）。
2. **告警時刻**：`logic.alerts_and_event_delays` 把「窗與事件重疊但在事件終點後才發布」記為命中。需分「事件內／逾時／未命中」並報延遲。

## 2. 已做的程式修正（本次提交）

- `logic.segment_layout`／`joint_reference_layout(fit_length, banks)`：偏移一律由**實際串接的各段長度**計算；`run_preflight.reference_bank_ids` 改為委派此函式（新增 `include_self`）。
- `online_contracts.source_ledger`：每一臂記錄各段 `name／offset／length／來源 ID／starts SHA`，並斷言 reference 索引全落在自己的 bank、query 全落在 target 段、joint starts 與各段 starts 一致；不符即中止。
- 條款不允許的組合標 `unavailable` 並寫明原因（例：`C_self: self_prefix_windows_5_lt_K_16`）。
- `logic.online_event_outcomes`：窗起點 s，`ready_at = s+239`；主政策 `emitted_at = ready_at`（不得早於 ready，可延後）。事件 `[a,b)`：
  - **事件內**：有告警窗與事件重疊且 `a ≤ emitted_at < b`；延遲 = 最早此類 `emitted_at − a`。
  - **逾時**：無事件內告警，但有重疊告警窗 `emitted_at ≥ b`；報 `emitted_at − a` 與 `emitted_at − (b−1)`。
  - **未命中**：無重疊告警窗。
  - **多事件計數**：事件層各自判定，同一告警可同時讓 A 事件記事件內、較早的 B 事件記逾時；告警層每個告警只算一次，優先序 事件內 > 逾時重疊 > 正常。**誤報** = 不與任何事件重疊的告警；另報誤報段數與「同一告警涉及多事件」數。
  - 另報「事件內可達」：是否存在可評分、發布時刻落在事件內的窗（結構上限）。
- 逐窗輸出：`query_start、ready_at、emitted_at、score、calibrated、prefix_threshold_z（另有 raw 門檻）、available_refs、reason（scoreable／legal_references_lt_3／nonfinite_score）、alert_class`；臂層 `fallback = none`。舊 any-overlap 欄（`p99_*`）保留，只供與 v2 對照。
- 新增對照臂（同一 runner、同機）：`F1_ALL`（F1、PCW 用全部前綴窗、R = `b0.reference_ids(prefix)`，即 PREFIX 的 F1）、`ppp_ALL`（前綴正規化／PCW／R，即 PREFIX ppp）；兩者因果。`fff_OFFLINE`（全段正規化、官方 PCW、全段參考）**非因果**，只作離線背景。三臂另以相同特徵重做 PREFIX 的點拼接，與 lab 上既存 `S12_PREFIX/scores/*.npz`（只開 E1 ID、只讀分數）逐點比對，並重算 B0 1% 回溯事件召回。
- 測試：`test_review5.py`（#780 K=16 端到端索引、3／55／77、事件分類與多事件規則、固定 as-of 後替換未來資料已發布告警不變）；`future_replacement_gpu.py`（lab 實機、只讀 x：#780 與最短的前綴 ≥300 窗目標，各兩個 as-of；所有因果臂已發布窗的分數／參考數／原因／告警類別與校準需逐位相同，`fff_OFFLINE` 為應改變的負對照）。

## 3. 樣本與執行

- E1 109 條／9 組（cohort SHA `814c21a0…e047`）＋固定合成 1 條。E1 標籤只在 runner 內讀；E0 不讀。
- 讀取既有產物：PREFIX `series.csv` 只取 E1 ID 的列；PREFIX 點分數封存只開 E1 ID。
- lab 順序：同步程式 → CPU 測試 → 新 cost gate（`out/review5_k1500_self`、`out/review5_k256_cross`，無標籤；因 `run_preflight.py` SHA 改變必須重做）→ GPU future-replacement → 確認舊 v2 已自然結束 → **全部重跑**到 `out/full_e1_synthetic_v3/`（新增臂需要新編碼，故不做部分重跑）。
- 舊 v2 不刪不改。v2 結束後以 `compare_v2.py` 逐格（序列 × 20 個 F1 臂）比對 status、prefix／test 分數 SHA、舊 any-overlap 指標，列出變動格。v2 已含 e07be29b 的 K 型 layout 修正，因此**預期**索引相關分數不變；這是待驗證的預期，不預設。

## 4. 指標與判讀規則（事前固定）

- **主要數字**（E1，`tables.py` T1）：各臂事件內召回（完整分母：有測試事件的全部 E1 序列，不可評分臂的事件記未命中；另列只計可評分序列）、逾時、未命中、延遲中位數／p90、逾時超出終點中位數、正常告警 / 千個正常窗、每序列誤報段數。事件合併與組等權（序列內 → 組內 → 組間）並列。
- **主比較**：`F1_ALL − ppp_ALL` 組等權事件內召回，按組配對重抽 10,000 次（seed 20261217）。95% 區間下界 > 0 才寫「F1 在因果線上設定仍優於 ppp」；跨零寫未定。`F1_Cself_Rself_K1500 − ppp_ALL` 與 `F1_ALL − fff_OFFLINE` 為次要描述。E1 已曝光、只有 9 組，結論僅屬探索。
- **與 PREFIX 61.40% 的差距**（T4，同一 E1 共同子集、組等權）：B1 PREFIX 封存值（series.csv E1 列）→ B2 本次重拼接（應與 B1 相同）→ B3 窗分數、只含起點 ≥ train_end 的測試窗、top-1% NMS120 → B4 前綴 p99 門檻、any-overlap → B5 前綴 p99、事件內。61.40% → B1 的差屬樣本（489 條含 E0 → E1 子集），B1→B3 屬點拼接與候選格點，B3→B4 屬「名額 vs 固定門檻」，B4→B5 屬發布時刻。
- **誤報範圍**：門檻固定為前綴 p99，不依測試資料調。正常告警率 > 50 / 千正常窗（名目 10 的 5 倍）的臂標「高誤報」，照報不調。
- **停止條件**：GPU future-replacement 任何因果臂失敗 → 不報線上數字、先修；B1 與 B2 在 PREFIX 可評分的 E1 序列上不一致（同機預期逐點差 0）→ 列為偏離並暫停 T4 解讀；source ledger 斷言失敗 → 中止。
- **成本範圍**：lab 單程序、GPU fraction ≤ 0.25；預估全量 2～4 小時，逾 8 小時記錄原因但不縮範圍。

## 5. 交付

`review5/`：本 PLAN、`REPORT.md`、`SELF_REVIEW.md`、`tables.py --check`、`compare_v2.py --check`、`data/`（`results.csv`、`events.csv`、`v2_results.csv`、gate 與 future-replacement JSON、SHA 清單；>5 MB 的 `windows.csv.gz` 與 npz 留 lab，只記路徑與 SHA）。
