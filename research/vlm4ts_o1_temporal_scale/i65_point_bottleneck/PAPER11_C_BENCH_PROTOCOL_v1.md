# PAPER11-C 協定 v1（封存版；未執行）

> **依據：** Reviewer 第十一輪（PR #66 comment 6734111893）`PAPER11_C_PROTOCOL_CONDITIONALLY_ACCEPTED / PRESEAL_TWO_CONTRACT_FIXES / V1_SEAL_GO_AFTER_FIX / EXECUTION_NOT_YET_AUTHORIZED`。
> **基礎：** 本文件以 `PAPER11_C_BENCH_PROTOCOL.md`（v0，`304e9c0`）為基礎，只寫出 v1 的變更與封存內容；v0 中未被修改的條文一律沿用。
> **封存內容：** runner 與 manifest 見 `paper11_c/`；SHA 見 `paper11_c/SHA256SUMS_SEAL`。
> **本輪做了：**
> - label-free manifest：檔案 hash、窗口數、value 重複檢查；
> - scorer smoke：只用既有 token，0 新 encode；
> - metrics smoke：只用合成標籤，不開任何標籤檔。
>
> **執行尚未授權：** 正式執行需要 owner 另行明確批准，內容是新 encode 17,140 個窗口、計分、開啟已讀標籤、計算指標。

## 1. P0-A：k3 的資格契約（Yahoo A1 n = 9）

**事實：** manifest 實測（`paper11_c/man/p11_manifest_summary.json`）只有 `YAHOOA1_real_54`、`YAHOOA1_real_62` 的窗口數 n = 9，各有 3 個 query 的參考數 |V_i| = 2。

**預註冊規則（看任何 GT 或 Δ 之前）：**
1. **工程 fallback：** OEWK 與 OEWK+C 兩臂一律使用 **k_eff = min(3, |V_i|)**，與 `mm_score.ostat` 的實際運算一致。只有上述 6 個 query 會觸發。runner 輸出逐序列的 fallback 次數（`info.json` 的 `q_kfallback`）。
2. **其他序列：** n ≥ 10 的序列 |V_i| ≥ 3，維持嚴格 k3，與 MM-D 封存範圍同義。
3. **不得混稱：** 此 fallback **不是** MM-D 的資格規則。MM-D 會排除 n < 10 的序列，並且沒有 fallback；兩者不得混稱。
4. **報告方式：** 主要結果包含這 2 條（固定全集）；另報**去除這 2 條**的敏感度（`sens_no_kfallback_VUS`）。

## 2. P0-B：A4 parity 分成標籤前後兩段

- **標籤前（score 階段，G4）：** A4 100 條新算的 OEWK 與 M0，逐序列和 MM-2 已存的 **label-free stitched 向量**（`AP_k3_ovl`、`M0`）比對，max\|Δ\| ≤ 1e-6。
  - MM-2 的 score archive 固定為：`.../jobs/bc986ee3-c2ae-4e6c-89c0-062be727272e/out/`；
  - `scores_manifest.json` 的 sha256 為 `0d7b71b1b156c7459784eb58bbe3a31d550f99301bce5029c4c398ebc9c05732`，共 245 檔，已逐檔核對 0 不符；
  - runner 在比對前會再核對每個檔案的 sha。
- **標籤後（evaluator parity）：** A4 的 VUS／M1／M2 與 MM-2 已提交 `mm2_per_series.csv` 的比對，移到 score、runner、manifest SHA 全部封存並開啟標籤之後執行。容差為 1e-4，因為向量只保證 ≤ 1e-6 而非逐位元相同。

## 3. No-event 序列與 F1-max 規則

**AP／VUS 只對有標籤的序列定義。** 沒有任何事件的序列不進入 AP、VUS、M2 的配對，但**計入** F1 的 pooled FP。依已提交資料：
- E-EXPAND 的 Yahoo A1 有 3 條 `label_points = 0`；
- NAB AWS 有 1 條（`ec2_cpu_utilization_c6585a`）。
- 所以 **492 條輸入約對應 488 個有效 AP／VUS 配對**；正式數字以開啟標籤後的 `n_labeled` 為準，並逐條列出。

**F1-max（與 E-EXPAND `ex_metrics.py` 的 repo 規則相同）：**
1. 偵測：每條序列在每個 α ∈ `g1_pilot_metrics.ALPHAS`（論文的三個 α）下，`eu.compute_detection_intervals(s, α, smoothing=True)`。
2. 計數：`eu.make_window_eval_record(iv, det, threshold)` 的 TP／FP／FN。**所有序列都計入**，包括 no-event 序列。
3. 匯總：以 **benchmark 為單位 pooled**，F1 = 2TP/(2TP + FP + FN)，再取 α 上的最大值。
4. **不是**逐序列取 max 再平均，也不是 Orion contextual 計數或 AP。

## 4. 新發現：label-blind 的重複序列（manifest，看標籤前）

以 value 欄的 sha256 比對，發現 4 組完全相同的序列：
- `A3Benchmark-TS4` = `A4Benchmark-TS4`（跨 benchmark）；
- `YAHOOA1_real_24` = `_53`、`_18` = `_49`、`_12` = `_33`。

**處理：**
- 固定全集保留全部；
- 另報去重的敏感度（`sens_dedup_VUS`），每組刪除較後的一條：`A4Benchmark-TS4`、`YAHOOA1_real_33`、`_49`、`_53`；
- 這個規則在看到任何 GT 或 Δ 之前固定。

## 5. 固定 manifest（已核對，label-free）

| 項目 | 值 |
|---|---|
| 序列 | 492 條（11 組，條數同 v0 §2） |
| 窗口 | 24,057 |
| 重用 | 145 條、6,917 窗口：M-G0 向量與 token 的 sha 都在 manifest 中，0 缺漏 |
| 新 encode | 347 條、17,140 窗口 |
| 窗口數一致性 | 由影像 header 讀出的 n 與 ⌊(T − 240)/60⌋ + 1 不符者：0 |
| 非有限值 | 0 |
| 標籤檔 | 3 個 `anomalies.csv`（VLM4TS、e_confirm、e_expand 的 data/raw），只記錄 sha256，未解析（`label_files_sha256`） |

## 6. 流程與閘門

**score 階段（`p11_score.py`，GPU，label-free；claim 檔 `$RUN/p11_score.claim`）：**
- **G0：** 影像與 ViT npz 的 sha 等於 manifest；新窗口數 = 17,140。
- **G1：** encode 等價。重新 encode 依名稱排序的前 2 條 A3（多 50 次 encode），與 `mmd_tokens_w240` 比對，max\|Δ\| ≤ 1e-5。
- **G2：** runner 等價。以快取 token 重算這 2 條 A3 的 OEWK 與 C，與 M-G0 向量比對，max\|Δ\| ≤ 1e-6。
- **G3：** 347 條新序列的 M0 與已存 FIXED 比對，≤ 1e-6。
- **G4：** A4 的新 OEWK 與 M0 和 MM-2 stitched 向量比對，≤ 1e-6（見 §2）。
- **重用序列：** 核對 M-G0 向量 sha 後直接寫入，不重算。
- **輸出：** `scores_manifest.json` 及其 sha 寫入 `gate.json`。

**metrics 階段（`p11_metrics.py`，CPU）：**
- **啟動條件：** `gate.json` 狀態為 DONE，且重新核對全部 score sha 後，才開啟標籤。
- **evaluator parity（post-label；任一失敗即 TECH_STOP，不計算任何統計量）：**
  - OEWK 與 MM-D `AP_k3_ovl`（A3、NAB）：≤ 1e-6；
  - C 與 M-G1 C（A3、NAB）：≤ 1e-6；
  - OEWK 與 MM-2（A4）：≤ 1e-4；
  - ORIG／FIXED 的 VUS／AP 與 E-EXPAND P（csv 為 5 位小數）：≤ 1e-5；
  - ORIG F1-max（repo 規則）與 E-EXPAND `ex_f1max.csv`（4 位小數）：完全相同。
- **統計：** 同 v0 §3。
  - P1：11 組等權 ΔC；S1：新 5 組；S2：來源等權；S3：序列加權；S4：只含真實資料；另附 reuse6（已看過 C 的 6 組，只作描述）；
  - 組內 bootstrap B = 10,000，seed 20261109；Holm 校正。
- **報告必附：**
  - 平均 Δ 與 ±0.01 practical band；`PAPER11_C_INCREMENT` 只代表正向統計訊號，不等於實務效益；
  - 每一個 HARM 組；VUS 與 M1 方向相反的組。

## 7. 證據措辭（不變）

- **證據等級：** 上限為 `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`。
- **CI 的含意：** P1 的 CI 只是**條件於這 11 組**的樣本內不確定性，不代表 11 個獨立 domain 的母體。
- **S1 的地位：** S1 不是獨立確認。
- **新穎性：** C 的新穎性不足，H-C1 的 η、κ、N 不進入主要 gate。
- **歷史結果：** M-G1、SKAB 的結果不變；PR #66 保持 Draft。

## 8. 封存前的 smoke（已執行）

- **scorer smoke**（`P11_SMOKE=1`；0 新 encode，只用 `mmd_tokens_w240`）：2 條 A3、1 條 NAB Art、1 條 NAB Traffic。
  - OEWK 與 M-G0 `cos`、C 與 M-G0 `C`：max\|Δ\| = **0.0**（逐位元相同）；
  - M0 與 FIXED：≤ 1.2e-7。
- **metrics smoke**（`P11_SYNLABEL=1`；**不開任何標籤檔**）：
  - 用 mock score 目錄：重用序列放 M-G0 向量，新序列以 FIXED 佔位；
  - 跑完整的 metrics 與 statistics 程式路徑；
  - parity 在合成標籤下預期不通過，只驗證程式路徑可執行。結果見 `paper11_c/smoke/`。
