# PAPER11-MA-P0 協定 v1：原論文 11 組 Memory Aggregation 消融（封存；未執行）

> **任務：** Issue #67。owner 2026-11-09 決策，並附 Reviewer 自審。
> **本輪做了：** Gate 0（docs／metadata／hash／label-free 向量 parity）與 Gate 1（協定、runner、smoke、seal）。
> **本輪沒有做：** 0 CLIP encode、0 標籤讀取、0 正式跑分。
> **Gate 2：** 正式執行（讀凍結 token、補齊分數、開啟已讀標籤計算指標）**需要 owner 另行明確授權**。
> **封存：** `SHA256SUMS_SEAL`（本目錄）。

## 0. 定位

這是**在同一個 Paper11 評估契約下，拆解 OEWK 增量的機制消融**：
- 不是「六個方法挑最好的」，也不是新的 family 確認。
- 11 組的標籤都已讀過。結論等級為 `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`，屬機制拆解。
- 不使用 C，也不新試 k、窗口、相位、尺度、融合權重。

## 1. Gate 0：快取盤點（label-free；kuo 實測，`gate0/ma_gate0_inventory.csv`）

| 項目 | 結果 |
|---|---|
| frozen token | **492／492 的 sha 相符**：145 條在 `mmd_tokens_w240`，對其 `token_manifest.json`；347 條在 `p11_tokens_w240`，對 Paper11-C 的 `token_manifest.json` |
| Paper11-C score | 492／492 的 sha 相符；`scores_manifest.json` sha 為 `db0b4c14…e883` |
| MM-2 score archive | 245 條（A3 100、A4 100、NAB 45）全部在 manifest 內，sha 全部相符（manifest sha `0d7b71b1…5732`），每檔都有 7 個 memory arm |
| **MM-2 `AP_k3_ovl` 對 Paper11-C `OEWK`** | **245 條全部 max\|Δ\| = 0.0**（逐位元相同） |
| MM-2 `M0` 對已存 FIXED | ≤ 1.67e-7（各組最大值 1.0e-7 至 1.7e-7） |
| **需要新算** | **247 條**：A1 67、A2 100、MSL 27、SMAP 53，與 Issue 的預估一致。只計算 AP 類臂；M0 = FIXED 直接取已存向量 |
| `CACHE_INTEGRITY_BLOCKED` | 無 |

## 2. 固定的臂（`mm_score.py` 數學不變，sha `33f37bf6…f351`）

| 臂 | 定義 | 參考集 V_i | 統計量 |
|---|---|---|---|
| M0 = FIXED | 先對全部窗口（含 query）取逐位置 median prototype，再比較；直接取已存 FIXED | — | — |
| AP_med_self | 每個參考窗口取 patch 最小距離 | j ≠ i | lower median（`torch.median`） |
| AP_k3_self | 同上 | j ≠ i | 第 3 小 |
| **OEWK = AP_k3_ovl** | 同上 | \|i − j\| > 3 | 第 3 小 |
| AP_k1_ovl | 同上 | \|i − j\| > 3 | 最小 |
| AP_med_ovl | 同上 | \|i − j\| > 3 | lower median |
| AP_k1_self（補充，只作描述） | 同上 | j ≠ i | 最小 |

- **k_eff = min(k, |V_i|)：** 與 `mm_score.ostat` 一致，只在 A1 `real_54`／`_62` 的 6 個 query 觸發，各臂規則相同。
- **讀出：** L／M／P 融合、FIXED harmonic、bilinear、stitch、`align_anomaly_vector` 全部原樣。

**分數來源：**
- **REUSE245：** 直接複製 MM-2 向量（hash 驗證）。
- **NEW247：** `p11ma_score.py` 從 Paper11-C token 計算。每個尺度只算一次 `pairdist`，再對各參考集取各統計量。

## 3. 閘門

**score 階段（label-free；claim 檔 `$RUN/p11ma_score.claim`）：**
- **MA0：** scope = 492（245 + 247）；Paper11-C 與 MM-2 manifest 的 sha 符合本文 §1；逐檔核對 sha。
- **MA1（runner 等價）：** 以 token 重算 2 條 A3、1 條 NAB Art、2 條 A4 的 6 個 AP 臂，與 MM-2 向量比對，≤ 1e-6。
- **MA2：** 每條 reuse 序列的 MM-2 `AP_k3_ovl` 與 Paper11 OEWK 比對，≤ 1e-6（Gate 0 實測為 0）。
- **MA3：** 每條新序列的 `AP_k3_ovl` 與 Paper11 OEWK 比對，≤ 1e-6（同 token、同程式，預期為 0）。
- **輸出：** score manifest 的 sha 寫入 `gate.json`。

**metrics 階段（開啟標籤前，先確認 score 階段完成並重驗 sha）：**

evaluator parity（任一失敗即 TECH_STOP，不計算任何統計量）：
- **(a)** ORIG、FIXED、OEWK 的逐序列 VUS／M1／M2 與 Paper11-C 的 `p11_per_series_arm.csv` 比對：n = 488，≤ 1e-12（向量相同）。
- **(b)** MM-2 的 6 個臂（A3／A4／NAB，以 group 配對）與 `mm2_per_series.csv` 比對：n = 244，≤ 1e-6。MM-2 未算 VUS 的列略過並計數。
- **(c)** ORIG F1-max 與 E-EXPAND 比對：完全相同。
- **(d)** 本次 R5 與 dFIX 的 P1 平均與 CI 和 Paper11-C 的 dOEWK、dFIX 比對：≤ 1e-12。為此 R5 與 dFIX 沿用相同的 bootstrap 種子流。

## 4. 指標與統計（沿用 Paper11-C 契約）

- **指標：**
  - **唯一主要診斷：** VUS-PR（MM-D evaluator 公式）；
  - 次要：M1（point AP）、M2（causal EWMA AP）；
  - F1-max：repo 規則、benchmark-pooled、no-event 序列計入 FP；屬事後選閾值，不是部署指標。
- **有效樣本：** 488 條有標籤；4 條 no-event 不進入 AP／VUS。
- **CI：** 組內序列配對 bootstrap，B = 10,000，seed 20261109。R5／dFIX 的種子流與 Paper11-C 相同，其餘 contrast 用固定的不同種子。

**配對 contrast（逐序列、逐 benchmark）：**

| 編號 | contrast | 解讀限制 |
|---|---|---|
| R0 | AP_med_self − M0 | 同時改變了「prototype → 逐窗口比對」與「是否含 query」，**不是**純 aggregation 效果 |
| R1 | AP_k3_self − AP_med_self | 參考集相同，只比較 median 與第 3 近鄰 |
| R2 | OEWK − AP_k3_self | 排除時間相鄰窗口，同時改變參考集大小。**不可**單獨宣稱純時間因果；需與既有 MM-D RX_k3、RXF、UCR／WSD 結果一起解讀 |
| R3 | AP_k1_ovl − OEWK | 參考集相同，比較 k1 與 k3；必須列出反向的資料集 |
| R4 | AP_med_ovl − AP_med_self | 排除效果在 median 統計量下的版本，與 R2 對照 |
| R5 | OEWK − M0 | 與 Paper11-C 的 dOEWK 做 parity，不是新的確認 |
| 補充 | AP_k1_self − AP_k3_self、FIXED − ORIG | 只作描述 |

**匯總：**
- **P1：** 11 組等權（各 contrast 的主要摘要）；
- **敏感度：**
  - 新補的 247 條（A1、A2、MSL、SMAP 四組等權）；
  - 重用的 245 條（7 組等權）；
  - 來源等權（NAB／NASA／Yahoo）、序列加權、只含真實資料；
  - Paper11 的 S1 五組；
  - 去重（同 Paper11）、去除 k fallback 的 2 條。

**多重比較（事前指定）：**
- P1 層級：**以 R0–R5 六個 contrast 為一個 Holm 家族**；
- benchmark 層級：每個 contrast 內，以 11 組為一個 Holm 家族。

**全部 NO-GO 與負例都必須呈現。**

## 5. 給 Reviewer 的事前描述性對應（不自動選方法）

| Reviewer 選項 | 本結果需要呈現的證據 |
|---|---|
| `MEMORY_AGGREGATION_MECHANISM_WORTH_EXPLORING` | R1 在 P1 經 Holm 後仍為 GAIN，在 247 子集與來源等權下方向一致，且不只集中在一個 benchmark（同時報告留一組平均） |
| `OVERLAP_EXCLUSION_NOT_GENERAL` | R2 在 P1 不顯著或方向異質，或主要集中在少數組（例如 NAB Art）；R4 不支持 |
| `MEMORY_SIMPLE_BASELINE_SUFFICIENT` | R0 + R1 已解釋大部分 R5；以 R0 + R1 + R2 = R5 的分解比例呈現（點估計） |

這些只是事前固定的**描述**方式，最後判斷由 Reviewer 做出。不會因為某個臂分數高就把它改成主方法；例如 k1 不會升格為主方法。

## 6. 成本估計

- **encode：** 0。
- **計分：** 247 條的 Σn² ≈ 1.88M，其中 SMAP 占 1.62M。每個尺度一次 pairdist，估計 kuo GPU 約 20 分鐘。
- **metrics：** CPU，約 10 分鐘。
- 以上都是估計，不是承諾。

## 7. smoke（已執行；label-free 或合成標籤）

- **scorer**（`P11MA_SMOKE=1`；0 encode，只讀快取 token）：MA1 在 5 條序列的 6 個 AP 臂上，與 MM-2 向量的 max\|Δ\| **全部為 0.0**。
- **metrics**（`P11_SYNLABEL=1`；mock 分數：reuse 用 MM-2 向量，新序列以 OEWK 佔位；不開標籤檔）：完整程式路徑跑通。parity 在合成標籤下預期不通過，只驗證程式路徑。
- 結果在 `smoke/`。
