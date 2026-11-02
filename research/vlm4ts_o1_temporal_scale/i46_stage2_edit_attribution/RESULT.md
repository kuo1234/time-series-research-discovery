# Issue #46 結果：Stage 2 區間編輯歸因與安全回退（PR #45 零模型呼叫重播）

> 定位：**`DIAGNOSTIC_UPPER_BOUND / EXPLORATORY`**。12 條已讀序列、2 個替代模型（都不是 GPT-4o），無 confirm set，不做顯著性或新穎性宣告。本判定**不是** VLM4TS 研究的 STOP。
> 本次 0 次 VLM／API／Ollama 生成、0 encode、0 訓練、0 下載。GT 只在 kuo 的 `parity`／`eval` 讀取；repo 只放計數與彙總，不放事件邊界。

## 0. 三句話回答
1. **哪種修改有局部增量？** 只有 **DELETE（刪除 Stage 1 候選）**，而且只在**非點異常序列**上：主 arm LOCAL_Q4、NAB 長事件 α=0.1，`DELETE_ONLY` 的 Orion F1 由 **0.454 → 0.588**（TP 5 不變，FP 11 → 6；3 條中 2 條變好、0 條變差）；正常對照 FP 14 → 5。ADD 與 BOUNDARY_EDIT 在主 arm 沒有任何一層、任何 α 超過 Stage 1。
2. **相對 Stage1-only 是否仍有增量？** NAB α=0.1 的 DELETE 是**相對 Stage 1 的真實增量**，不只是修復。但同一格的 `FULL_RAW` 只有 0.333：`exchange-4_cpm_results` 的回覆無法解析，被當成空輸出，丟了 3 個 TP。`SAFE_FALLBACK` 從 0.333 回到 0.588，這一段**只是修復 VLM 自己造成的退步**。A3 點異常上，沒有任何 policy 超過 Stage 1：LOCAL 刪掉的 17 個候選中有 14 個是 TP，共失去 17 個事件。
3. **值得繼續投入模型成本的單一假說**：**「VLM 只當 FP 抑制器（只接受 DELETE，失敗時回退 Stage 1），且只用在事先以 label-free 方式判定為非點異常的序列。」** 但它有三個限制：門檻必須在未讀資料上前瞻固定；NIM 在 NAB 的 5 次刪除中有 2 次是 TP，跨模型不穩；先例 arXiv 2503.21833 已用 llama3.2-vision 做過假警報過濾，**不可宣稱新穎**。

**判定：`ATTRIBUTION_PASS_LOCAL_GAIN`**。依 PROTOCOL.md 事先固定的規則：parity 通過；主 arm 的 type policy（DELETE_ONLY）在 NAB_long α=0.1 相對 S1_ONLY 提高 pooled Orion F1，且有 2 條序列變好。增益僅限這一層與這一個 α，A3 全面退步。

## 1. P0 資料契約與對帳
- 來源 PR #45 @ `e32457c`：`SHA256SUMS` 全部相符，共 72 個回覆檔；prompt／image hash 72/72 相符；Stage 1 = ORIG+causal，排序、互斥、在界內；空候選 2 格。詳見 [preflight.json](preflight.json)。
- **#45 報表無條件重現**：把未修改的 `i44_stage2.evaluate` 在 kuo 重跑。結果：LOCAL 與 NIM 的 `i44_series_alpha_variant.csv` 各 144 列逐列相等（不含 wall／tokens），`i44_aggregate.csv` 各 60 列的計數與 F1 相等，記為 `ATTRIBUTION_PREFLIGHT: PASS`（[results/parity_i44_rerun.json](results/parity_i44_rerun.json)）。本研究的 S1_ONLY、FULL_RAW、CONF_STRICT、CONF_LENIENT 對 #45 的對應變體逐格比對，**0 列不符**（[results/parity_policy_vs_i44.json](results/parity_policy_vs_i44.json)）。
- 回覆四類（a 5xx／b 200 但無法解析／c schema invalid／d VALID）：LOCAL 0/3/0/33，NIM 9/8/0/19。schema-valid 且 `[]` 的有 2 格（LOCAL TS58|0.001、TS10|0.01），與錯誤→空**分開**處理。

## 2. P1 Label-free 編輯辨識（GT 前封存，commit `155ed25`）
| arm | KEEP | BOUNDARY_EDIT | DELETE | ADD | SPLIT | MERGE | COMPLEX |
|---|---|---|---|---|---|---|---|
| LOCAL_Q4 | 58 | 22 | 34 | 14 | 0 | 0 | 0 |
| NIM | 18 | 12 | 22 | 27 | 3 | 2 | 0 |

- 更正 #45 的口徑：#45 記 LOCAL「刪 56／增 36／邊界修改 22」，其中每個 BOUNDARY_EDIT 同時被算成 1 刪＋1 增。用分量計算後，真正的 DELETE 是 34、ADD 是 14。
- LOCAL 沒有任何 SPLIT／MERGE／COMPLEX，所以主 arm 的三個 type policy 完整覆蓋了全部非 KEEP 編輯。NIM 有 5 個歧義分量，type policy 不碰它們，只在 FULL_RAW 中生效。

## 3. Policy 重播（Orion unweighted，pooled；括號內為 TP/FP/FN）
### 3.1 主 arm LOCAL_Q4
| 層 | α | S1_ONLY | FULL_RAW | SAFE_FALLBACK_RAW | DELETE_ONLY | ADD_ONLY | BOUNDARY_ONLY |
|---|---|---|---|---|---|---|---|
| A3（8） | 0.1 | **0.612** (30/13/25) | 0.444 | 0.444 | 0.488 (21/10/34) | 0.582 (30/18/25) | 0.598 (29/13/26) |
| | 0.01 | **0.520** (20/2/35) | 0.356 | 0.356 | 0.394 | 0.506 | 0.494 |
| | 0.001 | **0.444** (16/1/39) | 0.282 | 0.373 | 0.400 | 0.442 | 0.417 |
| NAB 長事件（3） | 0.1 | 0.454 (5/11/1) | 0.333 (2/4/4) | 0.588 | **0.588 (5/6/1)** | 0.454 | 0.454 |
| | 0.01 | 0.533 (4/5/2) | 0.571 | 0.571 | 0.571 (4/4/2) | 0.533 | 0.533 |
| | 0.001 | 0.222 | 0.222 | 0.222 | 0.222 | 0.222 | 0.222 |
| 正常對照 FP | 0.1 / 0.01 / 0.001 | 14 / 11 / 2 | 5 / 11 / 2 | 5 / 11 / 2 | **5 / 9 / 2** | 14 / 13 / 2 | 14 / 11 / 2 |

- 逐序列（相對 S1）：NAB α=0.1 DELETE_ONLY 好／壞 = 2/0（`art_load_balancer_spikes` FP 3→1；`TravelTime_451` FP 6→3）。α=0.01 只有 1 條（`exchange-4` FP 1→0）。
- 對 A3 傷害最大的是 DELETE_ONLY：α=0.1 失去 9 個事件，3 條序列變差、1 條變好。
- repo pair-count F1 與 Orion 結論相同（[results/i46_policy_aggregate.csv](results/i46_policy_aggregate.csv)）。

### 3.2 次 arm NIM（只作描述；9 格 5xx、8 格無法解析）
- `FULL_RAW` 在 A3 α=0.1 的 precision 0.909 是假象：3 格 504 被當成空輸出。只看 schema-valid 的 5 格時，FULL_RAW 0.702 低於 S1 0.714（[results/i46_failure_handling.csv](results/i46_failure_handling.csv)）。
- `SAFE_FALLBACK_RAW` 在三個 α 都把 FULL_RAW 大幅拉回（A3 0.520/0.297/0.098 → 0.606/0.400/0.405），但沒有一格超過 S1。
- NIM 唯一的正差：A3 α=0.1 `ADD_ONLY` 0.612 → 0.634，有 2 個新事件（TS37、TS10 各 1 個；FP 13→14；2 條變好、0 條變差）。但 α=0.01 的 ADD_ONLY 讓 5 條序列變差（0.520 → 0.471）。NAB α=0.001 的 ADD_ONLY 0.222 → 0.333，新增 2 個事件，同時 FP +7。這些是單一 α 的不穩定訊號，不構成增量。
- NIM 的 DELETE 在 NAB 不乾淨：5 個刪除中 2 個是 TP，DELETE_ONLY 在 α=0.01／0.001 退步。

## 4. 編輯 × GT 歸因
[results/i46_ledger_gt_type_summary_by_group.csv](results/i46_ledger_gt_type_summary_by_group.csv)

| arm | 層 | DELETE：刪 FP／刪 TP（失去事件） | ADD：命中 GT／真正新增事件 | BOUNDARY_EDIT 數 |
|---|---|---|---|---|
| LOCAL | A3 | 3 / **14**（17） | 1/12，新增 1 | 6 |
| LOCAL | NAB | **6 / 0**（0） | — | 7 |
| LOCAL | 正常 | **11 / 0** | 0/2 | 9 |
| NIM | A3 | 2 / 6（7） | 2/14，新增 2 | 3 |
| NIM | NAB | 3 / 2（2） | 3/12，新增 2 | 6 |
| NIM | 正常 | 9 / 0 | 0/1 | 3 |

- LOCAL 在非 A3 序列的 17 個刪除**全部是 FP**；在 A3 的 17 個刪除有 14 個是 TP。
- 用 label-free 特徵看（候選長度兩組都落在 4–90 點、Stage 1 候選數），這兩組沒有明顯區隔；唯一的分界是序列型態（點異常 vs 長事件／正常）。

### BOUNDARY_EDIT 定位品質
[results/i46_boundary_quality_summary.csv](results/i46_boundary_quality_summary.csv)
- LOCAL 22 個邊界修改的分類：14 個是 FP→FP（只有索引位移，沒有定位意義）、2 個 HIT_LOST（都在 A3，**修改後失去事件**）、2 個多事件／換事件，只有 4 個 SAME_SINGLE_EVENT。
- 這 4 個 SAME_SINGLE_EVENT 全部往正確方向修正（TOWARD 4/4）。A3 的 2 個只把候選從約 32 點縮到約 28 點（事件長 1 點，IoU 0.032→0.035，沒有定位意義）。NAB 的 `art_load_balancer_spikes` α=0.1 的絕對誤差 163 → 71，是真的定位改善，但事件層級的 F1 沒變。
- 結論：沒有證據顯示邊界編輯提升了事件層級的成績；`BOUNDARY_ONLY` 在 A3 每個 α 都失去 1 個事件。

## 5. 具體案例（含增益與反例）
1. **增益**：`TravelTime_451` α=0.1（LOCAL，valid）。VLM 刪掉 3 個 Stage 1 候選（[49,99]、[182,229]、[1741,1763]），3 個都是 FP；唯一的 TP 候選保留。FP 6→3，TP 1→1。
2. **增益**：`ec2_cpu_utilization_c6585a` α=0.1（LOCAL，正常對照）。刪掉 9 個候選，全部是 FP，FP 14→5。
3. **反例（有害刪除）**：`A3Benchmark-TS10` α=0.1（LOCAL，valid）。刪掉 3 個候選，3 個都是 TP，其中 [1155,1244] 一個候選就涵蓋 3 個事件，共失去 5 個事件。α=0.01 時模型回 `[]`（schema-valid 的「真刪除」），2 個 TP 候選全部刪掉。
4. **反例（失敗被當成刪除）**：`exchange-4_cpm_results` α=0.1（LOCAL）。回覆是 Markdown 純文字（文字中其實列出了區間），上游 parse 失敗後等於空輸出：FULL_RAW 的 TP 3→0。SAFE_FALLBACK 回到 3/2/1。這是 VLM 失敗造成的退步，不是模型判斷。
5. **反例（NIM 假 precision）**：A3 α=0.1 有 3 格 504，被當成空輸出 → FP 降到 2。schema-valid 子集上 FULL_RAW 反而低於 S1。

## 6. 先例對照（小型）
- arXiv 2503.21833 *Refining Time Series Anomaly Detectors using Large Language Models*：用 llama3.2-vision 對既有偵測器的候選區間判斷真／假警報，只過濾、不新增（等同 delete-only），報告 precision 提升、但會漏掉部分異常。
- VLM4TS 論文本身（2506.06836）也把 Stage 2 定位為 verification，並觀察到「保守型模型 precision 高、recall 低」。
- 因此「delete-only＋失敗回退」**不可宣稱新穎**。本研究可貢獻的只有：(i) 以 label-free 分量匹配分開編輯類型，修正 #45 的 split／merge 與錯誤→空混淆；(ii) 在這兩個替代模型上，刪除只在非點異常型態可信。

## 7. 可否證假說（不在本批次調門檻、不宣稱 confirm）
- **H1**（唯一推薦）：在事先以 label-free 規則判定為非點異常的序列上（門檻在非測試資料上固定，例如原始序列的尖峰性統計量或事先宣告的資料族），`DELETE_ONLY + SAFE_FALLBACK` 的 pooled Orion F1 高於 S1_ONLY，且 recall 不下降；在點異常序列上預期無增量。
  - 否證條件：在未讀資料上 FP 下降但 TP 也被刪，或 F1 不升。
  - 需要：新的前瞻 protocol、未讀資料、另外授權；並須同時報 Stage 1 echo arm 與 VLM 成本。
- 不提 H2：ADD 與 BOUNDARY 在主 arm 沒有可支持的訊號。

## 8. 成本
- 本研究重播：0 次呼叫，kuo CPU 約 1 分鐘。
- 若要實際部署任何 VLM policy，仍需每格付一次 VLM 呼叫。#45 LOCAL 36 次呼叫：wall 2,416 s，prompt／completion tokens 15,220／8,005，US$0。

## 9. 檔案與重跑
- `python test_i46_matching.py`（27 項）→ `python i46_attr.py preflight|ledger ../i44_stage2_paper_protocol .` → 在 kuo 執行 `python i46_attr.py parity|eval $HOME/vlm4ts_phase_r <I44> out/`（kuo job `5bc935f2`）。
- repo 中的結果：`results/` 下逐序列×α×policy 的計數、彙總、編輯類型×GT 彙總、邊界品質彙總、失敗處理對照、兩份 parity。逐分量的 GT 對應（`i46_ledger_gt_attribution.csv`、`i46_boundary_quality.csv`，含事件邊界）**只留在 kuo／本地，不提交**。
- 自審：(1) 匹配不讀 GT，並在 GT 前封存（`155ed25`）。(2) 失敗回覆不產生 DELETE。(3) 判定規則事先固定；增益只在 1 層 × 1 α、3 條序列，屬已讀資料上的事後觀察。(4) NIM 只作描述。(5) 沒有調任何門檻。
