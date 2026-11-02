# Issue #38 結果：Stage 1 的分數改善有沒有變成 Stage 2 的候選？

> 描述性診斷，不是方法成功，也不是科學確認。**Stage 2（VLM）沒有呼叫**，端到端品質記為 `NOT_ASSESSED_END_TO_END`。

**核心判斷**
- 在上游的 causal-EWMA 路徑下，`idx` 修正（FIXED）帶來的 raw 分數改善，在點異常資料上**沒有變成更好的 Stage 2 候選**，反而更差：
  - A3 w240：淨少命中 7 個事件，FP 候選區間多 16 個；
  - A3 w28：淨少 13 個事件，FP 多 15 個。
- 失去的事件大多是**時間定位**問題：候選區間存在，但落在事件後 1–3 點，並非分數不夠高。
- 換成離線的雙向平滑（ZP）時，同一個修正在 A3、A4、w28 都增加了命中，FP 也沒有增加。
- NAB 長事件上兩條路徑都沒有可觀察的增益。

## 1. 執行與資源

- **執行前記錄**：[I38_PLAN.md](I38_PLAN.md)，commit `0e7d4da`，在任何指標計算之前 push。
- **腳本**：[i38_candidates.py](i38_candidates.py)、[i38_stage2_view.py](i38_stage2_view.py)、[i38_analyze.py](i38_analyze.py)。SHA-256 列在 [SHA256SUMS](SHA256SUMS)，執行前用 `sha256sum -c` 核對。
- **執行**：
  - smoke：kuo job `5f8f6cf8`，每組 1 條序列，只看形狀與 parity；
  - 正式：kuo job `dd8007dc`，265 條序列，CPU，wall 1.24 s，user 10.2 s，peak RSS 194 MB；
  - 彙總：本機 CPU。
- **成本**：新增 image encode **0 次**（全部重播已存的 E-ALIGN／E-CONFIRM 分數），VLM／API 呼叫 0 次，訓練 0 次。
- **輸入**：kuo `$HOME/vlm4ts_phase_r` 下的 `e_align_20261027/scores/{A3_w240,NAB_w240,A3P20_w28}/`、`e_confirm/out/scores/{A4,NABU}/`，標籤沿用既有 run。分數存檔的 SHA 前後相同（`ARCHIVE_UNCHANGED`）。

**Parity**
- **Stage 2 輸入**：replay 的 ORIG+causal 候選，與 Phase R 實際寫給 Stage 2 的 `<file>_vision_metrics_windowwise.json` 在 3 個 α 下**逐區間相同**，111/111 條（A3 100 + NAB 11）。
- **Orion 計數**：causal 路徑的候選數 2205/2205 列、Orion tp/fp/fn 2196/2196 列（有事件者），與已提交的 `baseline_audit/results/paper_f1_per_series_counts.csv` 相同。
- **AP**：raw 與 post AP 和 `e_align`／`e_confirm` 已提交的逐序列值相比，最大差距 5.0e-6，即 CSV 的 5 位小數捨入。
- 結果見 [results/i38_parity.json](results/i38_parity.json)、[results/i38_run_summary.json](results/i38_run_summary.json)。

**樣本**：每個集合取全部序列，沒有挑選。
- 主要：A3 w240（100 條，已讀，探索）、NAB Art＋AdEx（11 條，已知反例）。
- 補充、描述：A3 w28 pilot20、A4（100 條）、NABU（34 條；含 1 條無事件序列，只計 FP）。A4 與 NABU 是已讀的 E-CONFIRM 資料，**不作 confirm**。

## 2. Stage 2 實際看到什麼（0be0fc5）

- **候選文字**：`VLM_inference.py` 讀取 `_vision_metrics_windowwise.json[str(α)]["detected_intervals"]`，在 prompt 末尾附一行 `Vision-based model detected intervals (alpha=…): [[s,e],…]`。
  - 索引是 0-based、含端點，**只有起訖點**。
  - 沒有分數、峰位、信心或門檻。
- **圖像**：`<file>_timeseries_raw.png`，以上游 `plot_time_series_with_anomalies` 繪製**原始 CSV 值**。
  - 圖上**不畫候選區間**，也不畫分數。
  - 依 4 個固定案例重建：畫布 1200×342 px，繪圖區寬約 1079–1108 px。
  - 每個時間點約 **0.59 px**（A3，T=1680）、**0.25 px**（Art，T=4032）、**0.62 px**（AdEx，T=1624）。
  - x 軸刻度約每 125 點一個（A3），另有中點刻度。
  - 來源：[results/stage2_view.json](results/stage2_view.json)、`figures/*_timeseries_raw.png`。
- **VLM 的權限**：prompt 允許 VLM 刪除與**新增**區間，並要求它「依刻度估計邊界」。所以 Stage 1 的候選召回**不是** Stage 2 的上界。
- **Stage 2 缺少的資訊**：
  - 候選區間是否偏離事件：A3 的候選平均寬約 24–29 點，事件多為 1 點；
  - Stage 1 的分數強度；
  - 平滑方式與延遲。
- VLM 能否從圖上自行看見點異常（A3 的尖峰在圖上清楚可見）並修正邊界，**未驗證**；不能用像素尺寸推論它一定做不到。

## 3. 主要結果（α = 0.01，pooled）

| 集合 | 臂＋路徑 | 事件命中／總數 | 事件召回 | 候選數 | FP 候選 | 近失（≤3 點） | Orion F1 | raw AP | post AP |
|---|---|---|---|---|---|---|---|---|---|
| A3 w240 | ORIG+causal（上游） | 280/939 | 0.298 | 263 | 28 | 19 | 0.449 | 0.067 | 0.082 |
| | FIXED+causal | 273/939 | 0.291 | 283 | 44 | **42** | 0.435 | 0.117 | 0.050 |
| | ORIG+ZP | 258/939 | 0.275 | 239 | 24 | 19 | 0.423 | 0.067 | 0.052 |
| | FIXED+ZP | 290/939 | 0.309 | 264 | 21 | 12 | 0.464 | 0.117 | 0.134 |
| A3 w28（pilot20） | ORIG+causal | 101/215 | 0.470 | 138 | 48 | 21 | 0.555 | 0.289 | 0.129 |
| | FIXED+causal | 88/215 | 0.409 | 144 | 63 | **36** | 0.481 | 0.472 | 0.094 |
| | ORIG+ZP | 103/215 | 0.479 | 110 | 19 | 4 | 0.611 | 0.289 | 0.188 |
| | FIXED+ZP | 114/215 | 0.530 | 121 | 20 | 3 | 0.653 | 0.472 | 0.270 |
| NAB Art＋AdEx | ORIG+causal | 9/17 | 0.529 | 18 | 7 | 0 | 0.545 | 0.313 | 0.326 |
| | FIXED+causal | 9/17 | 0.529 | 17 | 7 | 0 | 0.545 | 0.306 | 0.310 |
| | ORIG+ZP | 9/17 | 0.529 | 16 | 6 | 0 | 0.563 | 0.313 | 0.345 |
| | FIXED+ZP | 9/17 | 0.529 | 17 | 7 | 0 | 0.545 | 0.306 | 0.339 |
| A4（補充） | ORIG+causal | 146/835 | 0.175 | 155 | 34 | 11 | 0.288 | 0.048 | 0.054 |
| | FIXED+causal | 150/835 | 0.180 | 172 | 45 | 19 | 0.291 | 0.069 | 0.034 |
| | FIXED+ZP | 154/835 | 0.184 | 158 | 29 | 9 | 0.303 | 0.069 | 0.074 |
| NABU（補充） | ORIG+causal | 50/77 | 0.649 | 153 | 98 | 0 | 0.444 | 0.371 | 0.411 |
| | FIXED+causal | 51/77 | 0.662 | 161 | 103 | 0 | 0.442 | 0.370 | 0.406 |
| | ORIG+ZP | 43/77 | 0.558 | 103 | 57 | 0 | 0.486 | 0.371 | 0.464 |
| | FIXED+ZP | 43/77 | 0.558 | 107 | 61 | 0 | 0.475 | 0.370 | 0.463 |

完整表（含 PONLY、α = 0.1／0.001、寬度）見 [results/i38_aggregate.csv](results/i38_aggregate.csv)。

**逐序列配對（FIXED − ORIG，同路徑，α = 0.01）**：

| 集合 | 路徑 | 命中增加／減少的序列數 | FP 候選增加／減少的序列數 |
|---|---|---|---|
| A3 w240 | causal | 15／19 | 21／8 |
| A3 w240 | ZP | 29／4 | 7／11 |
| A3 w28 | causal | **0／9** | 9／2 |
| A3 w28 | ZP | 11／3 | 5／5 |
| A4 | causal | 12／7 | 18／7 |
| A4 | ZP | 29／3 | 10／11 |
| NAB Art＋AdEx | 兩種 | 0／0 | — |

見 [results/i38_paired.csv](results/i38_paired.csv)。

## 4. 逐事件歸因（ORIG → FIXED，α = 0.01）

| 集合 | 路徑 | gained | lost | lost 的原因（NEAR_TIMING／THRESHOLD_SHIFT／SCORE_BELOW） | lost 事件上 FIXED 平滑峰位的中位偏移 |
|---|---|---|---|---|---|
| A3 w240 | causal | 17 | 24 | **19**／1／4 | **+10.5 點**（峰在事件之後） |
| A3 w240 | ZP | 40 | 8 | 4／2／2 | +18 |
| A3 w28 | causal | 0 | 13 | **13**／0／0 | **+3 點** |
| A3 w28 | ZP | 14 | 3 | 1／2／0 | +1 |
| A4 | causal | 13 | 9 | 7／1／1 | +7 |
| A4 | ZP | 34 | 4 | 2／0／2 | +14 |
| NAB Art＋AdEx | 兩種 | 0 | 0 | — | — |

歸因順序固定在執行前記錄 §3：先看 ±3 點內有沒有候選（NEAR_TIMING），再看是否為門檻移動，其餘歸為 SCORE_BELOW。見 [results/i38_event_causes.csv](results/i38_event_causes.csv)、[results/i38_event_transitions.csv](results/i38_event_transitions.csv)。檔案只含彙總計數，沒有事件位置。

**解讀**
- 在 causal 路徑上，FIXED 失去的事件，大多在 ±3 點內仍有 FIXED 自己的候選，而且平滑後的峰位落在事件**之後**。
- 這與「修正後 raw 峰位對準事件，causal EWMA 的延遲再把它推到事件之後」一致。結果是候選區間從「覆蓋事件」變成「緊接在事件之後」：命中變少，近失與 FP 候選變多（A3 的近失從 19 增至 42）。
- 門檻移動（THRESHOLD_SHIFT）與分數不夠高（SCORE_BELOW）都只是少數。
- 這是時間定位的機制證據，**不是**唯一辨識。歸因規則的優先序本身會把「既近又低分」的事件歸到 NEAR_TIMING。

## 5. 描述性判定（FIXED vs ORIG，α = 0.01；規則見執行前記錄 §4）

| 集合 | causal（上游） | ZP（離線） |
|---|---|---|
| A3 w240 | `SCORE_ONLY_GAIN`（raw AP +0.050；事件 −7；FP +16；Orion F1 −0.014） | `INTERVAL_GAIN_OBSERVED`（事件 +32；FP −3；F1 +0.041） |
| A3 w28 | `SCORE_ONLY_GAIN`（raw +0.183；事件 −13；FP +15；F1 −0.074） | `INTERVAL_GAIN_OBSERVED`（事件 +11；FP +1；F1 +0.042） |
| A4（補充） | `INTERVAL_GAIN_OBSERVED`，依規則成立，但實際**近乎打平**：事件 +4（13 增、9 減）、FP +11、F1 +0.004 | `INTERVAL_GAIN_OBSERVED`（事件 +30；FP −2；F1 +0.052） |
| NAB Art＋AdEx | `NO_OBSERVED_GAIN` | `NO_OBSERVED_GAIN` |
| NABU（補充） | `TRADEOFF`（事件 +1；FP +5） | `NO_OBSERVED_GAIN` |

另外兩點：
- ZP 這一欄比較的是 FIXED+ZP 與 ORIG+ZP。若改和上游的 ORIG+causal 比，FIXED+ZP 在 A3、w28、A4 的事件召回與 F1 也都較高。但在 NAB 上，ZP 本身的效果（ORIG+ZP 0.486 vs ORIG+causal 0.444）大於修正的效果。
- ZP 是非因果、只能離線使用的後處理。

## 6. 三個問題

**(1) 分數改善有沒有改善送往 Stage 2 的候選？**

- **在上游 causal 路徑上，點異常資料沒有改善**：A3 與 w28 的命中變少、FP 候選變多。可區分的主因是**時間定位**：修正後的峰位，被 causal EWMA 的延遲推到點事件之後。區間合併不是原因，因為上游 padding = 0，不合併。
- A4 近乎打平。
- 在 ZP 下有改善，所以 raw 分數的資訊確實存在，只是被 causal 平滑的時間行為吃掉了。
- 為什麼 ZP 在 A3 上淨增 32 個事件，而不只是補回時間偏移，目前**未辨識**。這與 E-CONFIRM 的「非時間成分」一致。

**(2) 點異常與反例上，增益與代價的方向是否一致？**

- **不一致。**
- **最重要的反例是 A3 w28＋causal**：raw AP 增益最大（+0.183，20/20 條變好），但 9 條序列失去事件、0 條增加，Orion F1 從 0.555 降到 0.481。這說明 raw 排序改善可以和候選品質下降同時出現。
- NAB Art＋AdEx 上兩種路徑的事件命中都完全不變（9/17）。修正對長事件沒有可見的影響，raw AP 略降 0.007。

**(3) 下一個值得驗證的瓶頸在哪裡？**

依本次證據，**最先是 Stage 1 的 score → interval（平滑的時間行為）**，其次是候選訊息的呈現；Stage 2 本身目前**無法判斷**。以下兩個假說都**未執行**。

- **H-A（score → interval）**：在 causal 路徑上，對 FIXED 的平滑分數做固定、label-free 的延遲補償（即既有的 LC：平移 round((span−1)/2)），會讓 A3／w28 上 NEAR_TIMING 的失去事件回到命中，而且 FP 候選不比 ORIG+causal 多。
  - **否證條件**：FIXED+LC 在 A3 w240 上的事件召回 ≤ ORIG+causal 的 0.298，或 FP 候選 > 28。
  - **最低成本**：用本次的 replay 腳本，對已存分數多加一條路徑。0 次 encode、CPU 數秒。
  - **注意**：LC 會把告警延遲 L 點才發出，所以不是零延遲的線上方法；它也不能和已讀資料上挑出來的 ZP 混為一談。
- **H-B（候選呈現 → Stage 2）**：Stage 2 只拿到起訖索引，以及每點約 0.6 px 的全序列圖。對 1 點寬的事件，「候選緊接在事件之後 1–3 點」的錯誤，在 prompt 中沒有任何可用的訊號。所以 Stage 1 的時間定位錯誤，在 Stage 2 的保留／刪除下不會被修正，只能靠 VLM 從圖上新增。
  - **否證條件**：在固定的小樣本上，比較餵 ORIG+causal 與 FIXED+causal 候選時的 VLM 輸出。若 FIXED 那一組近失事件的最終命中率不低於 ORIG 那一組，H-B 就被否證。
  - **最低成本**：例如 A3 中事先固定的 20 條序列，α = 0.01，兩組候選，共 40 次 VLM 呼叫。**這需要另行授權 VLM／API，本次沒有執行。**

## 7. 限制

- A3、NAB Art＋AdEx、A4、NABU 都已讀過；w28 只有 pilot 20 條。全部是描述，沒有 CI 或顯著性檢定。
- 歸因的三類有優先順序，不是互斥的因果分解。近失的容差固定為 3 點，沒有做敏感度分析。
- 只用上游的全域 μ+zσ 門檻；中位數／MAD 與滑動門檻（上游有實作，但預設關閉）都沒有測。
- 案例圖（`figures/case_*.png`）只作診斷，不用來挑設定。Yahoo 與 NAB 的圖只顯示序列形狀，原始資料沒有隨 repo 散布。
- Stage 2 沒有任何實驗；所有 Stage 2 相關的敘述，都只是介面層級的觀察。
