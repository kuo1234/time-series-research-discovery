# Round 5 獨立深度審計 — frozen ViT4TS scale × view plug-in

**審計判定：`AUDIT_PASS_WITH_QUALIFICATIONS`**
**最終建議：保留結果原樣（keep result as-is）＋新增解釋勘誤（add interpretation erratum）；結果判定不需更正。**

| 項目 | 內容 |
|---|---|
| 任務 | Issue #89 comment `7122849927`（Independent deep audit task — Round 5 / PR #90） |
| 審計對象 | shared Draft PR #90，branch `research/cross-paradigm-discovery-2026-11-23`，HEAD `d5b33c70e8f29a02c692df4850f7ef0a96abf987` |
| 性質 | audit-only：未提出或執行新方法；未開任何 benchmark label；未用任何真實資料；未訓練 CLIP/adapter/LoRA；未做任何新 encode |
| 未修改 | Round 5 sealed protocol、A1–A8、runner、raw scores、manifests、`round5_result.json`、`round5_metrics_by_seed.json`、結果備忘錄、對抗審查、CI 附錄、shared README、PR #87 |
| 可重現 | [`round5_deep_audit/audit_round5_deep.py`](round5_deep_audit/audit_round5_deep.py) → [`ROUND5_DEEP_AUDIT_RECOMPUTED.json`](round5_deep_audit/ROUND5_DEEP_AUDIT_RECOMPUTED.json)、[`round5_preproc_feedback_per_seed.csv`](round5_deep_audit/round5_preproc_feedback_per_seed.csv)；執行前後 Round 5 實驗目錄 390 個檔案 SHA-256 完全相同 |

本文所有數字均來自上列腳本輸出或已提交 artifact；事後（post-hoc）診斷皆明確標示，不構成新的預登記結果，也不改變 A8 判定。

---

## 0. 摘要

1. **數值完全可重現。** 由 `round5_metrics_by_seed.json` 重算的 10 個主要配對對比、操作性 factorial 對比、medium/long 守門及其 10,000 次 generator 分層 cluster bootstrap CI，與 `round5_result.json` 的最大絕對差為 **0**。另外從 366 個 raw score 陣列獨立重建所有臂（sklearn AP），與存檔逐 seed family AP 最大差 `1.1e-16`。
2. **`S10 ≡ REDUCER_MEAN` 是構造上的恆等式，不是數值巧合**（§3）。在 348 條 gate-calibration＋test 序列上逐位元相同。本輪 best reducer 恰為 MEAN，因此「候選 vs 最佳 reducer」與「`S11−S10`」是**同一個檢定**。
3. **A8 標籤在協議上正確，但會被過度解讀。** 基礎協議 §6 原本把 `SIMPLE_REDUCER_SUBSUMED` 排在 scale 解釋之前；A1 在任何指標前把它降為「僅在沒有成分臂解釋時」。用同一批數字重放：A8 → `SCALE_ONLY_EXPLAINS_GAIN`，基礎 §6 順序 → `SIMPLE_REDUCER_SUBSUMED`。兩個謂詞同時成立。建議加註 `S10_MEAN_REDUCER_EQUIVALENT`。
4. **「factorial 交互」不是交互。** 四個臂逐點構成巢套鏈 `S00 ≤ S01 ≤ S11 ≤ S10`（250,560 個時間點零違反）。`S11 = S10 − (A−G)`，負對比的最窄可辯護解讀是：pairwise co-exceedance 門控拿掉了 `S10` 所用、具排序訊號的未受支持超量（§4）。
5. **前處理混淆成立，且集中在 spike4。** spike4 在 pinned 全序列 detrend＋min–max 下，中位數讓全域範圍擴大 1.477 倍、非事件點中位位移 36.4 px；不含事件的視角分數變化達含事件視角的 0.88（P）–1.01（LMP）倍。reversal8 幾乎純局部（範圍比 1.000、最大位移中位 0.008 px）。聚合 `S11−S10 = −0.1458` 主要來自 spike4（−0.2754），reversal8 只有 −0.0162 且 CI 跨 0（§5，post-hoc）。
6. **phase 對齊未被識別。** `S11_PHASE_SLOT_PERM` 依構造不變。random donor 是「同一組四張視窗影像內 ±16/32/48 樣本」的時間錯位 null（事件區 240/240 共享 4 個視窗、0 個落在事件內）。由於 step 60 ≡ 12 (mod 16)，任一時間點的四個局部 patch phase 恆為陪集 `{r, r+4, r+8, r+12}`（r = t mod 4）；事件中心 360 只測到 4 類中的 1 類、64 個 exact signature 中的 1 個（§6）。
7. **停止／不訓練決定仍然正確。** 候選在聚合與兩個家族上都低於 `P_CAL`，也不高於 `S10`。Round 5 沒有提供開啟 Phase 4 的依據（§8）。

---

## 1. 審計範圍與方法

- 取得方式：以顯式 URL fetch PR #90 branch（tip = `d5b33c7`），`git archive` 匯出至審計工作區；未觸碰使用者本機 checkout。
- 讀取：`ROUND5_PROTOCOL.md`、A1–A8、`round5_scale_view_plugin.py`（SHA-256 `0955f428…a7da`，與 `encode_manifest.json`、兩次 Phase 0 attempt 記錄的 runner hash 一致）、全部 manifest、366 個 `raw_scores/*.npz`、`rank_calibration_tables.npz`、`calibration_state.json`、`round5_metrics_by_seed.json`、`round5_result.json`、結果備忘錄、對抗審查、CI 附錄與其腳本、git 歷史，以及 GitHub repository events。
- 重算路徑：（a）以 runner 自身函式（`fit_rank_tables`/`apply_rank_tables`/`fit_excess_threshold`/`make_series_arms`）重放；（b）另寫獨立向量化實作＋`sklearn.metrics.average_precision_score` 交叉檢核。兩者與存檔一致（rank 表差 0、`τ_E` 完全相同 = 1.666015297056018、q99 門檻差 0、臂分數最大差 8.9e-16）。
- 前處理量化：只用 runner 的純 NumPy 產生器（`generate_padded_base`、`condition_values`）重生成合成原始序列，再用 pinned `VLM4TS@0be0fc5 src/preprocessing/preprocess.py::preprocess_time_series`（SHA-256 `ea28f2da…c6b3`，與 runner `SOURCE_PINS` 相同，已驗證）做前處理。**沒有 render，也沒有 encode。**
- 環境：Python 3.11、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.9.1，CPU。

---

## 2. 審計線 1 — 協議時序與事後風險

### 2.1 時序

| Commit | 時間 (+08) | 檔案 | 內容 | 分類 |
|---|---|---|---|---|
| `205c3bc` | 11:51:24 | `ROUND5_PROTOCOL.md` | 基礎協議：候選 `S11 = B + A·C`；判定順序 §6：INCONCLUSIVE → **SIMPLE_REDUCER** → SCALE_ONLY → VIEW_ONLY → NO_GO → PASS | 基準 |
| `398d3dc` | 11:54:24 | A1 | ①source-gate 解讀；②新增 `S11−S00 ≥ +0.02` 門檻；③random donor 精確 signature 分層；④**判定優先序：SIMPLE_REDUCER 只在「沒有成分臂解釋正增益」時才可判** | ②③為收緊或澄清；④為**決策分類學的實質變更**（指標前） |
| `43762ea` | 11:55:41 | A2 | **候選算子由 `A·C` 改為 pairwise `G`**；random null 改為跨時間 pair 公式；sentinel 改為 G | **假設操作化的實質變更**（指標前）；`S10`/`S01` 未改 |
| `672b339` | 11:59:58 | A3 | 覆蓋直方圖簡寫更正為 12-band 精確向量 | 實作澄清 |
| `c1d73d9` | 12:02:26 | A4 | 新增 `P_RAW` 門檻；把 factorial 對比限縮為「操作性歸因檢查」；定義「排除目標視角」；donor offset 記錄 | 收緊＋解釋限縮 |
| `6cedffa` | 12:05:01 | A5 | 逐尺度內部點投影（NaN/Inf→0、各自 resize/top-60） | 實作澄清（`LMP_RAW`/`P_RAW` 路徑不變） |
| `6bb5fd0` | 12:10:30 | A6 | 同一 base seed 的所有條件共用一個 donor map | 實作澄清 |
| `4f6745b` | 12:12:30 | A7 | random 端點按 signature 序位對齊 | 實作澄清 |
| `2ae883a` | 12:20:23 | A8 | 主域 donor 完整性；benign 與異常 nuisance 分開；medium/long 分別守門；判定謂詞形式化 | 澄清；優先序沿用 A1 |
| `806f6d3` | 12:26:02 | runner | 凍結 runner `0955f428…` | 凍結 |
| — | 12:27:42 | Phase 0 attempt 1 | 環境缺 `huggingface_hub`，INCONCLUSIVE、未產生分數 | 環境失敗，非協議變更 |
| — | 12:29:02–12:29:36 | Phase 0 attempt 2 | PASS（runner hash 同上） | — |
| `5957aa7` | 13:05:41 | 結果 | raw scores、metrics、result、memo、review、README | — |
| `d5b33c7` | 13:13:14 | 結果後 | benign CI 附錄與腳本；memo/review/README 措辭；`series_manifest.json` 改為緊湊 JSON | 非判定性；見 §2.3 |

所有提交的 author date 都等於 committer date。Phase 0 時間取自 attempt JSON 的 `completed_local`/`started_local`。

### 2.2 伺服器端證據與其限度

- GitHub repository events feed 在 Round 5 期間只顯示一次本分支 push：`2026-11-24T04:00:01Z`（+08 為 12:00:01），`43762ea → 672b339`。這在**伺服器端**證明：基礎協議、A1、A2 在 12:00:01 前已存在於遠端，A3 於該時刻推送。A1 的優先序變更與 A2 的算子變更因此可獨立驗證早於 Phase 0（12:27）及任何品質指標。
- A4–A8、runner、結果的推送**不在** events feed 中（該 feed 不保證完整）。這些項目的「在 Phase 0 前封存」只由提交時間戳與 JSON 內部時間佐證：彼此一致，但屬自我申報。列為 **U1（未解決、低風險）**。

### 2.3 結果後修改（`d5b33c7`）

- `round5_result.json` 與 `round5_metrics_by_seed.json` **未被修改**（diff 清單不含兩者）。
- `series_manifest.json` 由 70,981,698 bytes 改為緊湊 JSON（16,899,380 bytes）。新舊內容解析後完全相等；以 runner 的語意雜湊定義（`sha256(json.dumps(obj, sort_keys=True))`，runner L1300）重算得 `f331c42e…`，與 `encode_manifest.json` 記錄一致。備忘錄的說法成立。
- 附錄記錄的 `input_per_seed_metrics_sha256`、`audit_script_sha256` 與實際檔案一致；附錄重放判定不變（`replay_decision_unchanged: true`、`evaluation_output_files_modified: false`）。

### 2.4 判讀

- **沒有事後假設漂移的證據。** 主要估計量（spike4＋reversal8 的 local-detail macro point AP）、split、seed、margins 自基礎協議起未改；所有 margin 只被收緊（A1 新增 S00 門檻、A4 新增 P_RAW 門檻、A8 讓 medium/long 分別守門）。
- **但有兩個「指標前、實質」的變更需在解讀時記住：**
  1. **A2 改變了被檢驗的候選本身**（`A·C` → `G`），而 `S10`/`S01` 未跟著重設計。這是 §4 中 factorial 不再是 factorial 的直接原因。
  2. **A1 改變了判定分類學**：同一組數字在基礎 §6 順序下會得到 `SIMPLE_REDUCER_SUBSUMED`，在 A1/A8 下得到 `SCALE_ONLY_EXPLAINS_GAIN`（§3.3）。這不影響 PASS/NO-PASS，只影響失敗被如何命名；但因 `S10 ≡ REDUCER_MEAN`，這個命名差異具有科學意義。
- 其餘 A3/A5/A6/A7 屬合法的實作澄清。

---

## 3. 審計線 2 — 代數／對照審計

### 3.1 `S10 ≡ REDUCER_MEAN`：構造上的恆等式

runner `make_series_arms`（`round5_scale_view_plugin.py` L1477–1565）：

- L1491：`e_values = [float(E[v, c]) for v, c in zip(views, local_cols)]`，其中 `local_cols = t − 60·v`。
- L1496：`timestep["A"][t] = float(np.mean(e_values))`。
- L1538：`"S10": project_timestamp_scores(timestep["B"] + timestep["A"])`。
- L1544–1553：`REDUCER_MEAN` 以 `values = [E[v, t − v*STEP] for v in views]`（同一組視角、同一順序、同一值）計算 `float(np.mean(values))`，再 `project_timestamp_scores(timestep["B"] + red)`。

兩臂對**任意輸入**都以相同順序對相同 float64 值做相同運算，因此逐位元相同。這不是本輪資料的性質；基礎協議 §4 本身就把 `A_t` 定義為 `mean_v E_{v,t}`，而 `REDUCER_MEAN` 定義為 `B + mean(E_{v,t})`。實測：348 條序列（18 gate-cal＋330 test）逐位元相同；30 個 seed 的 primary AP 完全相同。

### 3.2 其他重複或巢套

| 關係 | 成立依據 | 後果 |
|---|---|---|
| `S10 ≡ REDUCER_MEAN` | 構造 | reducer 控制不是 `S10` 的獨立對照 |
| `S11_PHASE_SLOT_PERM ≡ S11`（差 ≤ 1.8e-15） | 構造：`G` 是 `{E_v}` 多重集合的對稱函數，phase slot 根本不是 `G` 的輸入；L1505 只把 `e_values` 反轉 | 僅為對稱性診斷（§6.1） |
| `S11_minus_best_simple_reducer ≡ S11_minus_S10` | 資料：本輪 best reducer = MEAN（0.4778 > MAX 0.4673 > MEDIAN 0.4186 > MIN 0.3782） | Gate 3 的「constituent」與「reducer margin」在本輪是同一檢定 |
| `S10 = LMP_CAL + E_ONLY`；`S01 = LMP_CAL + SUPPORT_ONLY` | 構造（加性） | — |
| `S00 ≤ S01 ≤ S11 ≤ S10` 逐點 | `S00≤S01`、`S00≤S11`、`S11≤S10` 由構造保證；`S01≤S11` 需 `τ_E ≥ 1`（本輪 1.666，屬資料條件） | 四臂是同一基底上的巢套增量（§4） |
| `REDUCER_MIN ≤ REDUCER_MEDIAN ≤ REDUCER_MAX`；`MIN ≤ S10 ≤ MAX` | 構造 | — |
| `S11_RANDOM_VIEW_SUPPORT ≥ LMP_CAL` | 構造（`G_rand ≥ 0`） | — |
| m=1 的 120 個時間點（[0,60)∪[660,720)）：`S11 = S01 = LMP_CAL`；m=2 的 120 個時間點：MEAN = MEDIAN | 構造 | 全域 benign 對比 `S11−LMP_CAL` 有 1/6 的點依構造為 0 |
| `P_CAL` vs `P_RAW` | 近乎（phase 分層的單調轉換後做視角平均） | AP 差 +0.0062 [−0.0236, +0.0338] |

### 3.3 A8 優先序是否「遮蔽」`SIMPLE_REDUCER_SUBSUMED`

判定重放（腳本 `decision_replay`）：

| 謂詞 | 值 |
|---|---|
| `scale_explains`（`S10−S00` mean>0 且 CI 下界>0，且 `S11−S10` CI 下界 ≤0） | **True** |
| `view_explains`（`S11−S01` CI 下界 = +0.0101 > 0） | False |
| reducer 謂詞（`mean(S11) − mean(best reducer) ≤ 0.01`；實際 −0.1458） | **True** |
| A8 順序（runner L1921–1933） | `SCALE_ONLY_EXPLAINS_GAIN`（= 存檔） |
| 基礎協議 §6 順序（reducer 先於 scale） | `SIMPLE_REDUCER_SUBSUMED` |

- **協議上正確：** A1 在指標前（伺服器端可驗證）變更優先序，A8 只是把它形式化；runner 忠實實作 A8。
- **科學上會被過度解讀：** 只要 MEAN 是最佳 reducer 且 `S10` 顯著優於 `S00`，`SIMPLE_REDUCER_SUBSUMED` 在 A8 下就**結構上不可達**，因為 `S11−S10` 與 `S11−MEAN` 是同一數。標籤中「scale-only」的真正內容是**輸入訊號**：每視角、經校準的「P 相對於 M/L 的正超量」`E`。對 `E` 做的聚合只是平凡的平均；這不是一個新的 scale 機制。
- 另外兩點使標籤更窄：
  - `S00`（`LMP_CAL`）本身是一個被校準拉低的基線：`LMP_CAL − LMP_RAW = −0.0585 [−0.0930, −0.0262]`。「`S10−S00 = +0.2074`」相對原始 ViT4TS LMP 路徑只剩 `S10 − LMP_RAW = +0.1489 [+0.1020, +0.1974]`。
  - `S10` 仍低於既有 P-only：`S10 − P_CAL = −0.0592 [−0.1249, −0.0003]`（post-hoc，CI 上界貼近 0）。
- **建議雙標註：** `SCALE_ONLY_EXPLAINS_GAIN`（A8，存檔不變）＋`S10_MEAN_REDUCER_EQUIVALENT`，並註明「在基礎 §6 順序下，同一數據會被標為 `SIMPLE_REDUCER_SUBSUMED`」。

---

## 4. 審計線 3 — factorial／交互是否成立

### 4.1 代數

對 m 個視角、`E_v ≥ 0`、`τ = τ_E > 0`，令 `P = m(m−1)/2`：

- `C = P⁻¹ Σ_{v<w} 1[E_v>τ ∧ E_w>τ]`（`S01` 的計數支持，runner L1497–1503）；
- `G = P⁻¹ Σ_{v<w} √(E_v E_w)·1[E_v>τ ∧ E_w>τ]`（`S11`，L556–567）；
- `A = m⁻¹ Σ_v E_v`（`S10`，L1496）。

由 AM–GM 與門控，`G ≤ P⁻¹ Σ_{v<w} (E_v+E_w)/2 = A`（每個 `E_v` 恰在 m−1 個 pair 中出現）。每個受支持的 pair 有 `√(E_vE_w) > τ`，故 `G ≥ τ·C`。因此 `τ ≥ 1` 時 `0 ≤ C ≤ G ≤ A`，即

`S00 = B ≤ S01 = B+C ≤ S11 = B+G ≤ S10 = B+A`（逐點）。

本輪 `τ_E = 1.666`；在 250,560 個 gate-cal＋test 時間點上三個不等式的違反數均為 0。

### 4.2 為何不能解讀為交互

`Δ = AP(S11) − AP(S10) − AP(S01) + AP(S00)` 要成為 scale × view 交互，`S11` 必須是「scale 因子開＋view 因子開」，並由 `S10` 與 `S01` 的同一運算組合而成。實際上：

- `S11 = S10 − (A − G)`：它不是在 `S10` 上「加上」支持，而是**從 `S10` 拿掉**未受支持（單視角或低於 τ）以及異質（AM–GM 缺口）的超量。
- `S11 = S01 + (G − C)`：它不是在 `S01` 上加上同一個 scale 增量 `A`，而是把計數換成量值。
- `C` 是 [0,1] 的計數，`A`/`G` 是 −log p 單位的量值；`S01` 的 AP 效果取決於 `C` 相對 `B` 的尺度，與「view 因子」無關。
- A4 已明言此對比只是「固定構造下的操作性歸因檢查」；runner 也以 `factorial_interaction_operational_attribution` 命名。協議本身是誠實的；風險在於「factorial」一詞被讀成交互。

### 4.3 最窄可辯護的解讀

`Δ = [AP(S11) − AP(S10)] − [AP(S01) − AP(S00)] = (−0.1458) − (+0.0286) = −0.1744 [−0.2338, −0.1174]`：

> 在本合成 fixture 中，把經校準的細尺度超量限制在「至少兩個視角同時超過 τ_E」的 pair 上（A→G），會丟失 `S10` 所用、具排序價值的超量；而計數型支持 `C` 只帶來小幅增益。這兩個不同定義的增量之差為負，但它**不**識別 scale 與 view 之間的交互，也不說明兩者是否獨立。

post-hoc 分解（腳本 `posthoc_A_to_G_decomposition`）：spike4 事件點 `A = 0.932`、`G = 0.078`，84.2% 的事件時間點少於兩個視角超過 τ_E，A−G 有 99.6% 來自未受支持的超量。reversal8 事件點 `A = 0.922`、`G = 0.335`，75.0% 少於兩個視角超過 τ_E。也就是說，`G` 的損失主要不是 AM–GM 異質性，而是**大多數事件時間點根本沒有兩個視角同時超量**。這與先前「交集型聚合輸給平均」的證據一致：AUDIT77_B §5.1「phase-intersection MIN vs MEAN (P, 4 views)」VUS TARGET −0.022 [−0.032, −0.010]（A2、GUARD9 與 AP 欄亦皆為負）；E-READ §3「Overlap min instead of mean」HOLD VUS-PR GUARD −0.052 [−0.068, −0.038]（TARGET +0.004，CI 跨 0）。

---

## 5. 審計線 4 — 前處理機制混淆

### 5.1 機制

pinned `preprocess_time_series`：`ts_detrended = scipy.signal.detrend(ts)`（整條序列 OLS 線性去趨勢），再以整條序列的 min/max 做 min–max 正規化。runner L342–344 對每個條件序列（含注入事件後）獨立呼叫它（協議 §2、§5 明文如此）。所以：

- 任何 `Σδ ≠ 0` 或 `Σ t·δ ≠ 0` 的注入都會改變 OLS 截距或斜率，從而改變**全部 720 點**的去趨勢值；
- 若注入使去趨勢後的 max（或 min）改變，全部 720 點會被等比壓縮；
- 渲染 y 範圍為 (0,1)，影像 240 px 高、無邊距（pinned `draw_image.py`），正規化值 1/240 ≈ 1 px。

`spike*`、`medium16`、`long64` 是正向加性注入（會影響 OLS 並可能抬高 max）。`reversal8` 是片段時間反轉（`values[356:364] = mean + (segment − mean)[::-1]`，L1056–1059）：值的集合不變，只透過 `Σ t·δ` 輕微改變斜率。

### 5.2 量化（只用已提交分數＋重生成序列；未 encode）

| 條件 | 全域範圍比（中位；最小–最大） | 非事件點最大位移中位 (px) | 非事件點位移中位 (px) | 非事件點 ≥1 px 的比例（中位） | 不含事件視角 / 含事件視角的平均 |Δscore|：P / L / LMP |
|---|---|---|---|---|---|
| spike1 | 2.164；1.266–2.715 | 129.1 | 62.1 | 0.996 | 0.844 / 1.011 / 0.956 |
| **spike4** | **1.477；1.000–2.039** | **77.5** | **36.4** | **0.992** | **0.879 / 0.999 / 1.012** |
| **reversal8** | **1.000；1.000–1.001** | **0.008** | **0.003** | **0.000** | **0.073 / 0.051 / 0.055** |
| medium16 | 1.079；1.000–1.662 | 17.5 | 9.1 | 0.927 | 0.722 / 0.942 / 0.864 |
| long64 | 1.020；0.932–1.341 | 8.9 | 4.8 | 0.935 | 0.696 / 0.808 / 0.760 |

- 「不含事件的視角」的影像只依賴該視窗的原始值與全域正規化參數，且 memory bank 固定；因此這些視角的任何分數變化**依構造**都來自全域正規化回饋。spike4 下，它們的變化量與含事件視角幾乎相同。
- 跨來源一致性：逐 seed 的 |log 範圍比|（由重生成序列計算）與不含事件視角的 |ΔP|（由已編碼分數計算）的 Spearman ρ：spike1 0.622、spike4 0.535、reversal8 0.641、medium16 0.737、long64 0.890。manifest 未存序列數值雜湊，所以重生成序列無法逐位元驗證（U4）；這個相關性是間接佐證。
- rank 上限飽和：`z` 上限為 `log(2431) = 7.796`。spike1 條件下，**整條序列** 12.3% 的 M 與 26.7% 的 L 觀測值落在上限（常態序列 ≤ 0.15%）。
- 尺度回應（post-hoc）：spike4 序列的**非事件**主域點，平均 `max(z_M, z_L)` 為 2.28（常態 1.26），背景超量 `A` 由 0.338 降到 0.069。全域壓縮抬高了粗尺度分數、壓低了背景超量，使 `E` 在 spike4 上更像事件標記。`S10` 在 spike4 上 `+0.2891 [+0.1990, +0.3794]` 的增益因此部分來自全域回饋，而不是純局部形態反應。

### 5.3 對結論的影響

- 主要估計量「local-detail macro AP」= 50% spike4（以全域渲染擾動為主）＋50% reversal8（局部）。對 spike4 而言，「local detail response」這個機制標籤**未被識別**。
- post-hoc 分家族（腳本 `posthoc_family_contrasts`；未校正多重比較、n=30）：

| 對比 | spike4 | reversal8 |
|---|---|---|
| `S10 − S00` | +0.2891 [+0.1990, +0.3794] | +0.1257 [+0.0641, +0.1852] |
| `S11 − S10` | **−0.2754 [−0.3648, −0.1878]** | **−0.0162 [−0.0684, +0.0264]** |
| `S11 − random` | +0.0139 [−0.0114, +0.0443] | +0.1118 [+0.0542, +0.1694] |
| `S01 − S00` | +0.0032 [−0.0153, +0.0266] | +0.0540 [+0.0174, +0.1039] |
| `S10 − P_CAL` | −0.0682 [−0.1778, +0.0335] | −0.0501 [−0.1006, −0.0092] |
| `S11 − P_CAL` | −0.3436 [−0.4482, −0.2392] | −0.0663 [−0.1418, −0.0029] |
| `E_ONLY − P_CAL` | −0.1781 [−0.2716, −0.0908] | +0.0501 [+0.0059, +0.1014] |

  聚合「scale-only 解釋增益」主要由 spike4 驅動；在局部的 reversal8 上，`S11` 與 `S10` 無法區分，視角支持相對 random 有訊號，但 `S11` 仍低於 P-only。
- **這不推翻 pinned 結果。** pinned ViT4TS 確實以這種方式正規化，結果如實描述了它在這些合成事件上的行為；需要修正的是機制命名與家族組成的解讀。

### 5.4 建議的診斷性反事實（僅供未來協議；本輪未執行，需授權）

不覆寫 primary pinned 結果，另立 diagnostic-only 臂：

1. **2×2 正規化分解**：數值 {base, event} × 正規化參數 {取自 base, 取自 event}。
   - (event, event 參數) = 現行 pinned；(base, base 參數) = 現行 normal；
   - **GLOBAL_ONLY** = (base, event 參數)：無事件的常態波形，以事件序列的 detrend 線與 min/max 渲染。它對事件遮罩的任何 AP 都是非局部的。
   - **LOCAL_ONLY** = (event, base 參數)：以 base 的 detrend/min–max 渲染事件序列。超出 [0,1] 的值會被 ylim (0,1) 截斷，因此必須（a）使用不改變去趨勢後範圍的事件振幅（range-preserving），或（b）對 support／rank-fit／gate-cal／test 一律採用固定的擴大 y 範圍（這是 renderer 變更，需自己的 parity 臂）。
2. 報告 LOCAL_ONLY 增量、GLOBAL_ONLY 增量、兩者和與 pinned 的差，並把逐 seed 範圍比作為共變量。
3. 額外加入 range-preserving 的 spike 變體，使 pinned 與 LOCAL_ONLY 只差去趨勢的微小變化。
4. 成本估算：依 Round 5 的 4.25 s/series，30 bases × 3 新臂 × 3 家族 ≈ 270 series ≈ 19 分鐘 CPU encode（另需 parity）。

---

## 6. 審計線 5 — phase／view 可識別性

### 6.1 `S11_PHASE_SLOT_PERM`

L1505 為 `a2_pairwise_supported(list(reversed(e_values)), tau_e)`。`G` 對所有無序 pair 求和，是 `{E_v}` 多重集合的對稱函數；phase slot 不是任何臂的輸入。因此此臂依構造不變，只能做對稱性／實作診斷，不可能是破壞性的 phase 對齊檢定。存檔最大差 1.33e-15（test）；本審計重放 1.78e-15（含 gate-cal；差異來自 `a2_pairwise_supported` 使用 Python 內建 `sum()`，其浮點加法在 Python ≥3.12 改為補償加法，本重放為 Python 3.11）。基礎協議、memo 與 review 都已正確聲明這一點。**已驗證，無缺陷。**

### 6.2 random donor null 摧毀與保留了什麼

donor 在 exact ordered signature `(coverage, [(v mod 4, (t−60v) mod 16), …])` 分層內做 derangement（L588–640）。由幾何可知，signature 由 `t mod 16` 與覆蓋視角集合決定，因此主域 donor 只會落在：

- `|offset| ∈ {16, 32, 48}`：同一 60-block、**共享全部 4 個視窗**（主域 target×seed 的 6,704/10,800 = 62.1%）；或
- `|offset| ∈ {192, …, 288}`：共享 0 個視窗（4,096/10,800 = 37.9%）。

事件區 [356,364) × 30 seeds = 240 筆：offset 分布 −48:44、−32:41、−16:35、+16:41、+32:42、+48:37；**240/240 共享全部 4 個視窗；0 個 donor 落在 reversal8 區間內**。A6 donor map 在每個 base seed 的 11 個條件間完全相同（已驗證）。

- **摧毀：** 同一時間點跨視角超量的共位關係。對事件點而言，等於把每個 pair 的夥伴換成同一組影像中 16–48 樣本外的非事件背景。
- **保留：** coverage 數、各序位的 (phase slot, local patch phase)、target 自身的 `E` 值（每個 cross term 都用 target 的 `E_v`）、事件點所屬的四張輸入影像、條件盛行率。
- **因此** `S11 − random = +0.0629` 檢驗的是「支持是否與事件在同一時間點共位」，即同影像內的**時間定位 null**。它不檢驗視角獨立性，也不檢驗 phase 特定的對應。這個效果集中在 reversal8（+0.1118），spike4 不顯著（+0.0139）。

### 6.3 t=360 幾何與實際測到的 phase 類別

| view | start | local col | local mod 16 | P-patch col | phase slot (v mod 4) | start mod 16 |
|---|---|---|---|---|---|---|
| 3 | 180 | 180 | 4 | 11 | 3 | 4 |
| 4 | 240 | 120 | 8 | 7 | 0 | 0 |
| 5 | 300 | 60 | 12 | 3 | 1 | 12 |
| 6 | 360 | 0 | 0 | 0 | 2 | 8 |

- 因 `STEP = 60 ≡ 12 (mod 16)`，任何四視角時間點的四個 local patch phase 恆為陪集 `{r, r+4, r+8, r+12}`，`r = t mod 4`。主域只有 **4 個無序 phase 類別**，以及 **64 個 exact ordered signature**。
- 事件中心 360 → `r = 0`：只測到 **4 類中的 1 類、64 個 signature 中的 1 個**。spike1 只有這一類；spike4（4 個 signature）、reversal8（8）、medium16（16）、long64（32）雖然跨越全部 4 個 `r`，但都在同一固定位置。因此 phase 類別、事件形狀與視窗邊界位置三者混淆。
- 邊界：view 6 的事件從 local col 0（影像左緣、P-patch 0）開始；spike4/reversal8 的 356–359 點在 view 2 的 col 236–239（影像右緣）。
- benign `phase_plus8` 位移 8 ≡ 0 (mod 4)：**不會改變任何波形特徵的 `r` 類別**，只在同一陪集內輪換 local phase。Round 5 沒有任何條件把事件或波形特徵移到另一個陪集。

### 6.4 未來若要宣稱 renderer-phase 穩健性所需的 offset sweep

1. 同一批 base seeds 上，事件中心 `c ∈ {c₀, …, c₀+15}`（16 個連續位移）：涵蓋每個覆蓋視角的全部 16 個 local patch phase，以及全部 4 個 `r` 類別（各 4 次）。
2. 若 phase-slot 指派是主張的一部分，需在 4 個不同 60-block（第一視角 phase slot 不同）各重複一次；也可直接涵蓋 [180,540) 內全部 64 個 exact signature。
3. 事件足跡距每個覆蓋視窗邊緣 ≥ 8 樣本，或把邊緣位置設為明確的分層。
4. 分析：逐位移配對對比，加上預登記的位置不變性等價邊界（各 `r` 類別間 max−min ≤ margin）。
5. benign 位移另加 +1、+2、+3 樣本（跨陪集），不能只用 +8。
6. **跨陪集 donor 對照**：同 coverage、不同 `r`、相同 |offset| 的 donor，與同 signature donor 比較，才能把 phase 特定對應與時間定位分開。

---

## 7. 審計線 6 — 統計

### 7.1 重算結果（與存檔最大絕對差 = 0）

| 對比 | 平均 Δ AP | 95% CI（generator 分層） | 非分層 cluster bootstrap CI | 20 組替代 seed 的 CI 下界範圍 |
|---|---|---|---|---|
| `S11 − LMP_RAW` | +0.0031 | [−0.0280, +0.0368] | [−0.0342, +0.0438] | −0.0286 … −0.0273 |
| `S11 − P_RAW` | −0.1988 | [−0.2600, −0.1382] | [−0.2605, −0.1384] | — |
| `S11 − P_CAL` | −0.2050 | [−0.2693, −0.1412] | [−0.2714, −0.1391] | −0.2711 … −0.2672 |
| `S11 − S00` | +0.0616 | [+0.0312, +0.0915] | [+0.0223, +0.1073] | +0.0302 … +0.0323 |
| `S10 − S00` | +0.2074 | [+0.1530, +0.2621] | [+0.1452, +0.2740] | +0.1521 … +0.1547 |
| `S01 − S00` | +0.0286 | [+0.0084, +0.0555] | [+0.0068, +0.0583] | +0.0080 … +0.0087 |
| `S11 − S10`（= `S11 −` best reducer） | −0.1458 | [−0.2024, −0.0920] | [−0.2016, −0.0922] | −0.2031 … −0.2006 |
| `S11 − S01` | +0.0330 | [+0.0101, +0.0583] | [+0.0057, +0.0674] | +0.0095 … +0.0107 |
| `S11 − random` | +0.0629 | [+0.0316, +0.0936] | [+0.0226, +0.1095] | +0.0307 … +0.0327 |
| 操作性 factorial 對比 | −0.1744 | [−0.2338, −0.1174] | — | — |
| medium16 AP（vs `LMP_CAL`） | +0.0114 | [−0.0410, +0.0650] | — | — |
| medium16 recall | +0.0000 | [−0.0063, +0.0063] | — | — |
| long64 AP | −0.0080 | [−0.0206, −0.0005] | — | — |
| long64 recall | +0.0031 | [+0.0000, +0.0094] | — | — |

`S11 − S10`：30 個 seed 中 5 正、25 負。判定相關對比的 CI 符號在非分層 bootstrap 與替代 seed 下都不變；分層 CI 下界的 Monte Carlo 波動 ≤ 0.0039。

### 7.2 bootstrap 單位與分層

- cluster = test base seed（30 個），每個 seed 的 11 個條件留在同一 cluster；分層 = generator（10/10/10）；同一組 10,000×30 索引矩陣用於所有對比（真正配對）；percentile CI（runner L1778–1792、L1651–1660）。以 seed `202612059002` 與 `GENERATORS` 順序重建索引矩陣，逐位元重現。
- 注意：每層 10 個 cluster 的 percentile bootstrap 可能略為低估涵蓋率。但除了本來就未過門檻的 `S11 − LMP_RAW`，所有判定相關對比都離 0 很遠，結論不受影響。

### 7.3 macro AP 平均順序

協議宣告「先家族等權、再 base seed 等權」。runner 先對每個 seed 取兩家族平均，再對 seed 平均（L1756–1757、L1793）。因設計平衡（每個 seed 兩家族都有），兩種順序相同（最大差 1.1e-16）；generator 也是 10/10/10 等權。**無加權差異。**

### 7.4 benign CI 附錄

- 本審計獨立重算全域 benign FAR／episode 配對 CI，與附錄一致；點估計與 `round5_result.json` 差 0。
- **附錄不改變凍結判定：** ①`round5_result.json`／metrics 未被修改（§2.3）；②benign gate 依 runner L1893–1894 只用點估計；③A8 順序在檢查 benign gate 之前就因 `scale_explains` 回傳（L1926–1927）。benign gate 只會影響 PASS 與 NO_GO 之間的分界。
- 全域對比 `S11 − LMP_CAL` 中有 120/720 個 m=1 點依構造為 0（§3.2），會稀釋差異。

| benign 條件 | ΔFAR（全域） | Δepisodes / series |
|---|---|---|
| normal | −0.0009 [−0.0048, +0.0029] | +0.100 [−0.233, +0.467] |
| phase_plus8 | −0.0031 [−0.0083, +0.0013] | +0.267 [−0.200, **+0.667**] |
| period_drift_plus3pct | −0.0019 [−0.0033, −0.0005] | +0.067 [−0.133, +0.233] |
| linewidth2 | −0.0025 [−0.0044, −0.0008] | −0.100 [−0.333, +0.067] |
| expanded_y | +0.0019 [+0.0007, +0.0032] | +0.200 [+0.067, +0.333] |

### 7.5 校準偏移（gate-cal q99 vs held-out ≈4.3%）

| 臂 | test-normal FAR：全域 | 主域 [180,540) | 邊緣（m=1–3） | 主域分產生器 test（AR2 / chirp / regime） | 主域分產生器 gate-cal（AR2 / chirp / regime） |
|---|---|---|---|---|---|
| `S11` | 0.0431 | 0.0239 | 0.0623 | 0.0064 / 0.0044 / 0.0608 | 0 / 0 / 0.0301 |
| `LMP_CAL` | 0.0440 | 0.0244 | 0.0637 | 0.0075 / 0 / 0.0656 | 0 / 0 / 0.0301 |
| `P_CAL` | 0.0361 | 0.0169 | 0.0553 | 0 / 0.0047 / 0.0461 | 0 / 0 / 0.0301 |

- **1% → 4.31% 主要由兩個來源造成：** ①**域不匹配**：門檻只在 gate-cal 主域擬合（L1679–1687），卻用於全域 benign FAR，而邊緣點（覆蓋 1–3 個視角）的 FAR 達 6.2%；②**產生器異質性**：gate-cal 的 1% 超越**全部**來自 regime-switch（3.01%，AR2/chirp 為 0%），所以 q99 實際上是 regime-switch 的門檻。test 主域 FAR 為 2.39%，30 條中 22 條為 0、最高一條 43.6%。備忘錄與 Issue 留言把「全域 4.31%」對比「主域 1.00%」，屬跨域比較；同域比較應為 2.39% vs 1.00%。
- **影響範圍：**
  - 閾值無關的 primary AP 不受 q99 影響；
  - 受影響的是所有**閾值化**量：event recall／IoU、FAR、episodes、medium/long recall 守門、benign gate；
  - 但 primary AP **並非完全與校準無關**：`*_CAL` 臂依賴 rank 表（同層內單調，透過跨視角平均影響排序）；`S01`/`S11`/`SUPPORT_ONLY`/random **在分數內部**含有硬門檻 `τ_E`（gate-cal q95）。`τ_E` 的整體轉移良好（gate-cal 5.00% → test-normal 5.16% 超越），分產生器則為 AR2 1.03%→0.38%、chirp 5.42%→5.00%、regime 8.55%→10.08%。候選在 regime-switch 上較大的 `S11−S00`（+0.1793）與它在該產生器上較高的 `τ_E` 超越率同向，詮釋時應一併考慮。

---

## 8. 審計線 7 — 基線解讀與下一個未解機制

### 8.1 為何 `P_RAW`/`P_CAL` 強於 `S10`/`S11`

1. **構造上：** `S10 = mean_v[z_LMP + max(0, z_P − max(z_M, z_L))]`。當 `z_P` 不高於粗尺度時，`S10` 退化為 `LMP_CAL`，完全不含 P 資訊；當 `z_P` 較高時，P 只以「相對粗尺度的差」進入，而且疊在仍攜帶 M/L 反應的 LMP 通道上。`P_CAL` 則直接使用 `z_P`。
2. **基底被校準拉低：** `LMP_CAL − LMP_RAW = −0.0585`。
3. **全域回饋：** spike4 下粗尺度在整條序列被抬高（§5.2），融合 LMP 通道變得更雜，`P_CAL` 不受這部分影響。
4. **門控：** `S11` 再拿掉事件點大部分超量（spike4 上 `A` 0.932 → `G` 0.078）。
5. **局部家族的線索（post-hoc）：** reversal8 上唯一高於 `P_CAL` 的臂是**不含 LMP 通道**的 `E_ONLY`（+0.0501 [+0.0059, +0.1014]）；加上 LMP 通道（`S10`）後反而低於 `P_CAL`（−0.0501）。此為單一家族、n=30、未校正多重比較的事後觀察，只能產生假設。

### 8.2 與先前證據交叉檢核（避免只是重新發現 P-only）

- **已知事實（非 Round 5 新發現）：** P-only 有利於點／短事件、不利於長或脈絡事件（E-LAYER Stage A 記錄：Yahoo A3 PONLY VUS-PR 0.495 vs A0 0.440，NABDEV 0.270 vs 0.336；Paper11-Scale NAB5 亦為負，見下）。Paper11-Scale：`SP = P_ONLY − FULL` 在 equal-11 VUS 上為 −0.0119 [−0.0225, −0.0013]，NAB5 −0.0525；**因找不到固定且 label-free 的機制，不提出 adaptive fusion**（Reviewer round 14：`ADAPTIVE_FUSION_NO_GO`、`TWO_SCALE_FOLLOWUP_NOT_RECOMMENDED`）。E-READ（HOLD VUS-PR）：候選的 scale P→LMP reversion 貢獻 +0.0913 [0.071, 0.116]（TARGET），「Patch scale only」TARGET +0.070／GUARD −0.023。E-CAUSE：scale readout +0.028（可忽略），點事件主因是 patch 時間跨度（+0.450）。AUDIT77_B 與 E-READ：交集型聚合（MIN）輸給 MEAN。Issue #79 red-team：oracle envelope 不是 router 上限，router 評估需 miss-pool 與 −INC placebo。
- **Round 5 新增、且有範圍限制的內容（合成）：** ①經校準的 pre-stitch「P 相對粗尺度超量」`E` 帶有事件定位訊號，其未門控平均（`S10`）能從 LMP 基底收回部分但非全部 P-only 表現；②跨視角 co-exceedance 門控會移除大部分此訊號（與既有 MIN-vs-MEAN 證據一致）；③對改變範圍的事件，粗／細尺度對比有一部分是全域正規化回饋造成的。
- **結論：** Round 5 **不足以**單獨支持以「選擇性 P-scale 使用／routing」為中心重開方法線。這個方向已在 Paper11-Scale 以「無 label-free routing 訊號」結案，Round 5 也沒有提供這種訊號；而且 `S10` 在聚合上仍不優於 `P_CAL`。

### 8.3 下一個方法必須先解決的未解機制（不提出方法）

> **是否存在一個 label-free、逐時間點的判準，能指出「細尺度（P）證據比融合 LMP 證據更可靠」的時刻，而且它：**
> （a）在配對比較下優於 P-only 本身（`P_CAL`/`P_RAW`），而不只是優於被校準拉低的 `S00`；
> （b）通過正規化反事實（§5.4），即不是由整條序列 detrend／min–max 回饋所誘發；
> （c）不犧牲長／脈絡事件（P-only 在 NAB 上的既知損失）；
> （d）與 Paper11-Scale 已搜尋過的 routing 訊號不同，並以 Issue #79 的 router 評估規範（miss-pool、−INC placebo）檢驗；
> （e）相對於 patch 時間跨度這個已知主因（E-CAUSE）具有互補性，而非二階效果。

任何後續工作都應先做「訊號存在性」的最小檢驗（例如在 LOCAL_ONLY 正規化下，於純局部事件與位置 sweep 上比較 `E_ONLY` 與 `P_CAL`），而不是先設計 gate。是否進行，由 Reviewer/Owner 決定。

---

## 9. 已驗證主張、過度陳述與未解問題

### 9.1 已驗證

| # | 主張（來源） | 審計結果 |
|---|---|---|
| V1 | 存檔判定 `SCALE_ONLY_EXPLAINS_GAIN` 遵循 A8（result、memo、review） | ✓ 謂詞與標籤重放一致 |
| V2 | 所有主要對比與 CI（result、memo、Issue 留言） | ✓ 最大差 0；從 raw 陣列獨立重建亦一致 |
| V3 | Phase 0 parity：官方 P/LMP 重建誤差 0、per-view 投影 ≤ 2.68e-7、stitched LMP 3.21e-8 | ✓（attempt 2 JSON） |
| V4 | runner 在 sealed 後未改：`0955f428…` | ✓（attempt 1/2、encode manifest、檔案 hash 一致；runner 只在 `806f6d3` 新增一次） |
| V5 | 366 個 raw 檔、`9×240×4`、全有限；主域無 donor 缺失；donor map 跨條件配對 | ✓ |
| V6 | phase-slot 置換只是對稱性診斷 | ✓ 構造上不變 |
| V7 | `series_manifest.json` 緊湊化後語意雜湊與 encode manifest 一致 | ✓ |
| V8 | benign CI 附錄重現、不改判定 | ✓ |
| V9 | 停止候選、不進入 Phase 4、`METHOD_CANDIDATE_READY: none` | ✓ 仍正確 |

### 9.2 過度陳述或易被誤讀

| # | 位置 | 問題 | 建議措辭 |
|---|---|---|---|
| O1 | memo「`REDUCER_MEAN` exactly matches `S10`; the candidate is 0.1458 AP below that simple control」；review 同 | 把構造恆等式寫成觀察，並把 `S11−S10` 當成另一個獨立的 reducer 發現 | 「`S10` 與 `REDUCER_MEAN` 依構造相同；『候選 vs 最佳 reducer』與『`S11−S10`』是同一檢定」 |
| O2 | memo 表格「`S10−S00` … Scale-excess constituent improves over base」 | 基底被校準拉低；相對原始 LMP 只有 +0.1489，且 `S10` 未優於 `P_CAL` | 補上 `S10−LMP_RAW`、`S10−P_CAL` |
| O3 | 「Operational factorial contrast」 | 「factorial」引向交互解讀；四臂逐點巢套 | 「兩個非匹配增量之差；不識別交互」 |
| O4 | 「local-detail family」命名 | spike4 在 pinned 前處理下以全域渲染擾動為主 | 「spike4＋reversal8 家族（spike4 含全域正規化回饋）」 |
| O5 | Issue 留言「View information still has a limited signal」 | 集中在 reversal8；random null 是同影像時間定位 null，不是視角獨立或 phase 證據 | 「同一時間點共位的支持在 reversal8 上有訊號；未檢驗視角獨立與 phase 對應」 |
| O6 | memo／Issue「full-domain held-out normal FAR 4.31% … versus 1.00% on gate calibration」 | 跨域比較 | 「同域（主域）2.39% vs 1.00%；邊緣 6.2%；q99 由 regime-switch 決定」 |
| O7 | 「threshold-free primary AP」（暗示不受校準影響） | `S11`/`S01` 的分數內含 `τ_E` 硬門檻 | 「不受 q99 影響，但受 `τ_E` 與 rank 表影響」 |

### 9.3 未解

| # | 問題 | 嚴重度 |
|---|---|---|
| U1 | A4–A8 與 runner 的封存時序只有自我申報證據（events feed 未見推送） | 低（A1/A2 已有伺服器端證據；其餘只是收緊或澄清） |
| U2 | reversal8 上的視角支持訊號能否撐過跨陪集 donor 與位置 sweep | 待未來協議 |
| U3 | `S10` 在 spike4 上的增益能否撐過正規化反事實 | 待未來協議 |
| U4 | 重生成序列無數值雜湊可比對（只有間接一致性） | 低 |
| U5 | raw `.npz` 未在 encode manifest 中逐檔記錄雜湊（只由 git blob 固定） | 低 |

---

## 10. Reviewer 假設的檢驗結果

| Reviewer 假設 | 結果 |
|---|---|
| `S10 == REDUCER_MEAN` 依構造成立 | **確認**（§3.1：程式碼證明＋348 條序列逐位元相同） |
| A8 標籤協議上有效但可能被過度解讀 | **確認並具體化**（§3.3：基礎 §6 順序會判 `SIMPLE_REDUCER_SUBSUMED`；`S00` 被拉低；`S10 < P_CAL`） |
| phase 特定對齊未被識別 | **確認**（§6：置換依構造不變；donor 是同影像時間定位 null；事件中心只測 4 個陪集中的 1 個；+8 不跨陪集） |
| 注入後獨立 min–max 可能混淆「局部細節」機制 | **確認並量化**；對 spike4／spike1／medium16／long64 成立，對 reversal8 不成立（§5） |
| 停止／不訓練決定仍正確 | **確認**（§8、V9） |

---

## 11. 最終建議與勘誤草案

**判定：`AUDIT_PASS_WITH_QUALIFICATIONS`。建議：保留結果原樣＋新增解釋勘誤；結果判定不需更正。**

理由：數值、實作、時序與判定邏輯都可重現且忠於 A1–A8；沒有任何錯誤會改變 PASS/NO-PASS 或停止決定。需要修正的是解讀層面（O1–O7），以及機制命名的範圍（spike4 全域回饋、phase 未識別）。

以下勘誤草案**尚未寫入任何 sealed 檔案**，待 Reviewer/Owner 決定是否以 append-only 的獨立勘誤檔採用：

> **E-R5-1（解釋勘誤，草案）**
> 1. 存檔判定 `SCALE_ONLY_EXPLAINS_GAIN` 不變，加註 `S10_MEAN_REDUCER_EQUIVALENT`：`S10` 與 `REDUCER_MEAN` 依構造相同。在基礎協議 §6 順序下，同一數據會得到 `SIMPLE_REDUCER_SUBSUMED`；A1 於指標前調整了優先序。
> 2. 「scale-only 增益」指：把經校準的 P 相對粗尺度超量的視角平均加到 `LMP_CAL` 上。它相對原始 LMP 為 +0.1489，且不優於 P-only（`S10 − P_CAL = −0.0592 [−0.1249, −0.0003]`）。
> 3. 「操作性 factorial 對比」不是 scale × view 交互；四臂逐點巢套 `S00 ≤ S01 ≤ S11 ≤ S10`（`τ_E ≥ 1`）。
> 4. primary 家族中的 spike4 在 pinned 前處理下以全域正規化擾動為主；聚合 `S11−S10` 的損失主要來自 spike4。
> 5. `S11 − random` 是同影像內 ±16–48 樣本的時間定位 null；phase 特定對應與視角獨立性均未被檢驗；事件中心只涵蓋 4 個 local-phase 陪集中的 1 個。
> 6. held-out 4.31% FAR 是全域數字；同域（主域）為 2.39%，且 q99 由 regime-switch 產生器決定。

---

## 12. 檔案與程式碼參照

- 協議與修正案：[`ROUND5_PROTOCOL.md`](../experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_PROTOCOL.md)，A1–A8（同目錄 `ROUND5_PROTOCOL_AMENDMENT_A{1..8}.md`）。
- runner [`round5_scale_view_plugin.py`](../experiments/track_b_scale_view_plugin_2026_11_24/round5_scale_view_plugin.py)：preprocess 載入 L271–282、render 前處理 L342–344；`a2_pair_g` L556–558；`a2_pairwise_supported` L561–567；`a2_random_cross_view` L570–580；`ordered_view_signature` L588–590；`random_support_donor_manifest` L593–640；`condition_values` L1037–1068；`fit_rank_tables` L1411–1427；`apply_rank_tables` L1430–1442；`excess_by_view` L1445–1446；`fit_excess_threshold` L1449–1465；`make_series_arms` L1477–1565（A L1496、C L1497–1503、G L1504、phase 置換 L1505、random L1508–1525、arms L1531–1553）；q99 門檻 L1679–1687；bootstrap L1778–1792；guard L1837–1851；gates L1881–1908；判定 L1910–1933。
- 結果：[`round5_result.json`](../experiments/track_b_scale_view_plugin_2026_11_24/round5_result.json)、[`round5_metrics_by_seed.json`](../experiments/track_b_scale_view_plugin_2026_11_24/round5_metrics_by_seed.json)、[`ROUND5_RESULT_MEMO.md`](../experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_RESULT_MEMO.md)、[`ROUND5_BENIGN_GUARD_CI_ADDENDUM.json`](../experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_BENIGN_GUARD_CI_ADDENDUM.json)、[`ROUND5_ADVERSARIAL_REVIEW.md`](ROUND5_ADVERSARIAL_REVIEW.md)。
- 先前證據：[`PAPER11_SCALE_P0_RESULT.md`](../../vlm4ts_o1_temporal_scale/paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md)、[`ECAUSE_REPORT.md`](../../ecause_2026_11_14/ECAUSE_REPORT.md)、[`AUDIT77_B_STATS_CONFOUNDS.md`](../../ecause_2026_11_14/audits/AUDIT77_B_STATS_CONFOUNDS.md)、[`EREAD_RESULT.md`](../../independent_review_2026_11_14/eread/EREAD_RESULT.md)、[`H4_CPU_ATTEMPT2_RESULT.md`](../../vlm4ts_o1_temporal_scale/h4/H4_CPU_ATTEMPT2_RESULT.md)、[`E_LAYER_A_RESULT.md`](../../vlm4ts_o1_temporal_scale/elayer/resultsA/E_LAYER_A_RESULT.md)。
- 本審計輸入檔 SHA-256：`round5_result.json` `1b92ee54…`、`round5_metrics_by_seed.json` `53301ff5…`、`series_manifest.json` `8973e93c…`、`ROUND5_BENIGN_GUARD_CI_ADDENDUM.json` `d97299ab…`（完整值見 recomputed JSON 的 `input_sha256`）。
- pinned 上游：`ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa` `src/preprocessing/preprocess.py`（SHA-256 `ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3`）。

**範圍聲明：** 本審計不授權、也不啟動任何新實驗、新 encode、真實資料使用或訓練。PR #90 保持 Draft；合併與下一輪由 Reviewer/Owner 決定。
