# Round 5 解釋勘誤 E-R5-1（append-only interpretation erratum）

| 項目 | 內容 |
|---|---|
| 狀態 | **已採納。** Reviewer PR #90 review `6035013563`；Issue #89 comment `7127036442`：`AUDIT_PASS_WITH_QUALIFICATIONS` / `ROUND5_STOP_CONFIRMED` |
| 性質 | 只修正科學解讀。**不**重新命名、覆寫或重算任何 sealed 判定與數值 |
| 來源 | 獨立深度審計 [`ROUND5_INDEPENDENT_DEEP_AUDIT.md`](ROUND5_INDEPENDENT_DEEP_AUDIT.md) §11 草案（commit `d089a82`）；數值來自 [`round5_deep_audit/ROUND5_DEEP_AUDIT_RECOMPUTED.json`](round5_deep_audit/ROUND5_DEEP_AUDIT_RECOMPUTED.json) |
| 適用對象（均未修改） | Round 5 sealed 證據，固定於 `d5b33c70e8f29a02c692df4850f7ef0a96abf987`，見 §4 |

閱讀 Round 5 結果備忘錄、對抗審查、README 第五輪小節與 Issue #89 comment `7122752950` 時，請一併套用本勘誤。

---

## 1. 判定標註

- **存檔判定（不變）：** `SCALE_ONLY_EXPLAINS_GAIN`
- **解讀註記（新增）：** `S10_MEAN_REDUCER_EQUIVALENT`
- **輪次狀態：** `ROUND5_STOP_CONFIRMED`；`METHOD_CANDIDATE_READY: none`；Phase 4（CLIP/LoRA/adapter/trainable gate）維持關閉；未授權任何 Round 6 實驗。

---

## 2. 勘誤條目

**E1 — reducer 恆等。** `S10` 與 `REDUCER_MEAN` 依構造相同：runner `make_series_arms` 的 `timestep["A"] = mean(E)`（L1496）與 `REDUCER_MEAN` 迴圈（L1544–1553）以相同順序作用於相同值。348 條 gate-calibration＋test 序列上兩者逐位元相同。本輪最佳 reducer 為 MEAN，所以「候選 − 最佳 reducer」與「`S11 − S10`」是同一檢定（−0.1458 [−0.2024, −0.0920]），不是兩項獨立發現。若照基礎協議 §6 的原順序（reducer 先於 scale），同一數據會得到 `SIMPLE_REDUCER_SUBSUMED`；A1 在任何指標之前改了分類優先序，存檔標籤因此是 `SCALE_ONLY_EXPLAINS_GAIN`。`S10` **不是**獨立、可學習或新穎的 scale 機制。

**E2 — P-only 基線。** `S10` 的增益是相對一個被校準拉低的基底：`LMP_CAL − LMP_RAW = −0.0585 [−0.0930, −0.0262]`。相對原始 ViT4TS 路徑為 `S10 − LMP_RAW = +0.1489 [+0.1020, +0.1974]`，但仍低於既有 P-only：`S10 − P_CAL = −0.0592 [−0.1249, −0.0003]`；候選 `S11 − P_CAL = −0.2050 [−0.2693, −0.1412]`。Round 5 **沒有**證明存在可用的自適應 P/LMP routing 機制，也不能單獨作為重開該方向的依據。

**E3 — 不是 factorial 交互。** 在 `τ_E = 1.666 ≥ 1` 時，四臂逐點巢套：`S00 ≤ S01 ≤ S11 ≤ S10`（250,560 個時間點零違反），且 `S11 = S10 − (A − G)`。操作性對比 −0.1744 [−0.2338, −0.1174] 只說明：這個 co-exceedance 門控（A→G）丟掉了 `S10` 所用、具排序價值的未受支持超量（spike4 事件時間點有 84.2% 少於兩個視角超過 `τ_E`）。它**不是**一般 scale × view 交互的因果結論，也不說明兩個因子是否獨立。

**E4 — 全序列正規化回饋。** pinned 前處理對注入後的整條序列做 detrend＋min–max，因此加性事件會改變全部 720 個正規化點。spike4 的全域範圍比中位數為 1.477，非事件點位移中位數 36.4 px；不含事件的視角，其平均 |Δscore| 為含事件視角的 0.879（P）、0.999（L）、1.012（LMP）倍。聚合 `S11 − S10` 主要來自 spike4（−0.2754 [−0.3648, −0.1878]）；reversal8 為 −0.0162 [−0.0684, +0.0264]（事後分家族、未校正多重比較）。對 spike4 而言，「local-detail」這個機制標籤未被識別。reversal8 是較乾淨的局部形態線索，但仍屬合成、事後的分析。
*範圍補註（審計草案之外新增）：* Round 5 的 memory 是一個固定的外部合成正常支援庫（協議 §2）。上游 ViT4TS 的 M0 memory 取自同一條序列所有視窗的逐位置中位數，因此 query 與 reference 會經歷同一個正規化。上述「分數全面抬升」的大小只適用於 Round 5 的 memory 契約；同一回饋在上游自參照 memory 下會如何表現（例如大幅值事件壓縮其餘片段的可見振幅），**未評估**。

**E5 — phase 對應未被識別。** `S11_PHASE_SLOT_PERM` 只是對稱性檢查：`G` 是 `{E_v}` 的對稱函數，phase slot 不是輸入。random donor 是時間位置錯配對照：事件區的 donor 全部落在 ±16/32/48 樣本、共享同四張視窗影像，且沒有任何 donor 落在 reversal8 區間內。由於 step 60 ≡ 12 (mod 16)，四個覆蓋視角的局部 patch phase 恆為 `{r, r+4, r+8, r+12}`（`r = t mod 4`）；事件中心 t=360 只涵蓋 4 個陪集中的 1 個，benign `phase_plus8` 也不跨陪集。phase 特定對應與視角獨立性均未被檢驗。

**E6 — FAR 評估域。** q99 門檻只在 gate-calibration 主域 `[180,540)` 擬合，該處 FAR 為 1.00%。同域比較應對照 held-out **主域 2.39%**；held-out **全域 4.31%** 與邊緣（覆蓋 1–3 個視角）**6.23%** 應分開報告。gate-calibration 主域的超越全部來自 regime-switch 產生器（3.01%；AR2、chirp 為 0%）。primary AP 不受 q99 操作門檻影響，但校準臂仍受 rank tables 影響，`S01`/`S11`/random 臂的分數內含 `τ_E` 硬門檻。

**E7 — 守門只是點估計篩選。** 配對 95% CI（10,000 次 generator 分層 cluster bootstrap）：

| 守門 | 點估計 | 95% CI | 讀法 |
|---|---|---|---|
| medium16 AP vs `LMP_CAL` | +0.0114 | [−0.0410, +0.0650] | CI 跨越 −0.03 margin，**未**建立非劣性 |
| long64 AP vs `LMP_CAL` | −0.0080 | [−0.0206, −0.0005] | 在點估計 margin 內，但 CI 排除 0（小幅損失） |
| `phase_plus8` episodes / series | +0.267 | [−0.200, +0.667] | CI 跨越 +0.5 margin，無害性未確立 |
| `expanded_y` FAR | +0.0019 | [+0.0007, +0.0032] | 在 +0.01 margin 內，但 CI 排除 0 |

---

## 3. 主張狀態表

| 原主張（出處） | 狀態 | 修正後讀法 |
|---|---|---|
| 判定 `SCALE_ONLY_EXPLAINS_GAIN`（result JSON／memo／README／Issue） | **不變** | 加註 `S10_MEAN_REDUCER_EQUIVALENT`（E1） |
| 「`REDUCER_MEAN` exactly matches `S10`；候選比該簡單對照低 0.1458」（memo、review） | **限縮** | 構造恆等；與 `S11 − S10` 為同一檢定（E1） |
| 「`S10 − S00`：scale-excess 成分優於基底」（memo 表） | **限縮** | 基底被校準拉低；`S10` 未優於 P-only（E2） |
| 「操作性 factorial 對比 −0.1744」（memo、review） | **限縮** | 兩個非匹配增量之差，即 A→G 門控損失；非交互（E3） |
| 「local-detail 主要家族」（protocol、memo） | **限縮** | spike4 含全序列正規化回饋；reversal8 為較乾淨線索（E4） |
| 「view information still has a limited signal」（Issue comment `7122752950`） | **限縮** | 集中於 reversal8；檢驗的是同影像內的時間共位，不是視角獨立或 phase 對應（E5） |
| 「held-out 全域 FAR 4.31%，對照校準 1.00%」（memo、review、Issue） | **限縮** | 同域比較為 2.39% vs 1.00%；全域與邊緣分開報告（E6） |
| 「threshold-free primary AP」（memo） | **限縮** | 不受 q99 影響，但受 `τ_E` 與 rank tables 影響（E6） |
| 「medium/long 與 benign 守門通過」（memo、README） | **不變（點估計）** | CI 限制如 E7 |
| 「停止此候選；不進入 Phase 4；`METHOD_CANDIDATE_READY: none`」 | **不變（經審計強化）** | — |
| 撤回 | **無** | — |

---

## 4. 未修改的 sealed 證據（固定於 `d5b33c70e8f29a02c692df4850f7ef0a96abf987`）

- [ROUND5_PROTOCOL.md](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_PROTOCOL.md) 與 A1–A8（同目錄 `ROUND5_PROTOCOL_AMENDMENT_A{1..8}.md`）
- [round5_scale_view_plugin.py](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/round5_scale_view_plugin.py)（SHA-256 `0955f428c96ff4175cfdc5eb9f66a0b41a8352ffac4efa1c41ccb8600a10a7da`）
- `raw_scores/`、`series_manifest.json`、`encode_manifest.json`、`generator_seed_manifest.json`、`timestamp_mapping_manifest.json`、`rank_calibration_tables.npz`、`calibration_state.json`
- [round5_result.json](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/round5_result.json)（SHA-256 `1b92ee545924931936ef0b565b45c749d85344d9b7f9f329f6b6d84edcfaf9cc`）、[round5_metrics_by_seed.json](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/round5_metrics_by_seed.json)（SHA-256 `53301ff571a0365b2d640688a89b720f7906699fa69a54633d35badb140c4718`）
- [ROUND5_RESULT_MEMO.md](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_RESULT_MEMO.md)、[ROUND5_ADVERSARIAL_REVIEW.md](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/reviews/ROUND5_ADVERSARIAL_REVIEW.md)、[ROUND5_BENIGN_GUARD_CI_ADDENDUM.json](https://github.com/kuo1234/time-series-research-discovery/blob/d5b33c70e8f29a02c692df4850f7ef0a96abf987/research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_BENIGN_GUARD_CI_ADDENDUM.json)

---

## 5. 邊界

- 本勘誤不授權、也不啟動任何新實驗、encode、真實資料使用或訓練。
- 正規化反事實、事件位置／mod-16 sweep、「選擇性 P/LMP routing」三者，都只是**可選的未解問題**，不是已核准的研究主線。若日後獲得授權，Reviewer 建議先做**訊號存在性**檢驗：在移除全域前處理回饋、並掃過事件位置的條件下，看 label-free 的 P-vs-LMP 可靠度訊號是否含有超出 P-only 本身的資訊；不要先設計新的 gate。
- 套用本勘誤後，Round 5 視為收尾完成。PR #90 保持 Draft，不合併；PR #87 未動。
