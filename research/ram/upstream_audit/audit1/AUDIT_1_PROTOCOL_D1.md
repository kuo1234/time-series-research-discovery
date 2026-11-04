# AUDIT-1 協定 d1（封存版）— 官方列讀出 vs ink-patch 可及 row 讀出（單一 operator-level 反事實）

> **狀態：封存。** d0（`AUDIT_1_PROTOCOL_DRAFT.md`，commit ced9e16）保留不改；本檔取代 d0 作為執行依據。
> **授權紀錄（必讀）：** ChatGPT Reviewer 在 Issue #60 的最後正式狀態是 `AUDIT_1_REVISE_BEFORE_SEAL / RUN_NOT_AUTHORIZED`。d1 的獨立複審由 owner 指派的 Claude Sonnet 子代理完成（判定 `GO_AFTER_BLOCKING_FIXES`；檔案 `AUDIT1_D0_INDEPENDENT_REVIEW.md`）。**那不是 Reviewer GO。** 本次執行依據 owner 在對話中的明確指示（「完成後授權你自動執行」），屬於 **owner override**，結果一律標 `OWNER_OVERRIDE_RUN`，Reviewer 可事後否決其解讀。
> A3 是「事前指定但已讀」的資料；所有結論帶 `A3_READ`，屬 hypothesis-generating，不是確認性證據。

## 0. d0 → d1 變更紀錄

| 來源 | d0 | d1 |
|---|---|---|
| Sonnet B1 | placebo = 每欄獨立的隨機連續 row 帶（粗糙度約 5×，與 fg 帶高度重疊，rng 依賴 E 與迭代順序） | placebo = **每個窗口把真實 eligibility 遮罩做一次循環垂直平移**，取與原遮罩重疊最小的平移量 s∈{1..239}（重疊用 FFT 循環相關計算）；平手時以 `SeedSequence([20261104, series_idx, window_idx])` 均勻抽一個；`series_idx` = 145 條序列 key 排序後的序號。每欄 E 完全保留。重疊率、欄間粗糙度逐序列報告 |
| Sonnet B2 | 判定表以「Δ_spec CI 下界 ≤ 0」判 NOT_SPECIFIC；標籤含機制名稱 DILUTION | 新表（§4），Δ_spec 與 Δ_fg 用同一 δ；NOT_SPECIFIC 需正面證據；新增 `C_GAIN_SPECIFICITY_INCONCLUSIVE`；標籤只用 operator 層級名稱 |
| Sonnet B3 | 無機制閘門 | 新增 `TECH_BLOCKED_MECHANISM`（§3.5），在 L0、讀標籤之前判定 |
| Sonnet B4 | 停止與排除語意矛盾 | §3.4 寫死：全域停止 vs 單條排除（上限 10） |
| Sonnet B5 | 無向量化 runner、縫合描述不可行、無 sha 清單 | `audit1_core.py`（向量化 eligibility `S·B·Sᵀ`、向量層級縫合）＋ `audit1_l0.py`／`audit1_l1.py`／`run_audit1.sh`；16 個合成 fixtures（含 Sonnet X1–X3）；§6 列出所有 sha |
| 勘誤 E-a | — | 列讀出 = **每欄最高 ⌈0.25·240⌉ = 60 個 row 的平均**（上游 `aggregate_anomaly_map`），不是 0.25 分位數 |
| non-blocking 1,2,3,4,5,8,9,10,11 | — | 採納（§4、§5、§7）。9：移除 Orion event F1 |
| non-blocking 6,7 | — | **不採納**（擴大範圍）。影像↔token 對應性明寫為假設（§7） |

## 1. 唯一的問題

在**同一張固定的融合分數圖**（M0 median 記憶、FIXED harmonic、(L+M+P)/3、bilinear 240×240）上，只更換每欄的 row 讀出：
- **R_off**（上游）：每欄最高 60 個 row 的平均；
- **R_fg**：只在「ink-patch 可及 row」中取最高 min(60, E) 個的平均。某 pixel row 可及，若且唯若它的雙線性來源 patch（權重 > 0）中至少一個 patch 的 ink 比例 > 0（ink = 1 − 三通道最小值，patch ink 比例 = 16×16 區塊平均；thr = 0 會把反鋸齒灰階算入）。E = 該欄可及 row 數；E = 0 時退回 R_off 並標記；
- **R_pl**：同一 E、同一欄結構，遮罩為 R_fg 遮罩的最小重疊循環平移。

Yahoo A3 的 VUS-PR 是否因此改變（Δ_fg），以及改變是否超過同大小、同形狀但錯位的遮罩（Δ_spec）？

C 層 operator-level 反事實：encoder、token、記憶、距離、融合完全不變。**不可**得出 encoder／attention 原因、未讀資料泛化、新方法改進等結論。

## 2. 資料與輸入（不變，補 sha）

| 項 | 內容 |
|---|---|
| 主要 | Yahoo A3 100 條（已讀；每條 25 窗口） |
| 次要（只描述） | NABDEV 11、NABU 34（無標註事件者 VUS 無定義，排除並計數） |
| Token | kuo `mmd_tokens_w240/<G>/<f>.pt`；sha = 已提交 `mm/mmd/out/token_manifest.json`（本身 sha256 `a55e81f3…86d8`，複本封存於本目錄） |
| 影像 | A3／NABDEV：`$RUN/VLM4TS/results/<ds>/<f>/<f>_line_img.npy`；NABU：`$RUN/e_confirm/VLM4TS/results/…` |
| Parity 參照 | `ec_sets.vit_score_path` 的 `FIXED`（A3：`e_align_20261027/scores/A3_w240`；NABDEV：`…/NAB_w240`；NABU：`e_confirm/out/scores/NABU`） |
| 時間序列值 | `ec_sets.data_dir`（L0 只讀 `value` 欄，用於 T 與 align） |
| 標籤 | 只在 L1 讀取 |

## 3. L0：label-free（CPU only；不載入 CLIP 權重、不 encode、不用 GPU；torch 執行緒固定 8）

1. **P0 封存檢查**：`run_audit1.sh` 比對本目錄 `SHA256SUMS_sealed` 與實際執行檔 sha；不符 → 不執行。claim 檔防止重跑。
2. **P1 token sha**：145 檔逐檔比對 manifest；任何不符 → 全域 `TECH_BLOCKED_DATA`。
3. **P2 重繪逐位元比對（先於所有計算）**：把 `$RUN/VLM4TS/{src,data/raw}` 與 `$RUN/e_confirm/VLM4TS/{src,data/raw}` 複製到 job 目錄，**刪除複本中的 anomalies.csv**，以上游 `preprocess.py --dataset_name D`（明確 `--data_dir`／`--results_base_dir`）重繪 YAHOOA3、artificialWithAnomaly、realAdExchange、realAWSCloudwatch、realTraffic、realTweets；145 個 `_line_img.npy` 與快取逐位元比對。
   - A3 任一條不符 → 全域停止：matplotlib／Pillow ≠ 3.10.7／12.0.0 時 `TECH_BLOCKED_ENV`，否則 `TECH_BLOCKED_PROVENANCE`；
   - NAB 不符 → 該條排除（只影響描述）。
4. **P3 逐序列**：重算 M0 融合圖（與已封存 `mm_score.py` 相同的運算，改在 CPU）；檢查窗口數 = token n = ⌊(T−240)/60⌋+1；非有限值比例 ≤ 1%；`stitch_anomaly_maps(maps,4,0.25)` 對 FIXED 的 max|Δ| ≤ 1e−6；再算 R_off（直接呼叫上游函式，並在啟動時驗證與封存的逐字複本相同）、R_fg、R_pl、R_fg 敏感度（thr 1/255、0.1）；向量層級縫合（必須與上游 `stitch_anomaly_maps` 逐位元相同，否則 assert 停止）；`align_anomaly_vector(v, T, 240, 60, n)`。
5. **排除規則（B4，寫死）**：sha 不符或 A3 重繪不符 = 全域停止；單條序列的窗口數／非有限值／parity 失敗 = 該條 label-free 排除。**A3 的 L0 與 L1 排除合計上限 10**（分母 ≥ 90），超過 → `INSUFFICIENT_DATA`。排除只能由 L0（或 L1 的 VUS 無定義／計算失敗）決定；任何一個讀出 VUS 失敗 → 該序列五個讀出一起排除。所有排除 ID 與原因寫入輸出。
6. **機制閘門（B3，label-free，A3）**：全部需成立，否則 `TECH_BLOCKED_MECHANISM`（不讀標籤即停止）：
   - 影像值域 ⊂ [0, 1]；
   - 序列中位「ink = 0 像素比例」的 A3 中位數 ≥ 0.5（背景是白的）；
   - A3 序列中位 E 的中位數 ≤ 200；
   - 「官方 top-60 row 不全在可及 row 內」的欄比例（A3 平均）≥ 0.10。
   另報告：E = 240 欄比例、E < 60 欄比例、mean|s_fg − s_off|、placebo 重疊率、三種讀出的欄間粗糙度。
7. 輸出：逐序列 npz（s_off、s_fg、s_pl、s_fg_t1、s_fg_t2）＋ `l0_summary.json`；全部 sha 寫入 `l0_manifest.json`。**L0 完成後先把 manifest sha 提交到 repo，才能跑 L1。**

## 4. L1：估計量與判定（只讀已雜湊 L0）

- L1 先驗證 manifest sha 與每個檔案 sha；不符即停止。
- 指標：VUS-PR = TSB-AD `generate_curve(label, score, win, 'opt', 250)[7]`，`win = find_length_rank(value, rank=1)`；標籤同 E-CONFIRM（`gp.labels`，events 以 `json.loads` 解析）。AP 次要。
- Δ_fg = mean[VUS(s_fg) − VUS(s_off)]（主要對比）；Δ_spec = mean[VUS(s_fg) − VUS(s_pl)]（守門對比，intersection-union：「增益且特異」要兩者都成立）；Δ_pl = mean[VUS(s_pl) − VUS(s_off)]（只報告）。
- Bootstrap：序列為單位、配對、三個對比共用索引 `np.random.default_rng(20261104).integers(0, n, (10000, n))`，percentile 95% 雙側 CI；序列依 key 排序。CI 寬度一律報告。
- **δ = 0.01 VUS-PR**：事前固定的慣例（E-CONFIRM A4 增益 +0.0210 與 E-LAYER／E-HYB 非劣界 0.02 的一半），不得事後調整。等價以 95% 雙側 CI 判定（比 TOST 90% 保守）。

| # | 標籤（互斥、窮盡；實作順序見 `audit1_core.decide`） | 條件 |
|---|---|---|
| 0 | `TECH_BLOCKED_MECHANISM` | L0 閘門未過（L1 不會執行） |
| 1 | `C_FG_READOUT_GAIN_SPECIFIC` | Δ_fg ≥ δ、CI(Δ_fg) 下界 > 0，且 Δ_spec ≥ δ、CI(Δ_spec) 下界 > 0 |
| 2 | `C_FG_READOUT_GAIN_NOT_SPECIFIC` | Δ_fg ≥ δ、CI(Δ_fg) 下界 > 0，且〔CI(Δ_spec) ⊂ (−δ, δ)，或 Δ_spec ≤ −δ 且 CI 上界 < 0〕 |
| 3 | `C_GAIN_SPECIFICITY_INCONCLUSIVE` | Δ_fg ≥ δ、CI(Δ_fg) 下界 > 0，其餘 |
| 4 | `C_FG_READOUT_HARM` | Δ_fg ≤ −δ 且 CI(Δ_fg) 上界 < 0 |
| 5 | `C_NO_MATERIAL_EFFECT` | CI(Δ_fg) ⊂ (−δ, δ)（閘門已過） |
| 6 | `C_INCONCLUSIVE` | 其他 |
| — | `INSUFFICIENT_DATA` | A3 分母 < 90 |

NABDEV／NABU：同一估計量，`DESCRIPTIVE_ONLY`。敏感度（thr 1/255、0.1）與 AP 只描述。

**精度可行性（事前寫明）**：n = 100 時 CI 半寬 < 0.01 需 SD(Δ) ≲ 0.051。已提交的相近配對差（E-CONFIRM A3：PONLY−FIXED SD 0.043；ORIG−FIXED SD 0.081）顯示 `C_NO_MATERIAL_EFFECT` 可達但不保證；若 SD 接近 0.08，小效果只能落入 `C_INCONCLUSIVE`。

## 5. 停止規則

| 代碼 | 條件 | 範圍 |
|---|---|---|
| `TECH_BLOCKED_DATA` | token sha 不符 | 全域 |
| `TECH_BLOCKED_ENV` | A3 重繪不符且 matplotlib／Pillow 版本非釘選 | 全域 |
| `TECH_BLOCKED_PROVENANCE` | A3 重繪不符且版本相符 | 全域 |
| `TECH_BLOCKED_MECHANISM` | §3.6 閘門未過 | 全域（不讀標籤） |
| `INSUFFICIENT_DATA` | A3 排除合計 > 10 | 全域 |
| 單條排除 | 窗口數、非有限值 > 1%、parity > 1e−6、NAB 重繪不符、VUS 無定義／失敗 | 單條 |

不重試、不換資料、不改規則。上限：CPU only、單一 job、wall ≤ 60 分、RSS ≤ 16 GB。

## 6. 封存清單

- 程式：`audit1_core.py`、`audit1_l0.py`、`audit1_l1.py`、`run_audit1.sh`；fixtures `test_audit1_core.py`（16/16，於 kuo 執行環境，輸出 `test_audit1_core_output_kuo.txt`）；合成資料端到端 smoke（`smoke_kuo_build.py`、`smoke_run.sh`、`SMOKE_RESULT.md`）。sha 見 `SHA256SUMS_sealed`。
- kuo 預檢（Job0，label-free，見 `JOB0_PREFLIGHT.md`）：Python 3.12.3、numpy 1.26.4、scipy 1.16.3、pandas 2.3.3、torch 2.13.0+cu130、matplotlib 3.10.7、Pillow 12.0.0、scikit-learn 1.7.2；TSB-AD `metrics.py` sha `13957d15…094d`；上游 checkout `0be0fc5`（Phase R 的 3 個檔案修補，與 preprocess／model_utils 無關）；`preprocess.py` sha（兩個 checkout 相同）`ea28f2da…c6b3`；`model_utils.py` `1a71411c…efc3`；`evaluation_utils.py` `1bc86c84…26ae`；`ec_sets.py` `8f3074fd…b6b2`；`g1_pilot_metrics.py` `8ba0d15b…70a8`。完整 sha 在 `JOB0_PREFLIGHT.md`。
- Parity 參照 npz 的 sha 在 L0 執行時逐檔寫入輸出（d0 §7-2 的要求以「執行時記錄」滿足；這些檔案本身不在 repo）。

## 7. 假設與限制

- 影像↔token 對應性（同一窗口、同一 render）無法在不 encode 的情況下驗證；P2 只證明影像可由上游程式重現，token 的對應依 MMD 管線假設。
- CPU 重算與 GPU 原值之差（約 1e−7）由 parity 1e−6 吸收；top-60 平手邊界可能不同，不影響平均。
- 所有 A3 結論帶 `A3_READ`、`OWNER_OVERRIDE_RUN`。

## 8. 延後項目（不變）

A（特徵／context）、B（參考匹配）、CLIP mean／std 正規化：另案，不在 AUDIT-1。
