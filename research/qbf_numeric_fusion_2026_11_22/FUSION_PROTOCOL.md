# Q-BF 協定：固定局部（16）＋窗口（240）原始值數值融合 vs OEWK — 最小否證實驗（事前封存）

- 日期：2026-11-22。依據：[Issue #84](https://github.com/kuo1234/time-series-research-discovery/issues/84)（Owner 授權：一次 CPU-only、DEV-only、事前封存的融合實驗）。
- 本檔與 `code/` 在**用任何 DEV 異常標籤計算 MIX 之前**推送；SHA256 見 `code/SEAL.sha256`。
- 性質：**探索性機制否證**。資料是已曝光的 E-READ DEV 非 Yahoo 65 條；事前封存不會恢復其 confirm 資格。**不主張演算法新穎性。**
- 預算與邊界：kuo CPU；0 CLIP encode、0 GPU、0 訓練、0 新標籤／HOLD、0 權重／排名方式／平滑搜尋。不改 PR #76–#83 任何封存檔，不改 `main`。

## 1. 問題

一個**零訓練、固定**的局部＋窗口數值融合，能否在 Q-B 的同一批序列、同一評估器下，同時兼顧 VUS-PR、Point AP、EVT-AUC 與事件內定位，而不輸給現行 INC（`FINAL|OEWK|LMP|TOP25|MEAN`）？

- 本題只檢驗「局部＋窗口」能否解釋 PR #83 中 INC 相對單一數值臂的受限增量。
- 數值融合的正／負結果**都不能**直接推導「CLIP 必要／不必要」。
- `A240_RAW` 在 Q-B DEV 上的 VUS 追平是**事後挑選**；本輪不把它當成獨立發現，也不把 MIX 的任何結果當成 A240 的確認。

## 2. 唯一候選（不可調參）

```text
s16(t)  = align( Q-B 封存 A16_RAW  的 pre-align 縫合向量 )      長度 T
s240(t) = align( Q-B 封存 A240_RAW 的 pre-align 縫合向量 )      長度 T
Q(v)_t  = rankdata(v, method="average")[t] / (T+1)
MIX(t)  = 0.5 * Q(s16)(t) + 0.5 * Q(s240)(t)
```

- `A16_RAW`、`A240_RAW`：Q-B Line A 臂（W=240、S=60、upstream 標準化值、參考窗口 |i−j|>3、每參考窗口取最小、第 k=min(3,|V_i|) 小、子序列中心間線性內插、重疊平均縫合）。**直接讀 PR #83 封存的分數向量，不重算 kNN、不重新選 m。**
- `align` = upstream VLM4TS `evaluation_utils.align_anomaly_vector(v, T, 240, 60, n)`，與 Q-B 評估器對 Line A 臂的對齊完全相同；**只對 pre-align 長度 240+(n−1)·60 的向量做一次**。`qbf_common.align_once` 對任何長度不符（包括已對齊的長度 T）的輸入拋出 TECH_STOP，以防 double alignment。
- `Q`：序列內、不用 GT 的經驗分位排序；平手取平均名次；常數向量全部為 0.5；非有限值 → TECH_STOP。不依事件、族群調整分數或閾值。
- **非因果**：Q 使用整條序列（含未知異常）。這在 OEWK 原本就是 full-series transductive 的前提下合法，但**不得宣稱 causal / online**。
- **不加入**：z-normalization、學習式校準、權重搜尋、gate／router、額外平滑、動態 m、其他神經網路。
- **限制（事前聲明）**：rank fusion 只保留各基礎分數的**序列內排序**，丟掉原始振幅大小（單元測試 #10）。Gate 0 顯示對齊後 `s240` 中位 98.3% 的點與他點同分（窗口級值縫合成 60 點區塊常數），所以 MIX 的區塊間排序主要來自 `Q(s240)`，區塊內排序完全來自 `Q(s16)`。

### 2.1 與既有 `RAW_APk3_ovl`（16/32/48 數值多尺度融合）的差異

| 面向 | `RAW_APk3_ovl`（TELCO `raw_arm`，Q-B 已評） | MIX（本輪） |
|---|---|---|
| 尺度 | 16 / 32 / 48 點（全部是窗內局部） | 16 點（局部）＋ 240 點（整窗） |
| k 聚合 | 前 3 小的**平均** | 第 3 小（OEWK 規則） |
| 參考資格 | `|i−j|>3`，若空則退回 `j≠i` | `|i−j|>3`，k=min(3,|V_i|) |
| 融合 | 原始距離的調和平均（保留振幅） | 序列內排名平均（不保留振幅） |
| 投影 | 16 點中心 `8+16k` 內插 | 各臂依 Q-B 投影後對齊，再融合 |

兩者都是「多尺度數值融合」這個一般技術的實例。本輪**只是機制否證**：檢驗「加入整窗尺度」是否就是 INC 相對局部數值臂的增量來源。

## 3. Gate 0（不讀標籤；詳見 `GATE0_AUDIT.md`，輸出在 `gate0/`）

已在封存前於 kuo 執行（job `ed9abac0`），結果 `GATE0_PASS = true`。要點：65/65 個 Q-B npz 的 sha256 與 PR #83 `result/qb_scores_npz.tar.gz`（sha256 `e99c58b5…`）內的檔案相同；值檔 sha、T、n 與 `p11_series_manifest.csv` 相同；長度、有限值、重讀一致；MIX 不含常數序列；合成標籤下 Q-B 指標公式對 Q 轉換的差異 = 0；score 階段原始碼不含任何 kNN 呼叫（`lineA(`、`lineB(`、`raw_apk3_ovl(`）。Gate 0 的 MIX 雜湊清單 sha256 `63a76db7…` 是 score 階段的位元一致性基準。

封存前另做 SMOKE（3 條 NAB 序列）：只評估舊臂與 Q16／Q240 控制，**MIX 從未寫入、從未評估**；P1–P3 parity 全部通過。

## 4. 一次正式執行（`code/qbf_run.sh`；claim 檔 `~/qbf_20261122/qbf_run.claim`；不得重跑）

1. `sha256sum -c SEAL.sha256` → 單元測試 → 寫 claim。
2. **score（不讀標籤）** `qbf_score.py`：驗證每個 Q-B npz 的 sha 等於 Gate 0；產生 MIX、Q16、Q240；MIX 必須與 Gate 0 位元一致；寫出「Q-B 原有鍵（未改動）＋新鍵」。
3. **metrics（讀 DEV 標籤）** `qbf_metrics.py`：直接 import 封存的 `qb_metrics.one`（與 PR #83 位元相同），不改一行；技術 parity：
   - P1：INC / FP / FIXED 對 E-READ DEV CSV，DIFF / CHRONOS 對 CLP-1 DEV CSV（VUS、AP ≤ 1e-9）；
   - P2：每個 Q-B 舊臂對 PR #83 提交的逐序列 CSV（VUS、AP、AP8、EVT ≤ 1e-9）與逐事件 CSV（evt_auc ≤ 1e-9、locerr 相等）；
   - P3：`Q16 ≡ A16_RAW`、`Q240 ≡ A240_RAW`，所有指標與逐事件列 ≤ 1e-9（評估器排名不變性；Q16／Q240 **只是技術控制，不是候選，不參與任何判定**）；
   - P4：MIX 65/65 存在、有限，事件列數等於 INC。
   任一失敗 → exit 7，不寫 MIX 表，判定 `TECHNICAL_COMPARISON_BLOCKED`。
4. **stats** `qbf_stats.py` → 唯一判定。

## 5. 指標與統計

- 指標全部來自 Q-B 評估器：VUS-PR（`generate_curve(lab, s, win, 'opt', 250)[7]`，win = `find_length_rank(value, 1)`）、Point AP、AP8（±8 擴張）、EVT（逐事件 AUC 的序列平均；**不是**固定閾值事件 Recall/F1）、LOCERR_e 與「事件內定位比例」= LOCERR_e = 0 的事件比例。
- 匯總：7 個 benchmark 等權（各 benchmark 內逐序列配對差的平均），64 條有標籤序列。
- CI：benchmark 內分層 bootstrap，B = 10,000，seed 9841（序列）、9842（逐 benchmark／群集）、9843（事件）。這些種子不在 7201–7220、8301–8310、8401–8410 或任何已用清單內。
- 主要：`MIX − INC` 的 VUS-PR、EVT-AUC、Point AP，**Bonferroni-3 雙尾 98.33% CI**，同列 95% CI。
- 定位：`MIX − INC` 的事件內定位比例（事件合併），CI 以序列為群集、benchmark 內分層 bootstrap；另列各 benchmark 差與 benchmark 等權點估計。

## 6. 事前判定（唯一主判定，依序套用）

定義：
- **非劣**（每個主要指標）：98.33% CI 下界 > −0.02。
- **定位 guardrail**：`MIX − INC` 事件內定位比例點估計 ≥ −0.05。
- **明確損害 HARM**：任一主要指標 98.33% CI 上界 < 0；或定位點估計 < −0.05 且其 95% CI 上界 < 0。
- **互補性**（95% CI）：C1 = `MIX − A16_RAW` 的 VUS（補 A16 的弱項）；C2 = `MIX − A240_RAW` 的 EVT（補 A240 的弱項）。
  - `COMPLEMENTARITY_REFUTED`：C1 或 C2 上界 < 0，或 MIX 在 VUS 與 EVT 上**同時**明確輸給同一個單臂；
  - `COMPLEMENTARITY_SUPPORTED`：C1 與 C2 下界都 > 0；
  - 否則 `COMPLEMENTARITY_INCONCLUSIVE`。
- **對既有數值融合**（`MIX − RAW_APk3_ovl`，VUS 與 EVT，95% CI）：任一下界 > 0 且任一上界 < 0 → `TRADEOFF`；只有下界 > 0 → `BETTER`；只有上界 < 0 → `WORSE`；否則 `NOT_DISTINGUISHED`。

判定：
1. 技術 parity 失敗 → `TECHNICAL_COMPARISON_BLOCKED`。
2. 三項非劣全部通過、定位 guardrail 通過、互補性 ≠ REFUTED、對既有融合 ≠ WORSE → `NUMERIC_FUSION_CANDIDATE_SUPPORTED`（**僅可說：DEV 上值得後續來源獨立確認**）。
3. 否則，若 HARM、或 `COMPLEMENTARITY_REFUTED`、或對既有融合 `WORSE` → `NUMERIC_FUSION_INSUFFICIENT`（**不能推論 CLIP 必要**）。
4. 其他 → `INCONCLUSIVE`（不追加方法搜尋）。

**來源穩健性修飾語**（附在判定旁，不改變判定）：對 VUS、EVT、AP 的 `MIX − INC`，若 benchmark 群集 bootstrap 95% 下界、leave-one-benchmark-out 最小值、NAB 或 NASA 等權點估計任一 < −0.02 → `SOURCE_SENSITIVE`，否則 `SOURCE_STABLE`。`SOURCE_SENSITIVE` 時報告必須降低主張用語。7 個 benchmark 只來自 NAB 與 NASA 兩個來源，任何 CI 都**不是**跨來源確認。

寫作規則：「MIX 沒顯著輸」不得寫成「已證明等效」；CI 含 0 只表示「未證明較差」。

## 7. 描述性分析（事前指定，不參與判定）

1. 全對比表：`MIX −` {INC, A16_RAW, A240_RAW, RAW_APk3_ovl, FP, FIXED, DIFF, CHRONOS, MP, B240_RAW, A60_RAW}，四個指標，95% CI；NAB／NASA 分組臂平均。
2. 穩健性：`MIX −` {INC, A16_RAW, A240_RAW} 的逐 benchmark 估計、LOBO、群集 bootstrap、NAB/NASA 分組、逐序列合併。
3. 事件分層：長度 17–60 / 61–240 / >240（Q-B 已知無 ≤16 事件）、AMP / SHAPE / NA（Q-B 振幅定義）、長度×振幅、NAB / NASA；各層 EVT 與事件內定位比例的 `MIX −` {INC, A16_RAW, A240_RAW, RAW_APk3_ovl}，LOCERR 中位數。SHAPE 事件在 Q-B 只有 19 個，細分層樣本不足需明示。
4. 隱藏退步旗標：某層事件數 ≥ 10、|Δ| ≥ 0.05、95% CI 排除 0，方向又與 `MIX − INC` 的總體 VUS 方向相反。
5. 成本：score／metrics 的 CPU 時間與峰值記憶體；所有 MIX 向量 sha 清單。

## 8. 精度預期（事前聲明，只用已曝光的舊臂計算）

用已曝光的 `INC − A240_RAW` 配對在本統計程式上試算（`MIX` 暫以 `A240_RAW` 代入，僅測程式路徑），98.33% CI 寬度：VUS 約 ±0.075、AP 約 ±0.072、EVT 約 ±0.034。若 `MIX − INC` 的配對變異相近，VUS 與 AP 要達成「下界 > −0.02」，點估計大約需 ≥ +0.05。**因此在本樣本量下最可能的結果是 `INCONCLUSIVE` 或 `INSUFFICIENT`；`SUPPORTED` 需要相當大的正向效果。** 這是 65 條、109 事件的功效限制，不是本輪可以修補的；界線由 Issue #84 規定，本協定不改。

## 9. 停止規則

- 技術 parity 失敗 → exit 7，`TECHNICAL_COMPARISON_BLOCKED`，不重跑、不自行修補（依 Owner 規則，純屬我方檢查規格錯誤且未讀標籤時，只能以揭露的 amendment 重跑一次）。
- 單次執行：claim 存在即拒絕。結果不好不得改權重、排名方式、平滑、閾值、m 或重跑。
- 事後修正只能以 Amendment 揭露，不得改變已封存的判定規則。

## 10. 封存檔案（`code/`）

- 新程式：`qbf_common.py`、`qbf_tests.py`、`qbf_gate0.py`、`qbf_score.py`、`qbf_metrics.py`、`qbf_stats.py`、`qbf_run.sh`、`qbf_pre_seal.sh`
- Q-B 封存原檔（與 PR #83 `code/SEAL.sha256` 位元相同）：`qb_common.py`、`qb_metrics.py`、`p11_common.py`、`p11_series_manifest.csv`、`eread_split.csv`、`clp1_per_series_arm_DEV.csv`
- Q-B 提交結果（parity 參考，與 PR #83 `af4bfd8` 位元相同）：`qb_per_series_arm_DEV.csv`、`qb_per_event_arm_DEV.csv`
- Gate 0 輸入／輸出：`qb_tarball_npz_sha256.csv`、`qbf_gate0_per_series.csv`
- 本協定副本 `FUSION_PROTOCOL.md`
