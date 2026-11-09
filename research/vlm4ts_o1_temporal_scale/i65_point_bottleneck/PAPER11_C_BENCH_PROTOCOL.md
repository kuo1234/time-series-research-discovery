# PAPER11-C：原論文 11 組 Stage-1 Benchmark 的固定方法重評估協定（草案 v0，docs-only）

> **依據：** PR #66 comment 6733983881。Owner 研究範圍調整與 Reviewer 決策：`PAPER11_BENCHMARK_PRIORITY_GO / MG2_EXTERNAL_CONFIRM_OPTIONAL / NO_CLAIM_OF_INDEPENDENT_CONFIRMATION / DOCS_PROTOCOL_FIRST`。
> **性質：** 只是協定草案與 cache 盤點，**尚未封存、未執行**。
> **本輪做了：** 讀 kuo 上的檔名、目錄與 `.npy` header shape（窗口數）、npz key 名稱；讀已提交的文件。
> **本輪沒有做：** 0 標籤讀取、0 encode、0 跑分。
> **證據等級上限：** 即使全部依契約完成，結論最高為 **`PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`**，不得標為 `MG2_INDEPENDENT_CONFIRMED`。原因有二：
> - C 是在看過 NAB／A3 的效果後才成為候選；
> - 11 組的標籤都已在先前研究中讀過。

## 0. 對決策的評估

| 項目 | 立場 |
|---|---|
| 把「同 Benchmark 相對原法的增量」與「未讀資料的獨立確認」分開，採不同強度的措辭 | **同意**。這比繼續找外部 family 更符合碩論規格：改進一個機制、公開資料、不必勝過 SOTA |
| 11 組當作固定全集，不可依結果剔除 | **同意** |
| 補充 1：11 組中有 6 組（NAB 五組、A3）**已經看過 C 的結果**（M-G1：NAB C − cos +0.0806、A3 −0.0308） | **新增事前次要分析 S1**：只看 C 從未計算過的 5 組（A1、A2、A4、MSL、SMAP；347 條）。這是 11 組中偏差最小的部分，但標籤已讀，仍不是獨立確認 |
| 補充 2：等權平均下 NAB 五組占 5/11，且五組共享 NAB 來源 | **新增來源等權敏感度**（NAB／NASA／Yahoo 各 1/3） |

## 1. 固定比較鏈與唯一候選

全部在 w240／s60、FIXED readout 下比較。

| 臂 | 定義 | 來源 |
|---|---|---|
| **ORIG** | 原論文釋出程式的 Stage-1 分數（原 readout） | 已存：Phase R／E-ALIGN、E-EXPAND P、E-CONFIRM |
| **M0（= FIXED）** | token 層重實作的上游 memory，加上 FIXED harmonic readout。與已存 FIXED 向量的 parity ≤ 1e-6（MM-1／MM-2 已驗證 245／245） | 已存或重算 |
| **OEWK** | MM-D 的 `AP_k3_ovl`：cosine，k = 3，排除 \|i − j\| ≤ 3 的參考窗口 | 145 條已存（M-G0 的 `cos` 向量，與 MM-D parity 1.1e-16）；347 條需重算 |
| **OEWK+C**（唯一候選） | 與 OEWK 相同，只把 cosine 前的 token 換成中心化後再 L2 正規化（見下） | 145 條已存（M-G0 的 `C` 向量）；347 條需重算 |

**C 的精確位置**（與 M-G0 封存的 `mg0_run.py` 中 `transform("C")` 相同，程式不改）：
1. 取 raw `ln_post` token（去 CLS、未乘 proj、未 L2），fp32 讀入、fp64 計算。
2. 先由 raw P token 經上游 `multi_scale_aggregation` 得到 L（3×3）與 M（2×2）。
3. 對每條序列、每個尺度 s ∈ {P, M, L}：μ_s = 該序列全部 n 個窗口 × N_s 個位置 token 的平均（transductive；含異常窗口，不分位置）。
4. u = (x − μ_s)/‖x − μ_s‖。
5. 之後與 OEWK 完全相同：`pairdist`（½(1 − max cos)，跨位置取最大）、`ostat` k3 排除重疊、`fuse` (L + M + P)/3、bilinear、stitch、FIXED、`align_anomaly_vector`。

**凍結項：** renderer 與已存的 `_line_img.npy`；CLIP 權重與 encode 函式（MM-D `mmd_score.py`）；參考排除規則、k = 3、L／M／P 融合、readout；MM-D 的 |V| < 3 規則。**不調** C、WcosR64 或 shrinkage，也不加其他臂。

**主要配對：** **ΔC = (OEWK+C) − OEWK**。
- ΔOEWK = OEWK − M0 與 ΔFIX = FIXED − ORIG 是分開報告的已知步驟。
- 不得合併成「C 相對原 ViT4TS」的單一因果效果。
- 可另報 (OEWK+C) − ORIG 的總差，但只作描述。

## 2. 固定全集與資格

依原論文，共 11 組、492 條序列、24,057 個窗口。窗口數由 kuo 上已存 `_line_img.npy` 的 header 讀出。

| Benchmark | 條數 | 窗口 | n 範圍（中位數） | 既有曝露 | C 已計算？ | raw token |
|---|---|---|---|---|---|---|
| NAB Art | 6 | 384 | 64 | Phase R、MM、M-G1（NABDEV） | 是 | 有 |
| NAB AdEx | 5 | 116 | 22–24 | 同上 | 是 | 有 |
| NAB AWS | 17 | 1,071 | 17–75（64） | E-CONFIRM、MM、M-G1（NABU） | 是 | 有 |
| NAB Traffic | 7 | 236 | 15–38（38） | 同上 | 是 | 有 |
| NAB Tweets | 10 | 2,610 | 260–262 | 同上 | 是 | 有 |
| NASA MSL | 27 | 2,105 | 22–170（70） | E-EXPAND P | **否** | **無** |
| NASA SMAP | 53 | 9,197 | 82–189（183） | E-EXPAND P | **否** | **無** |
| Yahoo A1 | 67 | 1,338 | 9–21（20） | E-EXPAND P | **否** | **無** |
| Yahoo A2 | 100 | 2,000 | 20 | E-EXPAND P | **否** | **無** |
| Yahoo A3 | 100 | 2,500 | 25 | Phase R、G1、MM、M-G1 | 是 | 有 |
| Yahoo A4 | 100 | 2,500 | 25 | E-CONFIRM、MM-2（OEWK 已算） | **否** | **無** |

**資格規則（封存時寫入 manifest）：**
- 每組列出序列清單、資料版本、data dir、GT 檔 sha256。
- 沒有任何 GT 事件的序列不進入 AP 類指標，但逐條列出。這只由已讀標籤的結構決定，例如已知 NAB AWS 的 `ec2_cpu_utilization_c6585a`。
- 不剔除不利的資料集，不挑 channel 或 window，不改參考集；不能只報 NAB。
- **去重：** 封存前以 label-blind 方式檢查 raw value 的 sha256 是否有完全相同的序列。結果只報告，不刪除；若有重複，另報去重後的敏感度。

## 3. 指標與統計

**指標：**
- **主要：** VUS-PR，使用 MM-D evaluator `mmd_metrics.one`，程式不改：TSB-AD `generate_curve(…,'opt',250)`，`win = find_length_rank(value, 1)`。
- **次要：** point AP（M1）與 causal EWMA AP（M2）。
- **可比性報告：** 原論文的 F1-max，使用 E-EXPAND R1 的 repo 規則實作，程式不改。明示兩點：
  - F1-max 是**事後選閾值**，不是可部署的固定 threshold 驗證；
  - 論文 A4 與釋出程式的已知差異（0.442 vs 0.565）照樣保留。

**統計單位：** 每條序列內的配對差 Δ。

**每組報告：** 平均、中位數、gain／harm／tie、95% CI（組內序列 bootstrap，B = 10,000，seed 20261109）。

**每組標籤（描述，不作 gate）：**
- `GAIN`：CI 下界 > 0；
- `HARM`：CI 上界 < 0；
- `NO_MATERIAL`：CI 全在 ±0.01 內；
- 其他為 `INCONCLUSIVE`。
- 另附 Holm 校正後的 GAIN／HARM 數。

**唯一主要 estimand（P1）：** 11 組**等權**平均的 ΔC（VUS-PR）。CI 用分層 bootstrap（各組內重抽序列，再取等權平均）。

| 標籤 | 條件 |
|---|---|
| `PAPER11_C_INCREMENT` | CI 下界 > 0 |
| `PAPER11_C_HARM` | CI 上界 < 0 |
| `PAPER11_C_NO_MATERIAL` | CI 全在 ±0.01 內 |
| `PAPER11_C_INCONCLUSIVE` | 其他 |

- 標籤之前固定冠上 `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`。
- 不設「必須 11 組全勝」的條件。但**每一個** HARM 組、以及 M1 與 VUS 方向矛盾的組（例如 A3），都必須在摘要表中列出。

**事前次要分析（不改變 P1 的標籤）：**

| 編號 | 內容 |
|---|---|
| **S1** | **C 未曾計算的 5 組**（A1、A2、A4、MSL、SMAP）的等權 ΔC 與 CI。這是 11 組中唯一沒有看過 C 效果的部分，單獨報告、單獨命名 |
| S2 | 來源等權（NAB 五組平均、NASA 兩組平均、Yahoo 四組平均，各占 1/3） |
| S3 | 序列加權（492 條直接平均；SMAP 與 Yahoo 權重大） |
| S4 | 只含真實資料（NAB AdEx、AWS、Traffic、Tweets，MSL、SMAP，Yahoo A1）；排除合成的 NAB Art 與 Yahoo A2–A4 |
| S5 | M1、M2 與 F1-max 的相同分析 |

**限制（必須寫入結果）：**
- 11 組不是 11 個獨立隨機抽樣的母群體：NAB 五組同源，Yahoo A2–A4 是合成資料。
- fixed-stratum CI 不代表跨 domain 的泛化保證。

## 4. 簡單方法對照（描述，不作 gate）

**共同可用（11 組都有已存向量）：** `|diff|`（DIFF）、Matrix Profile（MP）、SubPCA、POLY、Chronos。
- 來源：E-CONFIRM baselines（A3／A4／NABDEV／NABU）與 E-EXPAND baselines（P：A1／A2／MSL／SMAP）。
- 兩份 key 名稱已核對。

**部分可用（只在 P 組）：** TimesFM、ROLLMAD、STL、IForest、ARIMA。標明涵蓋範圍，不補算。

**不比較：** 不拿 Stage-2 的 VLM 語言判定分數與 Stage 1 比。

**一致性要求：** 所有對照使用同一個 evaluator、同一個時間支撐（對齊到 T）。封存前逐一核對 E-CONFIRM 與 E-EXPAND 兩批 baseline 的 scoring 與對齊契約；若有差異，照實註記，不重算。

## 5. 效能主張與機制分開

- **不是方法新穎性：** C（centered cosine）本身不是新方法；先例見 `C_MECHANISM_SELF_REVIEW.md` §5。
- **H-C1 只作探索：** ε、η、N（`HC1_REVISION_1.md`）只能是事前定義的探索性診斷，與 P1／S1 分開報告。
- **不事後切資料：** 不可在看到 11 組結果後，用 η 或 κ 挑選適用的 family 再宣稱 confirm。若要主張「何時有效」，需另外固定無標籤判準，並在後續的外部或隔離資料上確認。

## 6. 成本與 cache 重用盤點（label-free，已核對 kuo）

| 需求 | 現況 | 是否需新計算 |
|---|---|---|
| 渲染影像 | 11 組 492 條的 `_line_img.npy` 都在 kuo | 否 |
| raw token | `mmd_tokens_w240`：A3 100、NABDEV 11、NABU 34，共 145 條、6,917 窗口；fp32 `.pt`，約 0.81 MB／窗口 | A1、A2、A4、MSL、SMAP **需 encode 17,140 個窗口**（只 encode，不重新渲染） |
| OEWK、OEWK+C 分數 | 145 條：M-G0 封存的 `cos`／`C` 向量（manifest 有 SHA） | 347 條需重算 |
| M0／FIXED、ORIG | 11 組都已存（E-ALIGN、E-EXPAND P、E-CONFIRM） | M0 隨新 token 重算，並做 parity |
| baselines | 見 §4 | 否 |
| GT | 11 組都已讀過 | 只計算 sha256 並封存；不重新解讀 |

**成本估計：**
- **encode：** MM-D 的 encode 約 0.125 s／25 窗口，17,140 窗口約 1.5 分鐘 GPU（另加 IO）。
- **新 token 儲存：** 約 13.8 GB；kuo 剩餘 1.1 TB。
- **記憶體計分：** 成本約與 Σn² 成正比。新 5 組 Σn² = 1,944,472，其中 SMAP 占 1,620,791。以 MM-D 全臂集在 A3 上約 1.7 s／序列（n = 25）推估，約 1.5 小時。只算 M0／OEWK／C 三臂應更短。屬**估計**。
- **評估：** CPU，數分鐘。

**技術閘門（任何指標計算之前；失敗即 TECH_STOP）：**
1. **encode 等價：** 重新 encode 2 條 A3，與 `mmd_tokens_w240` 比對，max\|Δ\| ≤ 1e-5。
2. **M0 parity：** 347 條新 M0 與已存 FIXED 比對，max\|Δ\| ≤ 1e-6。
3. **OEWK parity：**
   - A4 OEWK 與 MM-2 已提交的 `AP_k3_ovl` 逐序列 VUS 比對，≤ 1e-6；
   - 145 條重用向量核對 manifest SHA。
4. **evaluator 一致：** 所有臂與 baseline 使用同一個 evaluator 版本，在 seal 中記錄 SHA。
5. **開啟 GT 的前提：** frozen scorer、序列清單、label-blind score SHA 與 evaluator seal 都完成後，才開啟 GT 計算指標。

## 7. 授權與下一步

- **本文件不授權**讀新標籤、encode 或執行 benchmark。
- Reviewer／Owner 審查本草案後，若同意，封存為 v1（附 runner 與 manifest），再另行授權執行。
- PR #66 保持 Draft。M-G1、SKAB 的結果與反例不變；`MG2` 的定義也不修改。
