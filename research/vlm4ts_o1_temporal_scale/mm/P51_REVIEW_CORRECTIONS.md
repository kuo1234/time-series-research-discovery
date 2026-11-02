# PR #51 Reviewer 修正任務回覆：勘誤與 claim 限縮（針對 `ba37afc`；2026-11-02）

> 任務：PR #51 comment 6580939919（R1–R6）。性質：**只做勘誤追加與唯讀複核**。
> 本次 **0 新 encode、0 VLM/API、0 GPU、0 新資料下載、0 新 label access、0 新 scorer／閾值調參**。
> 不覆寫任何封存檔：`P0_PROTOCOL`、`P1_DESIGN`、`P2_PROTOCOL`，以及所有結果 doc、manifest、SHA、CSV、JSON 原樣保留。本文是對它們的**追加勘誤**。
> 新增的描述性數字全部由 [`p51_review/p51_posthoc.py`](p51_review/p51_posthoc.py) 從**已提交**的 CSV／JSON 重算，輸出在 [`p51_review/out/`](p51_review/out/)。bootstrap 函式與 `p3_metrics.py::boot` 逐字相同（10,000 次，seed 20261102，`stat_cluster_final`）。
> 這些新數字都是**事後描述**，不改任何封存判定。

## 0. 封存判定 vs Reviewer 限縮後的主張

| 層級 | 內容 | 狀態 |
|---|---|---|
| 封存判定（P2，不可撤回） | **UCR：** C\*=AP_k3_ovl（OEWK）− M0 = **+0.2901**，97.5% CI [+0.2177, +0.3650]，73／6 → `MEMORY_GAIN_CONFIRMED`。**WSD：** +0.0203，[−0.0323, +0.0757] → `INCONCLUSIVE`。S1：UCR `NOT_DISTINGUISHABLE`、WSD `SUPPORTED`。S3：UCR、WSD 皆 `BEATS`（95% CI） | 不變 |
| 證據類型 | `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`。**不是** source-disjoint，也不是新 family 的 holdout | 不變，R2 進一步限縮 |
| Reviewer gate | `UCR_MEMORY_GAIN_PROTOCOL_PASS / CLAIM_SCOPE_REVISION_REQUIRED / MM4_NOT_AUTHORIZED` | 本文只回應 claim scope |
| **不可混為一談** | 以下五件事彼此獨立，不得互相推論：<br>1. 合併 PR<br>2. 主判定 PASS<br>3. 統計獨立性<br>4. 方法新穎性<br>5. 部署（速度／成本）優勢 | 適用本文所有段落 |

**唯讀複核：** 從 `p3_per_series_arm.csv` 重算 P3 的主要估計、6 項次要估計與 macro VUS，與 `p3_summary.json` **逐欄完全一致**（UCR、WSD 皆是），見 [`out/repro_check.json`](p51_review/out/repro_check.json)。

## R1. P1 前處理機制的事實錯誤（勘誤）

**原文（保留不改）：**
- `P1_DESIGN.md` §2 第 18 行（`e5f2de2`）寫：「每個窗口獨立做 min-max 繪圖，同一波形在不同窗口的垂直位置與縮放不同」。
- `P1_RESULT.md` §3.1 第 38 行（`ba37afc`）用同一理由解釋 k3 的例外。

**更正：** 這是**錯誤的**。上游 [VLM4TS `0be0fc5`](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa) 的實際流程如下（本次透過 GitHub API 讀取 `preprocess.py`，git blob `a169cfb0`，sha256 `ea28f2da…`；`draw_image.py` blob `23512221`）：
1. [`preprocess.py` L38–L49](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L38-L49)：對**整條序列**先做 `scipy.signal.detrend`，再做 Min-Max，**還沒有切窗口**。
2. [L179–L183](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L179-L183)：`standardization=True` 時把 `y_scale` 設為 `(0, 1)`。[L304](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L304) 的 CLI 預設就是 `True`；P1 的 `run_p1.sh` 與 P3 的 `run_p3.sh` 都只用 `--dataset_name` 呼叫，所以採用這個預設。
3. [`draw_image.py` L241–L244](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/draw_image.py#L241-L244)：在已正規化的序列上切窗口。[L116–L120](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/draw_image.py#L116-L120)：每個窗口都執行 `plt.ylim((0, 1))`。

因此，同一波形在不同窗口的**縮放相同**，Y 軸也固定。不同窗口之間唯一的垂直差異，來自該處的全域正規化水準，也就是局部背景。

**仍可保留的解釋（都是未驗證假說，未做特徵歸因）：**
- (a) 局部背景不同：波形疊加在不同水準與形狀的背景上。
- (b) 事件在窗口中的位置與窗口邊緣的裁切不同：窗口步長 60 與 16 px patch 格點的相位不一致。
- (c) ViT 的 self-attention context 與 position embedding，使同一段筆畫的 token 隨周圍內容與位置而變。

**不變的部分：** H1a = `SUPPORTED`（+0.0685 [+0.0357, +0.1046]）、H2 = `NOT_SUPPORTED`、事前計數模型被否證，這些都不變。

**證據限制：**
- P1/P3 在 kuo 上用的是 `$RUN/VLM4TS/src` 的複本，但 `out/SHA256SUMS` **沒有記錄 `preprocess.py`**，所以 kuo 端的 byte identity 是 `NOT_ASSESSED`。
- 間接證據有兩項：
  - Phase R 的修補 B1/B2/B6 只動 `vision_inference*.py` 與 `evaluation.py`（[`phase_r/patch_upstream.py`](../phase_r/patch_upstream.py)），不碰 preprocessing。
  - M0 與 E-ALIGN FIXED 的 parity 為 5.6e−8／8.6e−8。

## R2. UCR 來源獨立性與統計不確定性的邊界

- **來源對照不可信：** P0 的 `ucr_tr_match_rate` = 0.00877（= 2/228；`p0_final.json`，`c9b2448`）。
- **群集實際上等於逐序列 bootstrap：** UCR 的 `stat_cluster_final` 只是內容群集，82 條就是 **82 群**（WSD 也是 79／79）。所以 P3 的 cluster bootstrap **等同逐序列 bootstrap**，**不保證**不同病人、設備或原始來源。不能由此主張 source-disjoint，也**不從 UCR 檔名推回來源**。
- **domain 分層與 leave-one-domain-out（只讀，描述性）**，見 [`out/r2_ucr_domain_lodo.csv`](p51_review/out/r2_ucr_domain_lodo.csv)：

| UCR 子集 | n | C\*−M0 mean [95% CI] | 好／差 | C\*−MP mean [95% CI] | 好／差 |
|---|---|---|---|---|---|
| 全部（封存） | 82 | +0.2901 [+0.2262, +0.3557] | 73／6 | +0.0875 [+0.0041, +0.1724] | 44／37 |
| 只有 Medical | 54 | +0.2870 [+0.2033, +0.3748] | 45／6 | +0.1284 [+0.0358, +0.2223] | 31／22 |
| 只有 Facility | 21 | +0.3116 [+0.1987, +0.4327] | 21／0 | **−0.0695 [−0.2610, +0.1290]** | **7／14** |
| 只有 HumanActivity | 7 | +0.2496 [+0.1526, +0.3618] | 7／0 | +0.2428 [+0.0117, +0.4919] | 6／1 |
| 去掉 Medical | 28 | +0.2961 [+0.2076, +0.3911] | 28／0 | **+0.0086 [−0.1559, +0.1749]** | 13／15 |
| 去掉 Facility | 61 | +0.2827 [+0.2077, +0.3608] | 52／6 | +0.1415 [+0.0525, +0.2309] | 37／23 |
| 去掉 HumanActivity | 75 | +0.2939 [+0.2257, +0.3633] | 66／6 | +0.0730 [−0.0151, +0.1628] | 38／36 |
| 各 domain 等權平均（無 CI） | 3 domains | +0.2827 | — | +0.1005 | — |

- **主要增益（C\*−M0）穩定：** 每個 domain 單獨看、去掉任一 domain，下界都 > 0。
- **S3（對 MP）的敏感度變差，照實揭露：**
  - Facility 上 OEWK **輸給** MP（−0.0695，7／14）。
  - 去掉 Medical 或 HumanActivity 後，95% CI 含 0。
  - 所以 UCR 的 `BEATS` 主要由 Medical 撐起。
  - 這些都不改 P2 判定。
- **domain 數只有 3：** 不能把 domain-level bootstrap 當成穩定的獨立 confirm，上表只是描述。WSD 只有 WebService 一個 domain，無法做 domain 分層。

## R3. 把 Memory 增量拆成不同的軸（matched contrasts）

**source contract（`mm1/mm_score.py`，sha 與 MM-D/RXF 相同；P3 透過 `mmx_score.py` 原樣 import）：**
- **`M0`：** `medref(Z, [ids]*n)`。對**全部窗口（含 query i）**的 raw token，做**逐位置、逐維的 median**，形成**一個合成原型窗口**；normalize 後，query token 取到原型 token 的 `0.5·min_r(1−cos)`。這就是上游的 FIXED。
- **`AP_<q>_<ex>`：** `pairdist` 先算 query token 到**每個個別參考窗口 j** 的 `0.5·min_r(1−cos)`，再用 `ostat` 對 j 取 order statistic：
  - `med`：`torch.median`，即 lower median。
  - `k1`／`k3`：`torch.kthvalue`。
  - 參考集合：`self` 為 j≠i；`ovl` 為 |i−j|>3。

所以 **M0→AP_med_self 同時改了兩件事**：
1. 原型壓縮 → 保留個別參考窗口，並在距離上取 median。
2. query 自身被移出參考集合。

這兩項本次**無法分開**：需要 `M1` arm（median 原型 leave-one-out），而 `mmx_score.py` 沒有輸出它。這一項標為 `NOT_ASSESSED`，不重新計分。

固定同一 encoder、renderer、scales 與 FIXED fusion，只改 memory 規則（95% CI；[`out/r3_matched_contrasts.csv`](p51_review/out/r3_matched_contrasts.csv)）：

| 軸 | 對照 | UCR | WSD |
|---|---|---|---|
| A0 原型壓縮（+自身排除） | AP_med_self − M0 | **+0.1235** [+0.0809, +0.1700]（62／15） | +0.0363 [+0.0162, +0.0596] |
| A1 距離聚合：median→第 3 小 | AP_k3_self − AP_med_self | **+0.1650** [+0.1196, +0.2139]（69／11） | **−0.0604** [−0.1113, −0.0097] |
| A1 距離聚合：median→最小 | AP_k1_self − AP_med_self | +0.1207 [+0.0656, +0.1772] | −0.1586 [−0.2058, −0.1115] |
| B 時間排除（med） | AP_med_ovl − AP_med_self | −0.0002 [−0.0007, +0.0004] | −0.0007 [−0.0013, −0.0001] |
| B 時間排除（k3）＝S1 | AP_k3_ovl − AP_k3_self | +0.0016 [−0.0087, +0.0124] | +0.0443 [+0.0270, +0.0643] |
| B 時間排除（k1） | AP_k1_ovl − AP_k1_self | +0.0786 [+0.0470, +0.1125] | +0.0968 [+0.0659, +0.1299] |
| k（ovl）＝S2 | AP_k1_ovl − AP_k3_ovl | +0.0328 [+0.0206, +0.0470] | −0.0457 [−0.0670, −0.0273] |
| 總和＝主要估計 | AP_k3_ovl − M0 | +0.2901 | +0.0203 |

- **UCR 沿路徑 M0→AP_med_self→AP_k3_self→AP_k3_ovl 的代數拆解：** +0.1235 + 0.1650 + 0.0016 = +0.2901（約 43%／57%／0.5%）。這只是這條路徑上的拆解，換一條路徑比例就會變，**不是不變的因果比例**。
- **勘誤：** 以下四處說「增益幾乎全部來自 median → kNN」或「真正的關鍵是 order statistic」，都改為「**原型壓縮與距離聚合兩軸都有貢獻，時間排除對 k3 幾乎為 0**」：
  - `P3_RESULT.md` §2.2（第 32 行）
  - §2.6（第 47 行）
  - `README.md` 第 10、12 行
  - PR comment 6573867238
- **禁止的說法：** 把 +0.2901 全部歸因於 exclusion zone，或全部歸因於單純的 k-th aggregation。
- **兩個反例保留：**
  - UCR 上 k1 優於 k3。
  - WSD 上 median 類 arm 最好：A1 在 WSD 為負，k3 與 k1 都輸給 median。

## R4. S3 強基線與成本的 claim scope

**多重比較：** UCR 的 C\*−MP = +0.0875，95% CI [+0.0041, +0.1724]，97.5% CI [−0.0087, +0.1853]。
- 依原 P2 的 S3 規則（95%），`BEATS` 成立。
- 但**不能**宣稱「經多重比較校正後穩健超越 MP」。
- 再加上 R2 的 Facility 反向，UCR 對 MP 的主張應寫成「**在預註冊的 95% 次要指標上勉強勝出，且依 domain 而異**」。

**可比較性限制**（TSB-AD 1.5 wheel 原始碼，本次由 PyPI 下載核對；kuo 端安裝的 bytes 為 `NOT_ASSESSED`）：

| 面向 | ViT4TS arm | TSB-AD `MatrixProfile`（S3 UCR） | `POLY`（S3 WSD） |
|---|---|---|---|
| 前處理 | 全序列 detrend + Min-Max → 線圖 → CLIP | 全序列 MinMax（`p3_baselines.py`），`stumpy.stump` 內部再做 z-normalize | 全序列 MinMax |
| 窗口長度 | 固定 w240/s60（Phase R 封存） | `find_length_rank(rank=1)`，依 ACF 逐序列決定（`HP: periodicity=1`）；與評估端 VUS 的 sliding window 是同一函式 | 同左，`power=4` |
| 參考集合 | 同序列其他窗口（transductive）；ovl 排除 \|i−j\|≤3 個窗口 | 同序列 self-join（transductive），exclusion zone ±⌈m/4⌉，top-1 NN | 局部多項式預測誤差 |
| 超參數 | 無調參（沿用封存） | TSB-AD 作者在其 Tuning 集上選的 `Optimal_Uni_algo_HP_dict` | 同左 |
| UCR 原生協定 | 未使用 UCR 的 train 前綴（P0 標籤防火牆丟棄 `1st_` 欄位） | 同左，**不是** UCR 原生的 train/test 設定 | — |

**UCR 文獻先例（只做 literature/source audit，不補跑、不改 S3 對照）：**
- **DAMP**（Lu et al., KDD 2022, doi:10.1145/3534678.3539271）在 UCR 上計算 left-discord：只看過去，搭配 train 前綴，屬於串流設定。
- Cacciagrano et al. 2026（doi:10.1016/j.iswa.2026.200717；本次只讀摘要）在 UCR Anomaly Archive 上，用 TSB-UAD 統一流程、range-aware top-k hits 與 window-length 敏感度評估。摘要的結論是 Matrix Profile 與 DAMP 有最佳的準確度／執行時間取捨。
- 因此，本次 S3 的「MP」只是**一個** TSB-AD 預設 MP，不是 UCR 上最強的 MP 家族，也沒有 DAMP 與 window-length sweep，指標也不同（VUS-PR vs top-k hits）。「勝過 MP」**不等於**勝過 UCR 的 MP／DAMP 先例。

**成本**（[`out/r4_cost.json`](p51_review/out/r4_cost.json)，來源為 `info.json`、`score.log`、`baselines.json`，皆來自 `ba37afc`）：

| 項目 | 值 |
|---|---|
| encode | 82,297 次；GPU encode 合計 **466.7 s** |
| ViT memory arm（GPU，Python `ostat` 迴圈） | 合計 **4,870.7 s** |
| scorer wall（含模型載入、gate、存檔） | **5,345.0 s** |
| GPU 峰值 | **29,187.7 MiB**（`torch.cuda.max_memory_allocated`，約 28.5 GiB；最長序列 3,330 個窗口）。**勘誤：** `P3_RESULT.md` 第 24 行的「29.2 GB」是把 MiB/1000 誤標為 GB |
| 線圖渲染（matplotlib，`preprocess.py`） | `NOT_ASSESSED`（log 未提交計時） |
| 數值對照 | `Pool(16)` 下 DIFF＋MP＋POLY 的 wall 為 140.8 s；各 series 秒數加總：MP 1,270.3 s、POLY 37.4 s；與 GPU scorer 同時執行 |

- 467 s **只是** GPU encode，**不是**端到端推論時間。
- 兩條路徑的硬體與 parallelism 不同（GPU vs 16 個 CPU process），所以**不能**據此宣稱任何速度優勢。依現有數字，ViT 路徑並沒有比較便宜。
- `n_windows ≤ 4000` 的成本政策排除了最長的 1 條 UCR（14,958 個窗口）：pairwise patch 距離張量與窗口數成平方增長。

## R5. 先例碰撞矩陣

| 方法 | 特徵表示 | 參考構造 | patch→窗口／影像的化約 | 跨參考的聚合（k） | 排除 | 場景 | 成本 |
|---|---|---|---|---|---|---|---|
| ViT4TS 原版 M0（AAAI 2026；上游 `model_utils.py` L101） | CLIP ViT-B-16+ 線圖 patch token，L/M/P 三尺度 | 全部窗口（含 query）逐維 median → **單一合成原型** | min over 原型 token | 無（只有一個原型） | 無 | zero-shot，同序列 transductive | n 次 encode + O(n·N²) |
| ViT4TS all-pairs（論文 Table 5） | 同上 | 個別窗口 | 論文描述為 all-pairs；**程式碼未釋出** | 依先前稽核（[audit_2026-10-27](../audit_2026-10-27/ViT4TS_Independent_Research_Audit.md) D3）相對 default 9 格平均 +0.040；我們的 AP_med_self 是**我們自己的實作**，是否與論文一致為 `NOT_ASSESSED` | j≠i（推定） | 同上 | O(n²·N²) |
| MuSc MSM（ICLR 2024；arXiv 2401.16753 §3.2） | ViT patch token，LNAMD r∈{1,3,5} × 多個 stage | **其他所有未標記測試影像**（排除自身） | Eq.(1)：對每張參考影像取 min over 其 patch（L2） | Interval Average：最小 **30%** 影像分數的平均；另有 RsCIN 用於影像層級 | 只排除自身 | zero-shot 工業影像，整批測試集 | O(N_img²·M²) |
| STUMPY／Matrix Profile | z-normalized 原始子序列，長度 m | 同序列所有子序列（self-join） | 無 patch | top-1（`k=1` 預設；`stump(k=…)` 支援 top-k） | ±⌈m/4⌉ exclusion zone | 離線、無標籤 discord | O(n²) 時間 |
| DAMP（KDD 2022） | 同上 | **只用過去**（left MP），搭配 train 前綴 | 無 | top-1 left-discord | 時間方向 | 串流、超大規模、UCR 原生 | 近線性（剪枝） |
| 本研究 AP_k\*_ovl／OEWK | ViT4TS 原樣（線圖 + CLIP 三尺度） | 同序列個別窗口 | 與 MuSc Eq.(1) 同構：對每個參考窗口取 min over token（cos 距離） | **單一 order statistic** k∈{1,3}（不是 IA、不是 median） | \|i−j\|>3 個窗口（MP exclusion zone 的窗口版） | 同 M0 | 同 all-pairs；UCR 實測見 R4 |

- **已知組件：**
  - 對每個參考取 patch 最近鄰（MuSc MSM Eq.(1)，PatchCore 類 memory）。
  - 跨參考的低分位聚合：MuSc 取最小 30% 的 IA；k-th NN／top-k MP。
  - 時間排除（MP exclusion zone）。
  - median 原型（ViT4TS）。
  - all-pairs（ViT4TS Table 5）。
- **本研究的實證貢獻：**
  1. 在 ViT4TS 原渲染與 encoder 不變的前提下，UCR sequence-disjoint 序列上依封存協定確認 +0.29。
  2. R3 的軸分解：原型壓縮與距離聚合兩軸都有貢獻，時間排除在 UCR/k3 上幾乎為 0。
  3. P1 合成中 k 與重複異常的交叉，以及事前計數模型被否證。
  4. 失效面：WSD 的主判定 `INCONCLUSIVE`，kNN 在稀有正常模式上的誤報較高。
- **目前無法支撐的新穎性：**
  - 方法本身的新穎性：上述每個組件都有先例，「把 MuSc 式 mutual scoring 搬到時序窗口並加上 MP exclusion」也不能靠更名成為新方法。
  - 「時間排除是關鍵」。
  - 「k=3 普遍較好」。
  - 優於 UCR 的 MP／DAMP 先例。
  - 速度或部署優勢。
  - source-disjoint 泛化。
  - **本研究沒有實作 MuSc 的 LNAMD、IA 或 RsCIN 全套**，也沒有和 MuSc 本身比較。

## R6. 研究決策與失效條件

| 證據 | k 的方向 | 備註 |
|---|---|---|
| P1 H1a（合成，R∈{2,3}、L∈{30,120}） | k3 − k1 = **+0.0685** [+0.0357, +0.1046] | 只在多次重複的合成條件下成立；主要來自 BURST 形狀與 OU 背景 |
| P1 H1c R=1 | k3 − k1 = −0.0150 [−0.0280, −0.0014] | 單一異常時 k1 較好 |
| P3 UCR（82／82 條都恰有 1 個標記事件；`p3_per_series_arm.csv` `n_events`） | k1 − k3（ovl）= **+0.0328** [+0.0206, +0.0470] | 與 R=1 一致 |
| P3 WSD（每條事件數中位數 4，平均 5.1） | k3 − k1（ovl）= **+0.0457** [+0.0273, +0.0670] | 與「重複異常時 k3 較好」方向一致（只是相關，不是因果） |
| P1 H4 稀有正常模式（描述性） | 前 q 名落在稀有正常段的比例：kNN arm 約 0.60（k1_ovl 0.603、k3_ovl 0.604；k1_self 0.695），median arm 約 0.45（M0 0.453） | kNN 的局部記憶會把罕見的正常型態當成異常 |
| P1 H2 長事件 | G(30)=+0.1254 → G(480)=+0.0755（比例 0.60 > 0.5）；OEWK VUS 從 0.7523（L=120）降到 0.6955（L=480） | 有下降趨勢，**未達**預註冊門檻 |

**決策：**
1. **目前不存在不看標籤的 k 選擇機制。** 不能用 P1／P3 的測試結果事後挑 k（例如把 UCR 改報 k1），封存的 C\* 仍是 OEWK。
2. 這裡**不**提出 adaptive k、cache、與 MuSc 組合之類的新模型，也不規劃立刻執行（`MM4_NOT_AUTHORIZED`）。往後若要提出，必須先在 Issue 裡預註冊一個 label-free 的 k 規則與從未讀過的資料，並取得授權。
3. 失效條件（目前記錄到的）：
   - 單一異常時 k3 次佳；
   - 高度週期且異常重複時，median 類較好（WSD 的 A1 為負）；
   - 稀有正常模式會造成誤報；
   - 長事件的增益下降；
   - n_windows > 4000 時成本不可行。

## 7. Source／claim／metric evidence table

| # | Claim／數字 | 來源（commit：檔案：欄位） | 本次核對 |
|---|---|---|---|
| 1 | UCR C\*−M0 +0.2901，97.5% CI [0.2177, 0.3650]，73／6 | `ba37afc`：`p3_summary.json`：`families.UCR.primary` | 由 CSV 重算一致 ✓ |
| 2 | WSD C\*−M0 +0.0203，[−0.0323, 0.0757] | 同上 `families.WSD.primary` | ✓ |
| 3 | UCR C\*−MP 95% [0.0041, 0.1724]／97.5% [−0.0087, 0.1853] | 同上 `secondary["AP_k3_ovl - MP"]` | ✓ |
| 4 | UCR macro VUS：M0 .1924、AP_med_self .3159、AP_k3_self .4810、AP_k3_ovl .4826、AP_k1_ovl .5153、MP .3951 | 同上 `macro_VUS` | ✓ |
| 5 | Medical 54／Facility 21／HumanActivity 7；UCR 82 群／82 條 | `c9b2448`：`p0_frozen_list.csv`：`domain`、`stat_cluster_final`（Facility 名單內 22 條，成本政策排除的 `76dee32c07a9` 屬於 Facility） | ✓ |
| 6 | `ucr_tr_match_rate` 0.00877（2/228） | `c9b2448`：`p0_final.json` | ✓ |
| 7 | R2 分層與 LODO、R3 matched contrasts | `p51_review/out/*.csv`（本 commit，事後描述） | 新增，描述性 |
| 8 | encode 466.7 s、arms 4,870.7 s、wall 5,345.0 s、峰值 29,187.7 MiB | `ba37afc`：`info.json`（逐條加總）、`score.log` `SCORE_DONE` | ✓（勘誤 GB→MiB） |
| 9 | 上游 detrend + Min-Max 整條序列、`ylim (0, 1)` | VLM4TS `0be0fc5`：`preprocess.py` L38–49、L179–183；`draw_image.py` L116–120、L241–244 | GitHub API 讀取 ✓；kuo 端 bytes `NOT_ASSESSED` |
| 10 | MP／POLY wrapper 與超參數 | TSB-AD 1.5 wheel：`models/MatrixProfile.py`、`model_wrapper.py`、`HP_list.py` | PyPI wheel ✓；kuo 端 bytes `NOT_ASSESSED` |
| 11 | P1 H1a／H1c／H2／H4 | `fc617e8`：`p1_summary.json` | ✓ |
| 12 | MuSc Eq.(1) 與「minimum 30%」 | arXiv 2401.16753 §3.2、§4 實作細節 | 讀全文 ✓ |
| 13 | STUMPY 預設 exclusion zone ⌈m/4⌉、`k` 參數 | stumpy.readthedocs.io（Matrix Profile tutorial、API） | ✓ |
| 14 | Cacciagrano 2026 的結論 | doi:10.1016/j.iswa.2026.200717 | 只讀摘要（`PARTIAL`） |

## 8. Self-review

| 項目 | 狀態 | 說明 |
|---|---|---|
| R1 | **FIXED** | 勘誤加上上游行號。kuo 端 `preprocess.py` 的 bytes 未直接 hash，標 `NOT_ASSESSED`（有間接證據） |
| R2 | **FIXED** | 分層、LODO 與 n_domain=3 的限制都已寫明；S3 在 Facility 反向已揭露；WSD 為單一 domain |
| R3 | **FIXED** | 已核對 source contract；A0 內部的「壓縮 vs 自身排除」無法分開，標 `NOT_ASSESSED` |
| R4 | **FIXED** | 寫明 95% vs 97.5%、可比較性、DAMP 與 2026 先例、成本；渲染時間 `NOT_ASSESSED`；GB→MiB 勘誤 |
| R5 | **PARTIAL** | MuSc、STUMPY、DAMP 已讀一手來源；Cacciagrano 2026 只讀摘要；ViT4TS Table 5 引用先前稽核，本次未重讀原文 |
| R6 | **FIXED** | 已寫明 k 證據矛盾、沒有 label-free 的 k 機制、不提新模型 |

- 沒有修改任何既有的 metric contract、封存協定、結果檔或 manifest；勘誤只以追加方式呈現。
- 沒有合併 UCR 與 WSD 的估計；所有表格都分 family。
- 沒有挑選有利子群：分層與 LODO 把三個 domain 全部列出（包括 S3 變差的 Facility），C\*−MP 與 AP_k1_ovl 也一起列。
- 封存判定（§0）與 Reviewer 限縮後的主張分開寫。PR 維持 Draft、不 merge。
- **相對任務規格的偏離（揭露）：** 規格要求只新增本文件與 README 索引段。我另外新增了唯讀腳本 `p51_review/p51_posthoc.py` 與它的 4 個輸出檔，用途是讓 R2／R3／R4 的新數字可以重現；這個腳本不讀標籤、不呼叫模型，也不修改任何既有檔案。
