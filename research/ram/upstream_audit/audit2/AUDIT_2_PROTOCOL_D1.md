# AUDIT-2 協定草稿 d1 — A3 上 A0 token 與配對像素的事件可解碼性（F-only）

> **研究授權更新（2026-11-04，後續工作適用）：** Owner 已取消人為 CPU/GPU、時間、encode 與實驗次數限制，允許使用既有授權資源自由探索；請參見 [研究資源與探索授權調整](../RESEARCH_RESOURCE_EXPLORATION_POLICY_2026-11-04.md)。以下 d1 原有的 `CPU only`、`0 encode`、`≤60 分鐘`、`RUN_NOT_AUTHORIZED` 與「最後一次修訂」描述均為**當時版本的歷史條件**，對新啟動的探索性研究不再作為限制。若要嚴格重現 d1，仍保留原有方法及停止規則；新探索請另記錄契約變更，勿冒充原封存實驗。

> **狀態：DOCS-ONLY 草稿，未封存，未授權執行。** 依 Reviewer 決策 `F_ONLY_D1_REVISE_GO / SEAL_NOT_AUTHORIZED / RUN_NOT_AUTHORIZED`。這份決策是 owner 在對話中轉達的：Reviewer 自己在 Issue #60 的留言兩次被工具的安全檢查擋下，沒有發布成功。d0（`AUDIT_2_PROTOCOL_DRAFT.md`）保留不改。
> 本輪沒有執行任何 job、encode、probe 訓練，也沒有讀新標籤。這是 AUDIT-2 的**最後一次**精簡修訂：若 Reviewer 判定 d1 仍無法形成可靠的可分性檢定，就 `AUDIT_2_DESIGN_STOP`，回到 MM-3／OEWK 論文主線。

## 0. d0 → d1 變更

| Reviewer 要點 | d0 | d1 |
|---|---|---|
| 範圍 | F＋V1～V3 | **只保留 F**；A_FIX／A_P 只作管線 parity。V1（應稱 GT-filtered reference median）、V2、V3 **暫緩** |
| PCA 洩漏 | 先在 50,000 個 patch 上擬合 PCA，再做 5-fold | PCA、標準化、分類器**全部在每折的訓練資料內擬合**，再套到驗證折（§3.3） |
| 標籤雜訊 | 事件 patch column 中的所有 ink patch 都標為正例 | 正例只取事件點**實際穿過**的 ink patch（用 render 幾何算）；邊界不確定的 patch 排除（§3.1） |
| 可解碼 ≠ 可偵測 | 未區分 | 明寫 F 測的是**監督式可解碼性**；另以同一批 patch、同一標籤，描述 ViT4TS 的 M0 patch 距離 AUROC（§3.5，只描述） |
| 負對照 | 一次標籤置換的 95% CI 不含 0.5 → `F_LEAK_STOP` | 改為**事件層的循環平移 null**，K = 100，看 null 分佈的平均值，不看單次 CI（§3.4） |
| V1 定義 | 「oracle-clean」上界 | 撤回這個說法：全窗 self-attention 下，沒有 GT 事件的 token 仍可能受同窗異常影響，所以不是乾淨記憶，也不一定是上界。V1 暫緩 |

我同意 Reviewer 不採用「F＋V1」的理由：V1 會把問題再帶回 memory aggregation，而且它的「乾淨」在 token 層級無法保證。

## 1. 唯一的問題

在已讀的 Yahoo A3 上，給定事件點實際穿過的 ink patch 與遠離事件的 ink patch：
- A0 token（最後一層＋`ln_post`，D = 896）的**監督式線性可解碼性**有多高？
- 和同一批 patch 的配對像素向量（PIX）相比是高、低，還是分不出來？

**為什麼值得問：** A3 上 A0 的 VUS 0.440 遠低於 DIFF 的 0.903（兩者是不同方法，不能相減成損失）。F 能區分兩種情況：
- A0 token 本身就解碼不出事件；
- token 解碼得出，但 ViT4TS 的無監督 scoring 沒有用上這些資訊。

後者是 Reviewer 指出的有意義線索。

**不回答：**
- encoder 是否是根因（需要 encoder 層級介入）；
- 無監督偵測的效果；
- 任何方法增量。

所有結論帶 `A3_READ`、exploratory。

## 2. 資料與輸入

| 項 | 內容 |
|---|---|
| 主要 | A3 100 條（已讀；n = 25 窗／條；事件數中位 9.5） |
| 不用 | NABDEV、NABU、UCR、WSD、SMD（d1 不做描述性外推） |
| Token | `mmd_tokens_w240/A3/*.pt`；sha 對已提交 `token_manifest.json`（AUDIT-1 P1：100／100） |
| 影像 | `$RUN/VLM4TS/results/YAHOOA3/<f>/<f>_line_img.npy`；L0 先以上游 `preprocess.py`（刪除 anomalies.csv）重繪並逐位元比對 |
| 時間序列值 | `ec_sets.data_dir` 的 `value`（label-free；用於 render 幾何） |
| 標籤 | 只在 L1 讀；`gp.labels`（events 以 `json.loads` 解析） |
| Parity | A_FIX 對已存 FIXED、A_P 對已存 PONLY，max\|Δ\| ≤ 1e−6（只驗管線，不做 VUS 比較） |

## 3. 方法

### 3.1 標籤映射：原始時間 → pixel → patch（同一套幾何）

1. **render 幾何（label-free，L0）：** 上游 CLI 路徑對整條序列 detrend＋min-max 到 [0, 1]，並固定 `ylim(0, 1)`、`margins(0, 0)`。窗口 w 的第 τ 點（τ = 0…239）畫在：
   - x_px(τ) = τ·240/239；
   - y_px(τ) = (1 − z_{60w+τ})·240，z 為全序列正規化值。
   
   兩者在封存前以合成 fixture 對 matplotlib 實際 render 驗證，誤差需 ≤ 1 px（§6）。
2. **事件點 stroke（L1）：** 對窗口內每個事件點 τ*，取它與前後鄰點（τ* − 1、τ* + 1）連成的折線段，在 pixel 平面上覆蓋的 patch 集合 S(τ*)，由線段穿過的 16×16 格計算。
3. **正例：** S(τ*) 中 `fg_frac > 0` 的 patch，且 τ* 距離 patch column 邊界 ≥ 2 點（避開 ±1 點的映射誤差）。
4. **負例：** ink patch，所在 patch column 與左右各一個 patch column（±16 點）的時間支援內都沒有任何事件點。
5. **排除：** 其餘 ink patch，包括事件 column 中線條沒有穿過事件 stroke 的 patch，以及邊界不確定的 patch。非 ink patch 一律不用。
6. **重疊窗口：** 同一事件最多出現在 4 個窗口。主要分析保留全部窗口，以序列為 cluster 做 bootstrap；另報告每個（序列、事件）只取一個窗口（最早的）的去重版本。

### 3.2 表示法（配對）

| 臂 | 輸入向量 | 維度 |
|---|---|---|
| F-CLIP | A0 token 中該 patch 的向量 | 896 |
| F-PIX | 同一 patch 的 16×16×3 像素（`ToTensor` 值域 [0, 1]） | 768 |

兩臂的候選 patch、標籤、fold、PCA 維度、標準化、分類器完全相同；唯一差別是輸入表示。

### 3.3 交叉驗證（每折內擬合全部轉換）

- **Fold：** 5-fold，依序列分組，fold = 排序後序列序號 mod 5（label-free）。
- **每折訓練：**
  1. 在訓練折擬合 PCA → 64 維（`svd_solver='randomized'`，`random_state=20261104`），只用訓練折的 patch（正、負例都用，不用排除類）；
  2. 擬合 z-score；
  3. 擬合 L2 logistic regression：C = 1.0、`class_weight='balanced'`、lbfgs、max_iter 2000。訓練資料取全部正例，負例以固定 seed 抽樣，最多 20 倍正例數。
- **驗證：** 驗證折全部正、負例套用同一組轉換，得到 out-of-fold 分數。
- **Primary estimand：**
  - 兩臂各自的合併 OOF AUROC；
  - Δ_F = AUROC(F-CLIP) − AUROC(F-PIX)。
  - CI：序列 cluster bootstrap，`default_rng(20261104).integers(0, 100, (10000, 100))`，95% percentile；bootstrap 時 OOF 分數固定，不重新訓練。
- **次要：** AP；去重版本；依 `fg_frac` 三分位與 patch row 三段的分層 AUROC。

### 3.4 負對照：事件層循環平移 null

- 對每條序列，把整組 GT 事件時間以同一個隨機位移 s 循環平移，s ~ U{240, …, T − 240}，seed = SeedSequence([20261104, k, series_idx])，k = 1…100。
- 平移後的事件點若落在任一真實事件 ±16 點內，就改用下一個合格位移。
- 用同一套 §3.1 規則重新產生正／負例，並用同一套 §3.3 流程重新訓練、驗證。
- 得到兩臂各自的 null AUROC 分佈（K = 100），以及 Δ_F 的 null 分佈。

**判讀（取代 d0 的單次 CI 規則）：**
- 管線合格條件：兩臂 null AUROC 的**平均值**落在 0.50 ± 0.02。否則 `F_PIPELINE_SUSPECT`，F 不作結論，只報告。
- 各臂可解碼：觀測 AUROC 高於該臂 null 分佈的第 99 百分位。
- Δ_F 的 null 分佈只用來檢查「兩臂差」本身是否有結構性偏差，主要結論仍看 §3.3 的 bootstrap CI。

### 3.5 描述性對照：可解碼 vs ViT4TS 實際使用（只描述）

在同一批正／負 patch 上，用 A_FIX 的 M0 P 尺度 patch 距離（無監督，不訓練）計算 AUROC，以序列 cluster bootstrap 給 CI。這個對照：
- 不與 probe 做檢定；
- 只回答「同一批 patch 上，監督式可解碼性與 ViT4TS 實際分數的排序品質差多少」。

### 3.6 判定（只對 F 家族；事前固定）

| 標籤 | 條件 |
|---|---|
| `F_NOT_EVALUABLE` | 正例 < 500 個，或含 ≥ 1 正例的序列 < 50 條 |
| `F_PIPELINE_SUSPECT` | §3.4 的 null 平均不在 0.50 ± 0.02 |
| `F_CEILING` | 兩臂 AUROC 都 ≥ 0.97（Δ_F 無鑑別力，只描述） |
| `F_CLIP_MORE_DECODABLE` | Δ_F 的 95% CI 下界 > 0 |
| `F_PIX_MORE_DECODABLE` | Δ_F 的 95% CI 上界 < 0 |
| `F_EQUIVALENT_WITHIN_0.02` | Δ_F 的 95% CI ⊂ (−0.02, 0.02) |
| `F_NOT_DISTINGUISHABLE` | 其他 |

依表列順序判斷，前一列成立就不再往下。0.02 只是事前固定的描述界限，**不是** encoder 根因檢定（P0-2）。

**可以說：** 在 A3（已讀）上，事件點穿過的 ink patch 在 A0 token 中的線性可解碼性比配對像素高／低／分不出 Δ_F；ViT4TS 的 M0 patch 距離在同一批 patch 上的 AUROC 是多少。

**不可以說：**
- CLIP／encoder 造成 ViT4TS 在 A3 的落差；
- 監督式可解碼性代表可部署的偵測效果；
- 任何方法改進。

## 4. 治理

| 階段 | 內容 | 標籤 |
|---|---|---|
| L0 | 封存檢查；token sha；重繪逐位元比對；A_FIX／A_P parity；ink patch 清單；render 幾何（x_px、y_px）；兩臂原始 patch 向量；M0 P 尺度 patch 距離；全部輸出 sha 寫入 manifest | 不讀 |
| 提交 | L0 manifest sha 先提交到 repo | — |
| L1 | 讀 GT → §3.1 正／負／排除 → §3.3 CV → §3.4 null → §3.5 → §3.6 | 讀（已讀資料） |

PCA 與所有轉換都在 L1 的 CV 內擬合，不存在任何跨折的預先轉換。

## 5. 成本與上限（0 encode ≠ 0 計算）

| 項 | 估計 |
|---|---|
| encode／CLIP 權重 | 0／不載入 |
| L0 重算 M0（A3 100 條）、render 幾何、patch 向量 | 與 AUDIT-1 L0 同級（後者 145 條、5 種讀出共 107 s） |
| L1 訓練次數 | (1 觀測 + 100 null) × 5 folds × 2 臂 = 1,010 次 PCA＋logistic |
| 每次訓練資料 | 正例數 × ≤ 21；PCA 64 維 |
| pairwise 矩陣、GPU | 不需要 |
| **上限** | CPU only、單一 job、wall ≤ 60 分、RSS ≤ 16 GB、輸出 ≤ 1 GB；超過即停止，標 `TECH_BLOCKED_COST`，不縮減 K |

## 6. 封存前必須完成（本輪不做）

1. **合成 fixture：**
   - 用上游 `draw_image` 畫已知尖峰，驗證 §3.1 的 x_px、y_px 誤差 ≤ 1 px；失敗 → `TIME_SUPPORT_UNPROVEN`，停止；
   - stroke 覆蓋的 patch 與 render 後 ink 的對應；
   - CV 內 PCA 不接觸驗證折（程式層級 assert）；
   - 無資訊資料上 null 平均 ≈ 0.5；
   - 端到端 smoke 只用合成資料。
2. 程式重用 `audit1_core.py`（ink、fg_frac、bootstrap），新增 F 模組。全部程式、版本、輸入 sha 寫入 `SHA256SUMS`。
3. Reviewer 對 d1＋程式 sha 給 GO，**之後** owner 另行授權。

## 7. 停止條件

`TECH_BLOCKED_DATA`（token sha）、`TECH_BLOCKED_PROVENANCE`（重繪不符）、`PIPELINE_STOP`（A_FIX／A_P parity > 1e−6）、`TIME_SUPPORT_UNPROVEN`、`TECH_BLOCKED_COST`、`F_NOT_EVALUABLE`、`F_PIPELINE_SUSPECT`。不重試、不換資料、不改門檻。

## 8. 自審

| 風險 | 處理 |
|---|---|
| A3 已讀 | 只作 exploratory；不升格為確認 |
| 尖峰 patch 的 ink 量遠大於一般 patch，兩臂都可能接近天花板 | `F_CEILING` 事前定義；另報告 `fg_frac` 分層 AUROC，看去除 ink 量差異後的可解碼性 |
| 監督式 probe 可能學到序列身分 | fold 依序列分組；PCA 與標準化也在 fold 內 |
| 映射誤差 | 封存前 fixture；排除邊界 patch；去重版本 |
| null 本身的偏差 | 看 K = 100 的平均，不看單次 CI |
| 64 維 PCA 可能壓掉資訊 | 兩臂相同；屬於設計限制，不做維度掃描 |

**停止選項：** 若 Reviewer 認為 d1 仍不足以形成可靠的可分性檢定，`AUDIT_2_DESIGN_STOP`：AUDIT-2 結案，上游部分寫成論文限制章節，回到 MM-3／OEWK 主線。我不會再提出新的診斷分支。
