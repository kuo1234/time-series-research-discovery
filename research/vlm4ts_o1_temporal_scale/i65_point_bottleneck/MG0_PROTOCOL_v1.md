# M-G0 協定 v1 — 比較度量的 label-free 擾動閘門（docs-only；未封存、未執行）

> **回應：** Reviewer 第四輪（PR #66 comment 6704708378：`MG_DIRECTION_GO / MG0_PROTOCOL_REVISION_REQUIRED`）與補充（6704713728：控制臂不可決定 W 的 GO）。
> **取代：** `I65_NEXT_DIRECTION_REVIEW.md` §6.1 的 M-G0 草稿（原文保留、作廢）。M-G1 草稿（§6.2）在本協定通過前同樣不使用。
> **本輪只做了：** 文件；兩篇論文的 PDF 原文核對（§6）；四行算術驗算（§5.1）。**沒有執行任何合成或真實實驗**；0 token、0 標籤、0 模型、0 kuo。

## 0. 本版修正了什麼

| Reviewer 項 | 處置 | 位置 |
|---|---|---|
| P0 全體中位數判整條路線 | 改為**按組**判定；主要母體 NAB（n = 45）；看尾端與 time-tolerant 的高分重疊；三態結果，包含 `MG0_INCONCLUSIVE`；ρ／Jaccard 降為描述 | §3 |
| 補充：控制臂不可促成 W 的 GO | **W − cos 是唯一主要擾動閘門**。C、Wx 只用來解釋 W 的變化；只有 C 或 Wx 改變時，標 `MG0_W_NOT_PERTURBED_CONTROLS_DIFFER` | §3.3 |
| P0 度量、估計母體、尺度契約 | Wcos 與 Mahalanobis 分開定義；在 pooling 之後、逐尺度 fit；使用 raw `ln_post` token；樣本權重與順序固定；說明 transductive 的性質 | §1、§2 |
| P0 LW 數值穩定 | 合成數值 sanity（rank-deficient、重複、outlier、等向）的設計，以及事前固定的 fallback 與 TECH_STOP；**未執行** | §4 |
| P1 Wx 拆 μ 與 Σ | `WxΣ`（target μ＋donor Σ）為控制；`Wxμσ` 為描述；donor 規則固定 | §2 |
| P1 污染機制 | 只能報告相關；另外寫下受控污染的反事實設計（M-G1 之後才可能做），不在 M-G0 中 | §5.3 |
| P1 文獻 | 2609.03826 已核對原文並降級為「存在性例子」；最接近的 3 篇先例與差異；收回過強措辭 | §6 |

## 1. 固定不動的契約

- **token：** kuo `mmd_tokens_w240` 中的 A0 token x ∈ ℝ^896。內容是最後一層經 `ln_post`、去掉 CLS、未乘 proj 的輸出，**快取中未做 L2 normalize**。A3 100、NABDEV 11、NABU 34，sha 與 `main:research/vlm4ts_o1_temporal_scale/mm/mmd/out/token_manifest.json` 相同。
- **尺度：** L、M 由 raw P token 經上游 `multi_scale_aggregation` 平均而得（L 3×3、M 2×2），與 `mm_score.all_arms` 相同。
- **參考集與聚合：** OEWK = AP_k3_ovl。
  - d_ij(p) = min_r d(z_ip, z_jr)，r 遍歷參考窗 j 的全部 patch；
  - 對 j ∈ V_i = {j : |i − j| > 3} 取第 3 小；
  - |V_i| < 3 的處理沿用 MM proposal v2.1 的既定規則。
- **讀出：** FIXED harmonic（`isin(idx)`）、(L + M + P)/3、bilinear、top-60、4 窗 stitch、`align_anomaly_vector`。
- **唯一改變的是 d(·,·)。** 度量的 fit 不得改變 V_i、k、排除規則或讀出。

## 2. 臂的精確定義（每條序列、每個尺度 s ∈ {L, M, P} 各自獨立）

**Fit 樣本 X_s：** 該序列**全部** n 個窗口 × N_s 個位置的 raw token（P：N = 225；M：196；L：169），每個 token 等權。順序為（窗口 i 升冪，位置升冪），但估計量與順序無關。

**Transductive 的性質（明示）：**
- 這與 OEWK memory 用的是同一條受測序列，包含 query 窗口本身與其中的異常；
- query 會影響自己的度量（query influencing its own metric）；
- 75% 的窗口重疊使相鄰窗口的 token 高度相關，名目上的 n·N_s 個 token **不是**獨立觀測；
- 這不是 normal-only learning；沒有監督洩漏，但有協方差被異常污染的可能。

**估計量：**
- μ_s = X_s 的平均；Σ_s = Ledoit–Wolf（`sklearn.covariance.LedoitWolf`，`assume_centered=False`）。
- 特徵分解 Σ_s = V Λ Vᵀ，下限 λ_i ← max(λ_i, 10⁻⁶ · mean(λ))；W_s = V Λ^{−1/2} Vᵀ。
- 對每個 (序列, 尺度) 記錄：shrinkage 係數、λ_max／λ_min（下限前後）、participation ratio（(Σλ)² / Σλ²）、非有限值個數。

| 臂 | 映射 u(x)，之後一律 d = 0.5·(1 − u(x)ᵀu(y)) | 角色 |
|---|---|---|
| `cos` | u = x / ‖x‖ | baseline：必須重現已存的 AP_k3_ovl 分數 |
| **`Wcos`** | u = W_s(x − μ_s) / ‖W_s(x − μ_s)‖ | **唯一主要候選** |
| `C` | u = (x − μ_s) / ‖x − μ_s‖ | 控制：只中心化 |
| `WxΣ` | u = W_s^{donor}(x − μ_s) / ‖·‖ | 控制：沿用 target 的 μ，只轉移 donor 的協方差 |
| `Wxμσ` | u = W_s^{donor}(x − μ_s^{donor}) / ‖·‖ | 描述：μ 與 Σ 一起轉移 |

**Donor 規則：** 同組內（A3／NABDEV／NABU）依序列 id 字典序排序，donor = 下一條（循環）。同一尺度，同一套估計程序。

**Wcos ≠ Mahalanobis：**
- Mahalanobis 距離是 d_M(x, y)² = (x − y)ᵀΣ⁻¹(x − y) = ‖W(x − y)‖²，即白化後的 Euclidean 距離；
- Wcos 在白化之後**再做 L2 normalize**，只保留白化空間中的角度。
- 兩者的最近鄰可以完全不同（§5.1 例 2）。本協定**不**宣稱 Wcos 等價於 Mahalanobis。
- 不納入 Mahalanobis（d_M）的理由：它的尺度在 L／M／P 之間不一致，會改變 (L + M + P)/3 融合的有效權重，混淆主要比較。它只列為 P 尺度的選擇性描述（`MAH_P_ONLY`），不進入任何判定。

## 3. 判定（唯一主要閘門：Wcos 對 cos）

### 3.1 每條序列的擾動量（label-free；對象是最終對齊後的點分數 s_cos、s_W）

- **(a)** Spearman ρ(s_W, s_cos)，全部點。
- **(b)** **容許時間誤差的高分重疊** O_q：
  - 先以穩定排序（值降冪、t 升冪）取 W 與 cos 各自前 q% 的點；
  - W 的高分點 t 若在 cos 的高分集合中有任一點落在 ±h 之內，就算命中；
  - O_q = 命中比例的雙向平均；h = ⌊win/2⌋，win = `find_length_rank(value, 1)`（label-free，與 VUS 相同）；
  - q ∈ {1, 5}。這樣可以避開同分平台與 ±1 點的位移造成的不穩定。
- **(c)** **尾端闖入率** E：W 前 1% 的點中，在 cos 排名落到 5% 之後的比例。
- **(d)** 描述用：嚴格（不容許時間誤差）的 top-1% Jaccard、ρ(s_W, s_C)、ρ(s_W, s_WxΣ)。

**「實質擾動」的序列定義（事前固定）：** ρ < 0.95、O_1 < 0.70、E ≥ 0.20，三者任一成立。

### 3.2 為什麼需要尾端量（不靠全域 ρ）

§5.1 例 1：T = 1680、前 1% = 17 個點。只要把其中 10 個與排名第 101–110 名的點交換，Spearman ρ 仍是 **0.99975**，嚴格 top-1% Jaccard 卻降到 **0.26**。所以全域 ρ 很高，完全不能排除關鍵高分位置的大幅變化。v0 草稿的「ρ ≥ 0.98 ⇒ 不可辨識」在邏輯上不成立。

### 3.3 組層級的結果

主要母體為 **NAB**（NABDEV＋NABU，n = 45，也是 M-G1 的主要母體）。A3（n = 100）以同一規則另外報告為次要：它不能挽救，也不能否決 NAB 的判定。

| 標籤（NAB） | 條件 |
|---|---|
| `TECH_STOP` | §4 的數值 sanity 未過；或 `cos` 與已存 AP_k3_ovl 的 max\|Δ\| > 1e−6；或超過 5% 的（序列, 尺度）觸發 fallback |
| `MG0_DISTANCE_PERTURBATION_OBSERVED` | 45 條中 **≥ 5 條**是 Wcos 對 cos 的實質擾動 |
| `MG0_W_NOT_PERTURBED_CONTROLS_DIFFER` | Wcos 實質擾動 0 條，但 C 或 WxΣ 對 cos 的實質擾動 ≥ 5 條 |
| `MG0_W_NOT_PERTURBED` | Wcos 實質擾動 0 條，**而且** 45 條全部 ρ ≥ 0.99、O_1 ≥ 0.90，**而且**控制臂沒有觸發上一列 |
| `MG0_INCONCLUSIVE` | 其他（例如 1–4 條擾動） |

**門檻的理由：**
- 「≥ 5／45」來自 M-G1 的檢定力：若平均 ΔVUS = +0.02 只集中在 k 條序列，每條需要 +0.02 × 45 / k；k = 5 時是 +0.18，k = 3 時是 +0.30（§5.1 例 3）。少於 5 條擾動時，M-G1 幾乎不可能檢出事前設定的效果，所以判 INCONCLUSIVE 而不是 GO。
- NO-GO 的條件刻意比 GO 嚴格（0 條、全部 ρ ≥ 0.99、O_1 ≥ 0.90），以避免把「小量但集中的改變」誤判為不存在。

**每個標籤能說什麼、不能說什麼：**
- `MG0_DISTANCE_PERTURBATION_OBSERVED` 只代表**排序被改變**，**不代表**偵測增量，也不代表污染機制。只有它可以申請 M-G1，而且仍需 Reviewer／owner 決定。
- `MG0_W_NOT_PERTURBED` 只代表**在本契約下的 Wcos** 沒有改變輸出，不推論「度量不重要」。其他度量（例如 Mahalanobis 或 normal-only fit）未測。
- C、WxΣ 只能解釋 W 的變化（例如 ρ(s_W, s_C) 接近 1，表示 W 的變化大多來自中心化），**不能**單獨促成 W 的 GO。

### 3.4 必須揭露的分布（描述，不作判定）

依組列出 (a)–(d) 的完整分布、最小值與最大擾動的 5 條序列、各組的擾動條數；窗口層級（per-window 的 patch 距離 ρ）與點層級分開。

## 4. 數值 sanity（純合成、無 token、無標籤、無模型；設計，未執行）

在讀取任何真實 token 前先執行；全部通過才可進入 §3。

| 案例 | 構造（d = 896） | 要求 |
|---|---|---|
| S1 秩虧 | 500 列、rank 50 的高斯＋1e−3 的等向雜訊 | 無非有限值；下限後條件數 ≤ 1e8 |
| S2 重複 | 模擬 25 窗 × 225 位置、75% 重疊：每個 token 重複 4 次＋微小擾動 | 同上；shrinkage 係數照實記錄 |
| S3 outlier | 2% 的列沿 3 個方向放大 10× 範數（模擬 artifact token） | 同上；並報告 W 是否把這 3 個方向壓低 |
| S4 等向（正對照） | 等向高斯 | Wcos 應退化為 C：ρ(Wcos, C) ≥ 0.999 |
| S5 有方向性 nuisance（負對照） | 一個高變異方向攜帶 nuisance、一個低變異方向攜帶 signal | Wcos 必須與 C 不同：ρ < 0.99 |

S4／S5 用來確認實作，以及閘門對「真的有差異」是否敏感。

**Fallback：** 任一（序列, 尺度）出現非有限值或條件數 > 1e8 → 該格改用 `C` 並標記 `FALLBACK`。fallback 比例 > 5% → `TECH_STOP`。

## 5. 補充設計

### 5.1 算術例（本輪以四行計算驗算）

1. **全域 ρ 不足以判斷：** 交換前 17 名中的 10 個與第 101–110 名 → ρ = 0.999747，嚴格 Jaccard = 0.259。
2. **Wcos 與 Mahalanobis 的最近鄰相反：** 在白化座標中，q = (1, 0)、a = (3, 0)、b = (0.9, 0.3)。
   - Mahalanobis：d(q, a) = 2.000、d(q, b) = 0.316 → b 較近；
   - Wcos：d(q, a) = 0、d(q, b) = 0.0513 → a 較近。
3. **檢定力：** 平均 +0.02、n = 45，若集中在 k 條序列，每條需要 +0.30（k = 3）、+0.18（k = 5）、+0.10（k = 9）。

### 5.2 成本、失敗模式與否證

- **計算：** 每條序列、每個尺度一次 896×896 協方差與特徵分解，145 × 3 = 435 次，CPU 可完成。pairwise 距離與 MM-D 同量級（MM-D 的 7 臂 GPU 實測 407 s；本協定 5 臂）。0 encode。
- **記憶體：** 白化後的 token 與原 token 同大小，逐序列處理。
- **失敗模式：** LW 病態（fallback）；NABU 最短序列只有 15 個窗口（|V_i| < 3 時沿用既定規則）；donor 的 regime 差異大，使 WxΣ 無法解讀（只作描述）。
- **否證：** 若 S4 失敗，實作有誤，`TECH_STOP`。若 NAB 判 `MG0_W_NOT_PERTURBED`，Wcos 在本契約下停止，不讀標籤，回到 owner 在 R5 查新與 readout backlog 之間選擇。

### 5.3 污染機制的反事實（不在 M-G0；只有 M-G1 出現增益才考慮）

M-G1 中「Δ 與事件數負相關」**只能**作為相關性描述；事件數與 T、事件長度、密度、regime、baseline 難度都混雜。

若要主張協方差污染是機制，需要以下受控反事實：token、參考集、標籤與讀出全部固定，**只改 fit 樣本**：
- (i) 全部 token；
- (ii) 排除含 GT 事件的窗口（**用到 GT，不可部署，只作診斷**）；
- (iii) 排除同等數量的隨機非事件窗口（cardinality-matched）。

比較 W(i) − W(ii) 與 W(iii) − W(ii)。限制：CLIP 的全窗 attention 使「排除事件窗口」在 token 層級並不乾淨（AUDIT 已知），所以這只能是部分的反事實。沒有這個反事實就只說相關。

## 6. 最接近的先例（已核對原文）與差異

| 先例 | 已核對的內容 | 與 M-G 的差異 |
|---|---|---|
| **Mahalanobis PatchCore**（Ferrari、Osmani、Lamma，arXiv 2605.27748） | 從**正常**訓練影像估計降維空間中的正則化協方差，白化後做 PatchCore 式 NN；正文式 (16) 與附錄 B 證明白化後的 Euclidean = Mahalanobis。正則化用 shrinkage、特徵值下限與 jittered Cholesky（附錄 C）。§6.1 認為白化在正常 embedding 各向異性、相關時最有用 | 直接的 operator 先例。它是 one-class、正常資料 fit、Euclidean；M-G 是 transductive（受測序列本身，含異常）、cosine（Wcos）、時間重疊造成重複 token |
| **PaDiM**（Defard et al.） | 每個空間位置用正常訓練影像估 Gaussian，再以 Mahalanobis 評分 | 位置特定、正常資料；ViT4TS 的 memory 對位置不變（全 patch min） |
| **WAND**（Diop，arXiv 2609.03826） | 在**被污染的樣本**上做無監督 tabular 偵測。p.12 Table VII 前的段落與 p.15：在 ANOCUB 的 ResNet-18 embedding 上，Mahalanobis whitening 使 AUC 從 0.98 降到 0.88，作者因此預設不白化 | 唯一同為「污染樣本上 fit」的例子，但它是整個 embedding 的 tabular 偵測，不是 patch kNN；**只有一個資料集**。降級為**存在性例子**，不能當作「ViT4TS 也會如此」的證據 |

**措辭收回：**
- (1) 「repo 搜尋 whitening 為 0 筆」只代表**本 repo 的 ViT4TS 程式**從未變動度量，不代表文獻沒用過（上表就是反例）。
- (2) 「參考集與聚合已窮盡」改為「**目前實測過的候選，剩餘價值較低**」，不宣稱該研究空間已窮盡。
- (3) Mahalanobis++ 只作背景，原文未逐頁核對。

## 7. 授權與狀態

- 本文件**不授權**任何執行，包括 §4 的合成 sanity。M-G0 需要 Reviewer 核對本 v1，以及 owner 授權（kuo token cache）。依 Reviewer 6704708378 §4，若 owner 依 Issue #60 的 `OPEN_EXPLORATION_AUTHORIZED` 自行安排，應標明該權限來源。
- M-G1 在 M-G0 = `MG0_DISTANCE_PERTURBATION_OBSERVED` 之前不寫協定細節，也不讀標籤。
- PR #66 不合併。

## 8. 自審

- [x] 唯一主要閘門是 Wcos 對 cos；控制臂不能促成 GO。
- [x] 不用全體中位數；NAB 為主要、A3 另報；三態，含 INCONCLUSIVE 與 TECH_STOP。
- [x] 尾端量包含容許時間誤差的版本，並以算術例說明全域 ρ 不足。
- [x] Wcos 與 Mahalanobis 分開，並有反例。
- [x] fit 的尺度、位置（pooling 後）、token 版本（raw ln_post）、權重、transductive 性質都已寫明。
- [x] WxΣ 與 Wxμσ 分開；donor 規則固定。
- [x] 污染只說相關；反事實另外設計、標明不可部署。
- [x] 2609.03826 已核對原文並降級。
- [ ] §4 的門檻（條件數 1e8、fallback 5%、≥ 5／45、0.95／0.70／0.20）是事前選定的整數值，沒有理論最適性；需要 Reviewer 接受或修改後才能封存。
