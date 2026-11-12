# C（per-sequence 中心化 cosine）機制自審：docs-only，最小範圍

> **依據：** Reviewer 第八輪（PR #66 comment 6707001458）(2)：允許 docs-only 的最小自審。
> **本輪只做了：**
> - 讀已提交的程式（`mg0_run/mg0_run.py`、`mm/mm1/mm_score.py`）與數字；
> - 一次文獻書目核對（web）；
> - 一個**純亂數向量**的代數近似檢查（§2.3）：無 token、無標籤、無模型。
>
> **沒有做：** 0 真實 token、0 標籤、0 encode、0 kuo，也沒有提出新的融合公式。
> **性質：** 所有真實資料都已讀過，本文只能生成假說，不能當作證據。C **不是**論文創新。

## 1. 精確定義（取自已提交的程式）

**token：** x ∈ ℝ^896 是 raw `ln_post` token，未乘 proj，未做 L2 normalize。
- 尺度 s ∈ {P, M, L}：M、L 由 P 經 `multi_scale_aggregation` 平均而得。

**中心：** μ_s 是**同一條序列**、尺度 s 下，全部 n 個窗口 × N_s 個位置的 token 平均。
- 這是 global、transductive 的中心：含異常窗口，也不分位置。

**兩個臂：**
- `cos`：u = x/‖x‖
- `C`：u = (x − μ_s)/‖x − μ_s‖

**距離與讀出（兩臂相同，`mm_score`）：**
1. `pairdist`：d(q, j) = ½ · (1 − max_{位置 p′} ⟨u_q, u_{j,p′}⟩)。query 位置與參考窗口內的**任一位置**比對，不對齊位置。
2. `ostat` k3：在 |i − j| > 3 的參考窗口中取第 3 小。
3. `fuse`：(L + M + P)/3 **直接平均原始距離**，再經 bilinear、stitch 與 FIXED 讀出。

## 2. cos 與 C 的數學差異

### 2.1 分解

令：
- r = x − μ_s，m_s = ‖μ_s‖；
- **共同成分支配比** κ_s = m_s² / E‖r‖²（label-free，可逐序列計算）；
- P⊥ 為投影到 μ_s 正交補空間的投影算子。

**κ_s ≫ 1 時：**

x̂ ≈ μ̂_s + P⊥r/m_s + O(‖r‖²/m_s²)

因此

1 − cos(x, y) ≈ ‖P⊥(r_x − r_y)‖² / (2·m_s²)

**C：**

1 − cos(r_x, r_y) = ½‖r̂_x − r̂_y‖²

### 2.2 「移除共同成分」不是 C − cos 的完整描述

當 κ_s ≫ 1 時，cos 在一階**已經**消去 μ_s。此時 cos 近似於 residual 在 μ⊥ 上的 **Euclidean** kNN，只多乘一個序列常數 1/(2m_s²)。C 與 cos 實際的差異有四項：

| 編號 | 差異 | 方向 |
|---|---|---|
| **D1** | **residual 範數不變性**：C 丟掉 ‖r‖，cos 保留它 | 背景 ‖r‖ 異質時，C 可能減少「高範數正常 token」造成的假警報。異常主要表現為 ‖r‖ 突增時，C 可能丟失訊號 |
| **D2** | **平行於 μ 的 residual 成分**：C 保留，cos 在一階丟掉 | 方向不定 |
| **D3** | **跨尺度權重**：`fuse` 直接平均原始距離 | cos 下各尺度距離量級約為 E‖P⊥r‖²/m_s²，所以 κ_s 小的尺度主導融合。C 下三個尺度都在角距離量級，權重較均等 |
| **D4** | **κ_s ≈ 1 時**兩者混合 | cos 含 μ·r 的交叉項 |

當 κ_s → 0 時，cos → C，差異消失。所以 C − cos 的效果必然依 κ_s 而定。

**κ 尚未在真實 token 上量過。** 已知的只有 LW shrinkage 中位數 0.0006–0.0024、條件數比合成高 1–3 個數量級（`MG0_RESULT.md`）。這些數字不等於 κ，所以 D1–D4 中**哪一項**造成 NAB 的 +0.08，目前**無法辨識**。

### 2.3 代數近似的純亂數檢查

**設定：**
- D = 896；μ 為隨機方向。
- r ~ N(0, I)，並逐列乘上 lognormal(0, 0.5) 範數，模擬異質範數。
- 400 × 50 對距離；seed 0。

| κ | Spearman(1 − cos, 近似式) | 中位數比值 (1 − cos)/近似式 |
|---|---|---|
| 1 | 0.9845 | 0.430 |
| 10 | 0.9992 | 0.855 |
| 100 | 0.9999 | 0.985 |

κ ≥ 10 時近似式成立。這只驗證代數，不涉及 CLIP。

## 3. Global vs local 中心；中心化與 L2 正規化的順序

| 中心 | 去除的成分 | 風險 |
|---|---|---|
| **global μ_s**（本次的 C） | 序列層級的共同方向（CLIP cone／anisotropy 類） | transductive，含異常；異常比例低時偏移小，但事件密集的序列偏移較大 |
| per-position 均值（PaDiM 式的位置中心） | 位置嵌入與固定網格的共同成分 | 本次**未**測。`pairdist` 本身與位置無關，兩者的交互作用不明 |
| per-window 均值（local） | 窗口層級的 level／shape 共同成分 | 可能把 level-shift 型異常本身中心化掉，與 NAB 的事件型態衝突 |
| kNN-local 中心（Hara et al. 2015 的 localized centering） | 局部密度造成的 hub | 文獻已有，屬 hubness reduction |

**順序：** C 是「先減 μ、再 L2」。若反過來（先 L2、再減 μ̂），就不會得到 D1 的範數不變性。

## 4. 已提交證據中可以反駁或限制 H-C 的部分

1. **A3 上 C − cos 為負：** VUS −0.0308 [−0.0544, −0.0129]，28/71。但 M1 −0.0083、M2 −0.0004，CI 都跨 0。C 在 A3 傷害的主要是 VUS（區間容忍），不是零容忍的點定位。任何主張「C 普遍有益」的說法都被這一點否定。
2. **NAB 內效應不均：** NABDEV +0.1393（n = 11，含人工序列）明顯大於 NABU +0.0611。效應可能集中在人工或同源子群。
3. **Wcos − C 在 NAB 為 −0.0738：** 中心化之後再全維白化有害。這與「低變異方向被放大 √cond 倍」相容，但未檢驗。
4. **WcosR64 > C（NAB），但 A3 最差：** 丟掉 832 個低變異方向在 NAB 有利。這與 D1–D3 及 rank 選擇混雜，又是事後臂，不能用來支持 C。
5. **M-G0 尾端擾動：** C 在 NAB 17/45、A3 14/100，多於 Wcos。C 確實改變了高分位置，但擾動多不代表有益。

## 5. 相關文獻與新穎性不足之處

| 文獻 | 與 C 的關係 |
|---|---|
| Suzuki, Hara, Shimbo, Saerens, Fukumizu, *Centering Similarity Measures to Reduce Hubs*, EMNLP 2013, pp. 613–623 | **直接先例**：把原點移到資料重心，以減少 kNN 的 hub |
| Hara et al., *Localized Centering: Reducing Hubness in Large-Sample Data*, AAAI 2015, pp. 2645–2651（doi 10.1609/aaai.v29i1.9629） | 指出 global centering 對大樣本型 hubness 無效，並提出 local 中心。正是 §3 的 global vs local 問題 |
| Mu & Viswanath, *All-but-the-Top*, ICLR 2018 | 去除共同均值與前幾個主方向的 embedding 後處理 |
| Ethayarajh, EMNLP 2019 | contextual embedding 的 anisotropy |
| Su et al., BERT-whitening, 2021 | 中心化＋白化用於 cosine 檢索。白化並非總是有益，與本次 Wcos − C 一致 |
| Liang et al., *Mind the Gap*, NeurIPS 2022 | CLIP embedding 的 cone effect：共同方向強 |
| Darcet et al., *Vision Transformers Need Registers*, ICLR 2024 | ViT 有高範數 artifact token，與 D1 相關 |
| Mahalanobis PatchCore（2605.27748）、WAND（2609.03826） | 已列於 `MG0_PROTOCOL_v1.md` §6 |

**本輪的核對範圍：** 只用 web 核對了前兩篇的書目（作者、會議、頁碼、DOI）。其餘五篇引自記憶，**未在本輪核對原文**。若要引用到論文中，須逐篇核對 PDF。

**新穎性判斷：** 單純的 C 是標準的 embedding 前處理與 hub 抑制。無論「中心化＋kNN」還是「中心化＋白化＋cosine」都有直接先例，所以 **C 本身不能當作方法貢獻**。

可能剩下的貢獻只有**診斷性**的一點：在 rendered-TS、transductive memory 的設定下，指出 ViT4TS 的 raw cosine 何時受共同成分與範數異質性支配。即使這一點成立，貢獻也偏弱。

## 6. 唯一可否證假說與 pre-label 適用條件（提案，未執行）

**H-C1（residual 範數異質性）：**
C 相對 cos 的增益主要來自 D1。
- 正常背景的 residual 範數愈異質，C − cos 愈大；
- 異常主要表現為範數突增、而背景範數穩定的序列（A3 型），C − cos ≤ 0。

**適用統計量（label-free，在讀標籤前逐序列算）：**
η = 尺度 P 下，各窗口「位置中位數 log‖x − μ_P‖」的 IQR。取窗口內中位數是為了降低少數異常 token 的影響。

**事前預測：** 在新 family 上，以 η 的 family 內**中位數**分成兩半（不調門檻）。

Δ_hi − Δ_lo > 0，其中 Δ = VUS(C) − VUS(cos)；M1 同向報告。

**否證條件（任一成立即否證 H-C1）：**
- **F1：** Δ_hi − Δ_lo 的 95% CI 上界 ≤ 0。
- **F2：** 機制對照臂 N 的效果不像 C。N 只做 D1、不做 D2／D3：u = (μ_s + s̄·r̂)/‖·‖，其中 s̄ 為該序列、該尺度的常數平均 residual 範數。若 N − cos 與 C − cos 的相關 < 0.5，或 N − cos 的 CI 含 0 而 C − cos 不含，表示 D1 不是主因。
- **F3：** 若 κ_P 的 family 中位數 < 1，D1 不適用，H-C1 不可檢驗（記為 `NOT_TESTABLE`，而不是成功）。

**限制：**
- η 的門檻不得用已讀的 NAB／A3 來調。在 NAB／A3 上計算 η 與 κ 只能作描述，因為它們的 Δ 已知。這一步本身也需另行授權。
- 不疊加新的「中心化＋kNN 融合」公式。N 只是機制對照，不是方法候選。

## 7. 狀態

| 項目 | 狀態 |
|---|---|
| H-C1 | 研究候選，**未封存、未執行** |
| M-G2 | 維持 `CONFIRM_BLOCKED_NO_UNSEEN_FAMILY` |
| 進入條件 | owner 指定真正未讀的 family，並另行授權 |
| 授權 | 本文件不授權任何執行 |
