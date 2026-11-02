# SYN-1 預註冊協定：分開檢定「真週期」與「短 lag 持續性」（owner 已核准 SYN1_DESIGN_DRAFT）

**性質**：合成干預的否證測試，檢定 EA-1 的候選假設。不提出新方法；結論不外推到真實資料。依據草案 `syn1_design/SYN1_DESIGN_DRAFT.md`（`c5e8b23`）定稿，與草案不同之處列在第 7 節。

## 1. 程式碼與執行

- 程式碼：`syn1_gen.py`、`syn1_score.py`、`syn1_subpca.py`、`syn1_metrics.py`、`run_syn1.sh`、`syn1_bg_sanity.py`，SHA256 列在 `SHA256SUMS`。
- 上游版本：VLM4TS `0be0fc5`，`model_utils.py` blob `1c2468d…`，checkpoint `f65b63da…`；這些檢查沿用 E-ENC。
- 先跑一次 smoke：`SYN1_SMOKE=1`，只用 1 個 seed，而且 BASE 不同（20261030），**不會用到正式資料的任何一個抽樣**。smoke 只檢查技術面，結果不看判定。
- 正式執行只有一次，以 claim 檔防止重跑。

## 2. 資料（`syn1_gen.py`）

**背景**
- 2×2 格：{SEAS, PERS} × {LOW, HIGH}，T = 12,000，每格 10 個 seed。
- SEAS = sin(2πt/100 + 隨機相位) + σ·AR1(0.8)，其中 LOW 的 σ = 0.3，HIGH 的 σ = 0.7。
- PERS = AR1(φ) + 白雜訊(s²)。φ 與 s² 以解析式配對：在各粗糙度水準下，讓 PERS 的 `acf_peak` 與 `rough` 等於 SEAS 在 20 個校準 seed 上的平均。

**記憶段**：每個（格、seed）抽一條長度 2T 的路徑，前 T 點是測試背景，後 T 點是記憶段 `_MEM`，只給記憶條件 b 使用。

**異常**
- 每個 seed 有 3 個事件起點，所有格、所有異常條件都共用。起點在 [0.3T, 0.9T−240) 之間，彼此至少間隔 500 點。
- 16 種異常條件 = 4 種類型 × 2 種長度 × 2 種幅度：
  - SPIKE：長度 1 或 3，加上 +kσ_bg；
  - LEVEL：長度 30 或 240，加上 +kσ_bg；
  - RAMP：長度 30 或 240，加上從 0 線性升到 kσ_bg；
  - VARB：長度 30 或 240，加上 N(0, (k/2)²σ_bg²)。
- k ∈ {2, 4}；σ_bg 是該測試背景的標準差。

**規模**：每個（格、seed）另有一條乾淨背景 `_CLEAN`。總計 640 條測試序列、40 條 CLEAN、40 條 MEM，共 720 條、141,840 個視窗。

**生成檢查**（`syn1_design.json`，在注入異常前的乾淨背景上量測，10 seeds）：

| 格 | acf_peak | rough | 季節突出度 |
|---|---|---|---|
| SEASLOW | 0.882 | 0.253 | 1.68 |
| PERSLOW | 0.880 | 0.256 | 0.20 |
| SEASHIGH | 0.689 | 0.449 | 1.01 |
| PERSHIGH | 0.690 | 0.448 | 0.15 |

## 3. 方法（`syn1_score.py`、`syn1_subpca.py`）

- **FIXED**（CLIP）、**RVIT**、**PIX**：token 函式與下游管線逐字沿用 `e_enc/ee_arms.py`；RVIT 的權重 seed 與 E-ENC 相同。
- **記憶條件**：
  - a = transductive，與 E-ENC 相同；
  - b = 以 `_MEM` 段所有視窗的 per-position 中位數作為記憶。
- **MEMGATE**（在任何 SYN 序列之前執行）：在 Yahoo A3 TS2/TS4 上，(i) CLIP 路徑與 E-ALIGN 存下的 FIXED 分數 max|Δ| ≤ 1e-6；(ii) `pipeline(P, f, mem=P)` 與 `pipeline(P, f)` 的 max|Δ| 必須等於 0。不通過就終止。
- **SubPCA**：TSB-AD 1.5 Sub_PCA，使用 Optimal HP，輸入先做 MinMax 縮放，與 `ex_baselines.py` 相同。它沒有記憶條件。

## 4. 結果變數（`syn1_metrics.py`）

- **VUS-PR**：TSB-AD `generate_curve(..., window=100, "opt", 250)[7]`。所有合成序列固定 buffer window = 100（見第 7 節）。
- **主變數**：Δ1 = VUS(FIXED_a) − VUS(SubPCA)。先在每個（格、seed）內把 16 種條件等權平均。
- **H-CLIP 變數**：Δ2 = VUS(FIXED_a) − VUS(PIX_a)。
- **次要變數**：
  - Δ1b = FIXED_b − SubPCA；
  - Δ2b = FIXED_b − PIX_b；
  - FIXED_b − FIXED_a（記憶效應）；
  - CLEAN 背景上分數超過 μ+3σ 的點比例（以各方法自身分數為參考，不需要跨方法統一尺度）。

## 5. 判定規則

**主假設的對比**（每個 seed 一個值，n = 10）
- H-PER：PER_LOW = Δ1(SEASLOW) − Δ1(PERSLOW)；PER_HIGH = Δ1(SEASHIGH) − Δ1(PERSHIGH)。依 seed 編號配對；seed 編號相同代表事件起點與異常抽樣相同。
- H-PST：PST_SEAS = Δ1(SEASLOW) − Δ1(SEASHIGH)；PST_PERS = Δ1(PERSLOW) − Δ1(PERSHIGH)。

**檢定**
- 對 seed 做 bootstrap，2000 次，seed 20261029。
- p_boot = min(1, 2·min(P(b ≤ 0), P(b ≥ 0)))。
- 對 4 個 p 值做 Holm 校正，α = 0.05。

**判定**（分別對 H-PER 與 H-PST）
- 兩個對比都 Holm 顯著且為正：`SUPPORTED`。
- 一個顯著為正、一個顯著為負：`INTERACTION`。
- 只有一個顯著為正：`PARTIAL`。
- 只有顯著為負：`CONTRADICTED`。
- 都不顯著：`NOT_SUPPORTED`。

**其他**：H-CLIP 與所有次要變數只回報點估計與 CI，**不作判定**。

## 6. 解讀限制（事先寫定）

- 合成背景只有一種週期（100）與兩個粗糙度水準。結論只適用於這個設計空間。
- 「真週期」與「持續性」是在 `acf_peak` 與 `rough` 上配對，但其他性質（例如分布形狀）沒有配對。
- PERS 的 φ 接近 1，序列可能有長時間的漂移；這是「持續性」本身的一部分，不另外校正。
- 10 個 seed 的 bootstrap 區間偏窄而且粗糙，所以判定之外也一律回報效果量。

## 7. 與草案不同之處

1. 固定 VUS buffer window = 100。若照真實資料的做法用 `find_length_rank`，PERS 的估計週期是任意值，會讓不同格的標註 buffer 不同，造成混淆。
2. 用 SPIKE 長度 {1, 3} 對應長度因子的 {Ls, Ll}。
3. 誤報率改為「CLEAN 上超過自身 μ+3σ 的比例」：各方法的分數尺度不同，自我參照的門檻才能比較。
4. 詳細寫定 smoke 的 BASE 與 seed 隔離方式。
