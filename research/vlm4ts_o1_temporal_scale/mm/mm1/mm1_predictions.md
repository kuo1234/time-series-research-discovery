# MM-1 預測封存（ad-hoc，owner 2026-10-31 核可「Step 0＋合成測試」；在任何 MM-1 分數產生前寫定）

範圍：只用合成序列（mm_gen.py，seed base 20261031）與已讀 DEV 序列 A3 TS2/TS4 的 parity。真實資料只做不讀標籤的週期掃描（A3 100、Art 6、AdEx 5）。全部屬探索性，不構成 confirm。

## 固定設定
- w240／s60，ViT-B-16-plus-240 laion400m_e31，FIXED harmonic（isin(idx)），3 尺度 /3 融合，stitch agg 0.25；所有 arm 共用同一份 token cache（每條序列只 encode 一次）。
- 主要指標：point AUPRC（raw 與 EWMA span = max(1, int(0.01T)) = 16），各格 5 個 seed 平均；配對差以 seed 為單位 bootstrap（10,000 次，seed 20261031）。
- 機制指標：CLEAN 序列的背景分數平均（同一 arm 跨背景比較），以及異常序列的 z-gap = (事件內平均 − 正常段平均) / 正常段 SD。
- 背景：1 相位 = P30、P60；多相位 = P40、P120（2）、P80（4）、P100（5）；AR = 無週期。

## 預測與判定
- H1（相位混合存在）：CLEAN 背景比值 M0 / PHO_med，在多相位背景至少 3/4 個 > 1.05，在 1 相位背景兩個都落在 [0.97, 1.03]。不成立 → 相位假說在機制層級不成立，M4 線停止。
- H2（相位混合影響偵測）：多相位背景上 AUPRC_ewma(PHO_med) − AUPRC_ewma(M0) 的平均 > 0，且 95% CI 不含 0；1 相位背景上 |差| < 0.02。H1 成立但 H2 不成立 → 混合存在但不影響偵測，M4 不進真實資料。
- H3（週期估計夠用）：|AUPRC_ewma(PH_med) − AUPRC_ewma(PHO_med)| 平均 < 0.02。
- H4（重疊窗口自我匹配）：SPIKE R=1 上 AUPRC_ewma(AP_k1_self) − AUPRC_ewma(AP_k1_ovl) ≤ −0.10。
- H5（重複異常 masking）：SPIKE 上 [AP_k1_ovl − M0] 在 R=12 時 < 0，且 (R=12 的差) − (R=1 的差) < 0。
- H6（自身污染可忽略）：每個 type 的 |AUPRC_ewma(M1) − AUPRC_ewma(M0)| 平均 < 0.01。
- H7（論文 all-pairs，方向性）：多相位背景上 AP_med_self ≥ M0（平均差 > 0）。
- 真實資料範圍（Step 0b，描述性）：已讀序列中「有週期（acf_h ≥ 0.3）且 n_phases ≥ 2」的比例 < 20% → M4 即使通過 H1–H3，適用範圍也標為窄。

## 不做的事
- 不讀任何真實資料的標籤；不調 k、tol、門檻；不改 renderer、context length 或 focus fraction。
