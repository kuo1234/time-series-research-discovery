# CLP-0 — Cross-Layer Predictability & Residual Identifiability Probe（事前宣告，計算前封存）

日期：2026-11-21。性質：**Gate 0.5 機制可辨識性診斷**，不是偵測器、不是 TSAD 增量、不是確認實驗。
執行位置：本機 CPU（kuo 不可連線）；frozen CLIP `ViT-B-16-plus-240 / laion400m_e31`（release 檔 sha256 前綴 `8fb26589`），
上游 VLM4TS `0be0fc5`（`clip_vision.py` sha256 前綴 `4bdedd3c`、`draw_image.py` `7838a40d`，與 PR #76 config 相同）。

## 0. 資料與標籤合法性

* 評估集：PR #76 waveform probe 已提交的 100 張影像（seeds 3001–3020 × width ∈ {0,1,4,16,64}；`inputs.npz`）。
  這是**已暴露的合成 fixture**；擾動位置是生成器的設計常數，不是任何真實資料的測試標籤。
* 擬合集（normal-only）：用**同一生成器公式**的乾淨 base（無擾動），seeds 4001–4200（200 張），全新產生，與評估 base 不重疊。
* 不讀取任何真實資料、任何真實標籤、G2 保留種子 7201–7220、F1 保留種子 8301–8410。

## 1. 技術閘門（先過才看任何量）

* T1 渲染對等：本機重繪 seeds 3001–3020 的 100 張影像，與 `inputs.npz` 逐像素比較；記錄最大差與相異像素數。
* T2 編碼對等：本機 token 重算的 clean/perturbed cosine response maps 與已提交 `response_maps.npz`（B3/B6/B9/B12 shared-LN 與 final）比較，
  max |Δ| ≤ 1e-3 視為通過（CPU vs GB10 浮點差）；B12 shared-LN 與 final 差 ≤ 1e-5。
* 未通過 → TECH_STOP，記錄並不報告任何下列量。

## 2. 表示與映射（全部只用擬合集 normal tokens 擬合）

表示（皆為 225 個 patch token、896 維）：`F` = final（過 `ln_post`）；`B6`、`B3`、`B9` = 該 block 輸出套用**同一個** `ln_post`（shared-LN，
消除 E-LAYER 的 LN 混淆）。所有映射均以「同一 token 位置」配對，並先減去擬合集的**逐位置平均**（位置基線）。

* g_ridge(X→Y)：多輸出 Ridge，α 由擬合集內 5-fold（依 base 分組）從 {1e-2,…,1e4}（13 點 log 格）選，只看 normal 重建 MSE。
* 方向：F→B6（候選 A 主方向）、B6→F、B3→B6、B6→B9、B9→F。
* 殘差：R(Y|X) = (Y−μ_pos) − g(X−μ_pos)。

## 3. 事前宣告量

Q1 可預測性：評估集 20 張 clean 影像上的 held-out R²（相對位置基線）。另報 layer-shuffle 對照（X 取另一張 clean 影像同位置）。
Q2 殘差富集（oracle 配對，只作機制量）：對 width w 的配對，在受影響 token 欄的 token 上，
`SNR_X = ||ΔX||₂ / sqrt(E_normal ||X − μ_pos||²)`（分母用評估集 20 張 clean 影像）。比較 X ∈ {F, B6, R(B6|F), PCA_res(B6), RP(B6)}。
  * PCA_res(B6)：同層重建對照——B6 去掉擬合集 PCA 前 k 主成分，k = 使 PCA 解釋變異 ≥ R²_fit(F→B6) 的最小 k（**容量配對**）。
  * RP(B6)：B6 乘固定高斯隨機正交投影到 896−k 維（容量配對隨機控制）。
Q3 可部署 token 分數（無配對）：每個評估 token 的分數 = 與擬合集同位置 token 的 k=3 最近鄰平均 cosine 距離（OEWK 精神的 reference-only 版本），
  正例 = width w 擾動影像中受影響欄的 token，負例 = 20 張 clean 影像的全部 token。報 AUROC 與 AP（逐 width）。臂同 Q2，加 layer-shuffle 殘差。

## 4. 決策規則（事前固定）

* D1：若 R²(F→B6) < 0.20 → 殘差 ≈ B6 本身，候選 A 退化為「B6 的線性變換」，記 `A_DEGENERATES_TO_B6`。
* D2：若 w∈{1,4} 的 SNR(R(B6|F)) ≤ 1.10 × max(SNR(B6), SNR(PCA_res), SNR(RP)) → 無跨層特有富集，記 `NO_CROSSLAYER_ENRICHMENT`。
* D3：若 w∈{1,4} 的 Q3 AUROC 與 AP，R(B6|F) − max(B6, PCA_res, RP) 均 < +0.02 → `NO_DETECTION_INCREMENT_ON_FIXTURE`。
* D1–D3 任一成立 → 候選 A/B 在本 fixture 上 `MECHANISM_NOT_IDENTIFIABLE`（只限本 fixture；不代表真實資料）。
  三者皆不成立 → 只得到「值得做 Gate 1 的機制線索」，**不**構成方法證據。
* 不調 α 格、k、PCA 規則、SNR 定義；不因結果增刪臂。任何事後分析標 POST-HOC。

## 5. 已知限制（先寫）

單一 sinusoid 族、事件置中、無雜訊、固定 y-limits（−2,2）；token 數少（擬合 45,000、評估 4,500）；CPU 與 GB10 數值差；
oracle 配對的 Q2 不是部署量；Q3 是 reference-only kNN，不是正式 transductive OEWK、沒有 L/M/P 讀出。

---
## Amendment 1（2026-11-21，技術閘門通過後、計算任何 Q1–Q3 之前；附加，不改上文）

技術閘門結果：T1 相異像素 0（max |Δ| 0.0）；T2 response map max |Δ|：F 3.41e-4、B3 1.6e-6、B6 2.70e-4、B9 3.00e-4（≤1e-3 通過），
B12 shared-LN vs final 0.0。補充三項上文未定義的實作細節：
1. `R²_fit(F→B6)` 定義為擬合集 5-fold 分組 CV 在所選 α 的 R²（用於 PCA k 配對）。
2. Q3 的 F 與 B6 臂使用未置中的 shared-LN token（與正式 OEWK 的 cosine 一致）；另加 `Fc`、`B6c`（減逐位置平均後的 cosine）作為置中對照，
   因為 R、PCA_res、RP 都在置中空間。D3 的比較對象改為 max(B6, B6c, PCA_res, RP)（較嚴）。
3. layer-shuffle 殘差：B6(影像 i) 配 F(另一個 base 的 clean 影像，同位置；base 依序 +1 循環)，Q1 與 Q3 都報。
