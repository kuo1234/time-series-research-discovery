# Issue #91 R3 — 全序列正規化造成的異常遮蔽（anomaly masking）：合成配對實驗

**狀態：PROTOCOL_SEALED_BEFORE_ENCODE**（本檔與程式碼在任何 encode/評分之前提交；結果以後續 commit 追加，不修改本檔）

- 依據：[Issue #91](https://github.com/kuo1234/time-series-research-discovery/issues/91) §4（R3）；E-R5-1 的 E4（「遮蔽未評估」）。
- 授權：Owner 於 2026-11-25 在對話中同意執行 R3，並在完成後與 R6（PR #92）一起 review。不是 Round 6，不修改 #87/#89/#90/#92、main 或任何 sealed artifact。
- 計算：本機 CPU（clipts 環境：torch 2.14.1、open_clip 3.3.0），使用 frozen CLIP ViT-B-16-plus-240 laion400m_e31。權重取自 open_clip GitHub release `vit_b_16_plus_240-laion400m_e31-8fb26589.pt`，sha256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。上游為 VLM4TS @ `0be0fc57112debc488b646202884547465d4a0fa`。0 訓練，不讀任何真實資料。

## 1. 研究問題

在上游 ViT4TS 的同序列（self-reference）記憶下，若序列中有一個強異常，整條序列的 detrend + min–max 會壓縮其他部分的幾何尺度。問題是：較弱的異常會不會因此更難被偵測（masking）？如果會，損失有多少可歸因於正規化參數，而不是強異常本身的其他影響（例如記憶污染、同視窗干擾）？

只有在遮蔽成立並可歸因時，才評估兩個可部署的正規化替代方案（Stage 2）。

## 2. Fixture

**幾何（同上游 CLI 預設）：** 序列長 T = 1440，視窗 240，step 60（window_step_ratio 4），共 21 個 view。Render 採 `preprocess_time_series` 的流程：scipy 線性 detrend，接全序列 min–max，ylim (0,1)，240×240 px、dpi 100，plot params ('-', 1, '*', 0.1, 'black', (0,1))。圖像以灰階 u8/255 擴成 3 通道後送入 encoder，與上游 `draw_image` 的輸出相同（Gate R0）。

**基底生成器**（每個 base seed 用 `SeedSequence([seed, sha256(namespace)])` 決定，所有參數都寫在 `code/r3_common.py`）：

- `AR2`：近共振 AR(2)，x_t = 1.90x_{t−1} − 0.91x_{t−2} + ε，ε ~ 0.025·t₅/√(5/3)，burn-in 500 點。
- `SEAS`：sin(2πt/P₁+φ₁) + 0.35·sin(2πt/P₂+φ₂)，加上線性趨勢與 AR(1) 雜訊（φ=0.7，σ=0.05）。P₁ ~ U[48,144]，P₂ = P₁/U[2.5,4]，趨勢斜率 ~ U[−1,1]/T。
- `RWS`：高斯隨機漫步經長度 9 的移動平均平滑，再加 0.02 倍標準差的白雜訊。

**Seeds：** 每個生成器 10 個 base，seed 為 202611260001–202611260010，共 30 個 base（統計單位）。另有 smoke 用 seed 202611269001，只用來檢查 gate 和計時，不進入任何分析。

**記憶參照庫（REF）：** 每個 base 配一條獨立的正常序列，生成器相同，namespace 為 `ref`，用它自己的正規化 render 21 個 view。

**事件**（位置與符號由 namespace `pos` 決定）：

- R_b 定義為 detrend 後無事件基底的全距（max−min）。
- 弱事件中心 t_w ~ U{560, …, 820}。
  - `SPIKE4`：在 [t_w−2, t_w+2) 加上 ±0.4·R_b，符號隨機。
  - `REV16`：把 [t_w−8, t_w+8) 這 16 點在時間上反轉，振幅不變。
- 強事件 `SPIKE4`，振幅 r·R_b，r ∈ {1, 4, 16}，符號隨機且與弱事件獨立。位置有兩種：
  - NEAR：t_s = t_w + 90，與弱事件共享視窗。
  - FAR：t_s = t_w + 480，不共享任何視窗。

**條件（Stage 1）：**

| 代號 | 內容 | 正規化 |
|---|---|---|
| `W_<type>` | 只有弱事件 | 自身（上游） |
| `WS_<type>_r<r>_<d>` | 弱 + 強（12 種） | 自身（上游） |
| `FULLFIX_<type>_r<r>_<d>` | 同 WS 的數值 | 使用 W 的 detrend 直線與 min/max（oracle：無壓縮，強事件超出畫布會被裁切） |
| `DTFIX_<type>_r16_<d>` | 同 WS 的數值 | 使用 W 的 detrend 直線，min/max 依 WS 重算（只分離 detrend） |

`FULLFIX` 與 `DTFIX` 是**只用於歸因的 oracle**，不可部署。完全相同的圖只 encode 一次（以 u8 bytes 的 sha1 去重）。

## 3. 評分 arm（下游皆為專案的 FIXED 路徑）

- token 與尺度：final-layer patch tokens（225×896）；L/M 用上游 `multi_scale_aggregation(P, 16, patch_scale(240,240))` 聚合；harmonic 回投採 `isin(idx)` 修正版（FIXED）。組合方式為 (L+M+P)/3、nan→0，接 bilinear 240×240，再 `stitch_anomaly_maps(maps, 4, 0.25)`。
- `M0`：同序列 21 個 view 的位置對位 median 記憶（含自身），即上游 FIXED。
- `OEWK`：同序列 V_i = {j : |i−j| > 3}，對每個參照 view 取 0.5·min(1−cos)，再取第 k_eff = min(3, |V_i|) 小的值（= PAPER11 OEWK / AP_k3_ovl）。
- `REF`：獨立正常序列 21 個 view 的位置對位 median 記憶（FIXED 規則）。這是 Issue 要求分開報告的「獨立正常參照」。

## 4. 指標（以 stitched 點分數計算，長度 1440）

- **Neg 集合**（每一對 W/WS 共用）：所有 t 去掉弱事件 ±16 帶，也去掉該配對強事件位置 ±16 帶。W 與 oracle 條件使用與其配對 WS 完全相同的 Neg 集合。
- **主要指標 ER（event rank）**：m_w 為弱事件區間 ±8 內的最大分數。ER = Neg 中分數 < m_w 的比例，等值時以 0.5 計。ER 介於 0 到 1，隨機約 0.5。
- **次要指標 AP**：positives 為弱事件區間（SPIKE4 4 點、REV16 16 點），negatives 為 Neg，標準 average precision。
- **強事件 ER_s**（Stage 2 guard）：同樣定義，positives 換成強事件，Neg 改為排除弱事件帶。
- **描述量**：壓縮比 κ = range(detrend(WS)) / range(detrend(W))；弱事件在 W 與 WS 中的像素高度。

## 5. 判定（Stage 1）

- 配對差 Δ = ER(WS) − ER(W)，以 base 為單位平均。不確定性用 base bootstrap（B=2000，seed 202611260999）。
- **可判讀性（floor）：** 某 arm×type 的 W-only 平均 ER < 0.80 時，該格標 `FLOOR_UNINFORMATIVE`，不參與遮蔽判定。
- **`MASKING_PRESENT_SELF`**：同時滿足以下兩項。
  1. OEWK 在至少一個 type×d 格（r=16）中，mean Δ ≤ −0.05，且 98.75% CI 上界 < 0（對 4 個 OEWK 格做 Bonferroni）。
  2. 同一格中，M0 的 Δ 點估計 < 0，且 OEWK 的 Δ(r=16) < Δ(r=1)（劑量順序）。
  - 否則為 `MASKING_NOT_SHOWN_SELF`。
- REF arm 用同一規則另外判為 `MASKING_PRESENT_REF` 或 `MASKING_NOT_SHOWN_REF`，不與 self 混合。
- **歸因（只針對成立的格）：** recovery = ER(FULLFIX) − ER(WS)。若 mean recovery 的 95% CI 下界 > 0，且 mean recovery ≥ 0.5·|mean Δ|，判為 `NORM_ATTRIBUTED`；否則為 `NOT_NORM_ATTRIBUTED`。detrend 的份額 = ER(DTFIX) − ER(WS)，只作描述。
- **停損：** 若為 `MASKING_NOT_SHOWN_SELF`，R3 在此結束，不執行 Stage 2。

## 6. Stage 2（條件執行：`MASKING_PRESENT_SELF` 且至少一格 `NORM_ATTRIBUTED`）

候選正規化（label-free，可部署）：

- `D1_ROBUSTQ`：先 detrend，再以 q0.005 與 q0.995 線性映射到 [0.1, 0.9]。超出 [0,1] 的部分畫在畫布外，即被裁切。
- `D2_PERWIN`：先做全序列 detrend，再逐視窗 min–max 到 [0,1]。

每個候選都套用到 W、WS（12 種）、S-only（r ∈ {1,4,16}，位置 FAR）與 REF bank。另外 render 自身正規化的 S-only，作為強事件基準。

對每個候選 D 與每格（arm ∈ {M0, OEWK}，r=16）：

- (a) 回復量 = ER(WS,D) − ER(WS,OWN)。
- (b) 無強事件 guard = ER(W,D) − ER(W,OWN)。
- (c) 強事件 guard = ER_s(S,D) − ER_s(S,OWN)，r ∈ {4,16} 平均。

判定為 `D_SCOPED_FIX` 需同時滿足：

1. 在 Stage 1 成立的格中，(a) 的 95% CI 下界 > 0，且 mean (a) ≥ 0.5·|mean Δ|。
2. (b) 的 mean ≥ −0.02，且 95% CI 下界 ≥ −0.05。
3. (c) 的 mean ≥ −0.02。

否則為 `D_NOT_SUFFICIENT`。

Stage 2 與 Stage 1 使用相同的 base，屬探索性比較。任何正向結果都需要在新 seed 或真實資料上另行確認，本協議不涵蓋。

## 7. Gates（任何一項失敗即 `TECH_STOP`，此時尚未計算任何指標）

- **R0**：本研究的 renderer 與上游 `draw_image` 的輸出（×255 四捨五入），在 3 個視窗（每個生成器各 1 個）上像素完全一致；且 R=G=B。
- **G1**：本研究的 `harmonic_fast` 與上游 `harmonic_aggregation` 改成 `isin(idx)` 後的版本相比，max |d| ≤ 1e-9。
- **G2**：M0 arm 與上游 `few_shot` 加 harmonic 加組合的路徑，在 smoke base 的一條序列上 max |d| ≤ 1e-6。
- **G3**：所有 stitched 分數皆為有限值，長度為 1440。

## 8. 預期成本

Stage 1 約 1.4 萬次 encode，Stage 2 約 1.8 萬次，本機 CPU 約每秒 10 張，總計約 1 小時。Smoke 只輸出 gate 結果與計時，不計算任何指標。
