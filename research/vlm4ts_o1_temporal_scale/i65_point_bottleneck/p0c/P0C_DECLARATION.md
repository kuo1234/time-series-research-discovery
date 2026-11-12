# Issue #65 P0-C：執行前宣告（CPU、純合成、0 模型）

> 本檔在執行 `p0c_run.py` **之前**寫成，sha256 記錄於 `out/p0c_result.json`（`declaration_sha256`）。
> 範圍：只用合成序列與上游 VLM4TS `0be0fc5` 的 renderer／讀出程式碼（`draw_image`、`preprocess_time_series`、`patch_scale.make_mask`、`aggregate_anomaly_map`、`stitch_anomaly_maps`、`align_anomaly_vector`，逐字載入、檔案 sha256 與 repo `gx_geometry/sources/SOURCE_MANIFEST.json` 比對）。
> **不載入 CLIP、不 encode、不讀任何真實資料或標籤、不用 GPU。** 本地 matplotlib 3.11.2／Pillow 13.0.0 與 kuo 的 3.10.7／12.0.0 不同，所以像素不保證與 kuo 逐位元相同；本檔結論只依賴幾何量級，不依賴逐位元 parity。

## 為什麼要做（只回答不需要模型就能否證的兩件事）

- **C1 Renderer 可分性（Issue §2 假說 1）。** 在 w240（1 px／點）下，上游 renderer 能不能把「1 點尖峰」與「同高度、同斜率的正常 2 點／3 點脈衝」畫成可區分的影像？若兩者在事件所在 patch 的像素差，不大於「同一尖峰、只重抽背景雜訊」造成的差，則任何 patch-level encoder（不論 CLIP 哪一層）在 w240 都拿不到這個差異，shallow probe 在 w240 沒有意義。
- **C2 讀出 operator 的點擴散（Issue §2 假說 4）。** 給一個**理想 patch 偵測器**（只有包含事件 stroke 的 patch 分數 = 1，其他 = 0），上游 L／M harmonic、(L+M+P)/3、bilinear、top-60、4 窗 stitch、align 會把一個時間點的事件擴散成多寬的時間響應？這是 operator 本身的性質，與特徵無關。L／M 在 token 空間平均，理想偵測器下 pooled token 的分數無法精確定義，所以用兩個邊界模型：`OR`（任一成員含事件 → 1，擴散上界）與 `MEAN`（成員分數平均，線性響應近似）。

**這兩項都不是 CLIP 證據。** 它們只決定下一個 CLIP 實驗該怎麼設計、哪些格子在模型執行前就可預測。

## 設計

**C1。** seed `20261107`。T = 1680；背景 = sin(2πt/24) + 0.3·sin(2πt/168 + φ) + N(0, σ²)，σ = 0.1；每條序列有 14 個**正常**結構（同一族），位置隨機、彼此與事件相距 ≥ 30 點。族：
- `PULSE2`：正常 2 點平台脈衝，高度 h；`PULSE3`：3 點；`EDGE`：正常上升階梯，持續 20 點後回落。
- 事件：1 點尖峰，高度 h，位於 t0。h ∈ {3, 1}（相對於背景振幅 1）。
- 雙胞胎（同背景、同雜訊）：`TWIN_N`＝把事件換成同族正常結構（EDGE 族換成 20 點階梯）；`TWIN_σ`＝保留尖峰，只重抽雜訊。
- 前處理：上游 `preprocess_time_series`（整條 detrend＋min-max），`ylim(0,1)`，plot_params ('-', 1, '*', 0.1, 'black')，240×240、dpi 100。
- 視窗：w ∈ {240, 60, 28}（1、4、≈8.6 px／點），取讓 t0 最靠近視窗中心的那一個。
- 區域 R：映射到點 t0−1…t0+3 的 pixel column，擴張為整個 16-px patch column，全部 15 列。
- 量：`D_N` = Σ_R |ink(event) − ink(TWIN_N)|；`D_σ` = Σ_R |ink(event) − ink(TWIN_σ)|；`CNR` = D_N / D_σ；以及 R 中 event 與 TWIN_N 至少有一個像素差 > 1/255 的 patch 數 `n_diff`。
- 每格（族 × h × w）200 對。

**C2。** 理想偵測器：對每個覆蓋事件時間 t 的視窗，事件 stroke 所在的 patch（patch column = 事件 pixel column t−1…t+1 所在者；patch row = 這些 column 中 ink > 0.2 的列所在 patch rows，去掉 2-px 外框）分數 = b + a，其他 patch = b。上游 harmonic aggregation 遇到 0 分會回傳 0（1/0 → inf），真實距離恆 > 0，所以取 b = 0.1、a = 0.1（與真實 patch 距離的量級相同）；時間響應一律以「減去全背景時的常數 b」後計算。harmonic 用 MM 已驗證等價的 `harmonic_fast`，並在本次再與逐字載入、`isin(idx)` 修正後的上游函式比對（max|Δ| ≤ 1e−9，否則 `TECH_FAIL`）。路徑：`P_ONLY`（P → bilinear → top-60 → stitch → align）與 `FUSED`（上游 L、M 經 FIXED harmonic、(L+M+P)/3）× {OR, MEAN}。t 從均勻相位抽 96 個，讓事件相對 patch 格線的相位均勻。量：時間響應的 FWHM（點）、峰值偏移（argmax − t）、響應 > 0.5·峰值的總點數。對照：A3 的 VUS sliding window 中位數 24（已提交 `e_confirm/results/ec_per_series.csv` 的 `vus_win`；TSB-AD 對每個 buffer 長度 ℓ ≤ 24 把事件向兩側延伸 ℓ/2，最大容忍 ±12 點）。

## 事前判定規則

**C1（每個族 × h × w 一個判定；主判定看 h = 3、w = 240 的 `PULSE2`）**
- `RENDER_COLLAPSED`：median CNR ≤ 1.0（事件與正常脈衝的差不大於雜訊差）。
- `RENDER_WEAK`：1.0 < median CNR < 3.0。
- `RENDER_SEPARATES`：median CNR ≥ 3.0 且 median n_diff ≥ 1。

**C2（主判定看 `FUSED` 的 OR 與 MEAN 兩個邊界）**
- `READOUT_BROADENS_BEYOND_TOLERANCE`：兩個邊界的 median FWHM 都 ≥ 24（≥ 2 × 12 點的最大單側容忍），且 `P_ONLY` 的 median FWHM < `FUSED` 的。
- `READOUT_WITHIN_TOLERANCE`：兩個邊界的 median FWHM 都 ≤ 12。
- 其他：`READOUT_INTERMEDIATE`。

**對下一步的映射（事前固定）**
- C1 主格 `RENDER_COLLAPSED` → w240 上 slope-matched 尖峰的 CLIP probe 在模型執行前就預測為不可辨識；下一步只能是 renderer／時間尺度的反事實（w 或 px／點），不是 shallow layer。
- C1 主格 `RENDER_SEPARATES` 且 C2 = `READOUT_BROADENS_BEYOND_TOLERANCE` → 讀出 operator 本身就足以造成超過評估容忍的擴散；下一步的 CLIP 實驗必須在讀出**之前**（patch 層級）與**之後**（點層級）各量一次，才能區分 token 擴散與讀出擴散。
- C1 主格 `RENDER_SEPARATES` 且 C2 = `READOUT_WITHIN_TOLERANCE` → renderer 與讀出 operator 都不是必要的瓶頸，剩下的只能在 CLIP／memory，需要模型 probe（`NEEDS_MODEL_PROBE`）。
- 其他組合 → 照實回報，不事後改門檻。

## 不做的事

- 不用像素特徵或隨機向量冒充 CLIP token；不報告任何「像素管線的 AP」當作 ViT4TS 的預測。
- 不調參：σ、h、族、區域 R、門檻都在本檔固定，執行後不改；若程式錯誤需修正，修正與理由另記在結果檔，不覆寫本檔。
