# Issue #65 — ViT4TS 單點異常資訊瓶頸：研究診斷與路線裁決

> **修訂通知（2026-11-07，append-only）：** Reviewer（PR #66 comment 6702468004）判定 `DIAG_READOUT_PRIORITY_ACCEPTED_WITH_SCOPE / RO1_PROTOCOL_REVISION_REQUIRED / NO_RO1_EXECUTION_AUTHORIZED`。本文的「上限／ceiling」、C1 的解讀、A2／A3 與 AUDIT 比較的措辭，以 [`I65_REVISION_1.md`](I65_REVISION_1.md) 勘誤 E1–E6 為準。§9 的 RO-1 v1 作廢，改由 [`RO1_PROTOCOL_v2.md`](RO1_PROTOCOL_v2.md) 取代（未封存、未授權）。以下原文保留不改。

> **性質：** 研究診斷（docs＋最小 CPU 合成）。依 Issue #65 授權：repo／文獻唯讀、已提交結果唯讀核對、有界 CPU 純合成。
> **本次做了：** 讀 repo（`main` 6417bed、`research/ram-design-review` 78a99e9、`research/ppm-patch-phase-memory` 2cfeeb6、`research/cpd-conditional-phase-density` 7c3c8bd）與上游 VLM4TS `0be0fc5`（5 個檔案 sha256 與 `gx_geometry/sources/SOURCE_MANIFEST.json` 相符）；重算已提交 CSV 的分組平均；P0-C 純合成 CPU 診斷（宣告先於執行，見 `p0c/`）。
> **沒有做：** 0 CLIP 載入、0 encode、0 GPU、0 新真實資料、0 新標籤讀取、0 token cache 讀取、0 kuo 存取、0 VLM API、0 訓練；沒有改任何 sealed 檔、主線 scorer 或 PR #62／#64。
> 所有真實資料數字都來自**已讀**資料（A1/A2/A3/A4/NAB/SMD），只能用來生成假說。

## 0. 結論

**裁決：`DIAG_READOUT_PROBE_PROPOSED`（屬 Issue 的 `DIAG_RENDERER_OR_READOUT_PROBE_PROPOSED`，具體是 score→point 讀出）。shallow 不優先；memory 是條件式的下一步；renderer 解析度不是獨立的第一瓶頸。**

1. **「點異常」不是一個族群。** 同一條 ViT4TS 管線在 Yahoo A2（點異常為主）VUS-PR 0.844，高於 |diff| 0.656 與同管線的原始像素 PIX 0.600；在 A3 卻只有 0.440，遠低於 |diff| 0.903（§3.2）。所以「CLIP 丟失點異常資訊」不是普遍事實。
2. **Issue 指定的目標族群在 A3 不存在。** AUDIT-2 PH2 在 A3 上，只用局部斜率就得到序列內 patch AUROC 1.000。也就是說，A3 沒有「形狀像正常陡峭轉折」的尖峰。這個族群的瓶頸無法用 A3 辨識，只能用合成資料，或 A2 這類斜率不足的資料族。
3. **讀出 operator 本身設下上限，而且與特徵無關（P0-C C2／Addendum 1–2，模型無關）。** 給一個理想 patch 偵測器（只有事件 stroke 所在的 patch 有分數），上游的 L／M harmonic、融合、bilinear、top-60 與 stitch 會把 1 點事件擴散成：P-only FWHM 20 點、融合 27–30 點、L 尺度 43–48 點。這超過 A3 VUS 的最大容忍 ±12 點。在 w240 下，這個理想偵測器的上限為：
   - 零容忍逐點 AP：上游 ORIG 讀出 0.034–0.080、FIXED 0.19–0.20、P-only 0.21；
   - VUS-PR：ORIG 0.34–0.57、FIXED 0.72–0.75、P-only 0.77。
   
   同樣的理想偵測器不經讀出（`DIFFLIKE`）的 VUS 是 0.93。
4. **G1 的 w28 增益，量級可以完全由讀出幾何重現。** 讀出擴散固定在**像素**上；w28 是 8.6 px／點，同樣的擴散只剩約 5 點。理想偵測器＋ORIG 讀出的零容忍 AP 上限（s = 0.01）是 w240 0.058、w28 0.324。G1 sealed 實測（M1）是 0.065 → 0.310。這表示 G1 的 +0.245 **不需要**「CLIP 在短窗看得更清楚」就能出現。這是充分性論證，不是因果證明；G1 的 sealed 判定 `G1_CONFIRM_PASS` 不變。
5. **A3 在讀出之前也有損失。** 真實 A3 的 FIXED VUS 0.440 只有理想上限（約 0.73）的六成。AUDIT-2 的同 patch 比較也指向同一處：監督式 token probe 0.955，ViT4TS 自己的無監督 M0 patch 距離只有 0.750。兩層（讀出、patch 層級的 memory／metric）都在約束 A3。差別在於讀出是**已經被模型無關地證明**的上限，patch 層的原因仍未辨識。
6. **唯一下一步（§9，只是 protocol，未執行）：** RO-1。在固定的已快取 A3 token 與固定的 M0 memory 上，只替換讀出：把 bilinear 時間擴散換成 image-guided、最大值保持的 sub-patch 銳化（R_INK），並對照同等強度但位置打亂的 placebo（R_SHUF）。0 encode、純 CPU、約 30 分鐘。若真實資料上 R_INK 沒有效果，讀出就不是真實資料的約束，下一步改為 memory／metric probe。

## 1. 來源與精確 SHA

| 項目 | 來源 | SHA／位置 |
|---|---|---|
| 上游 | ZLHe0/VLM4TS | `0be0fc57112debc488b646202884547465d4a0fa`；`preprocess.py` ea28f2da…、`draw_image.py` 7838a40d…、`model_utils.py`、`vision_inference_subproc.py`、`evaluation_utils.py`，5/5 與 manifest 相符 |
| repo main | kuo1234/time-series-research-discovery | `6417bedea6156dceb2b442a183feeccc97903401` |
| RAM／AUDIT | `research/ram-design-review` | `78a99e9a4c26326baef333f2af514c9a23ef62de` |
| PPM（PR #62） | `research/ppm-patch-phase-memory` | `2cfeeb67b0936367f49dd9fa790bc77e305bca09` |
| CPD（PR #64） | `research/cpd-conditional-phase-density` | `7c3c8bd1e9512cd4306c3a7034c15bda3bcfefec` |
| E-ENC 逐序列 | `main:research/vlm4ts_o1_temporal_scale/e_enc/results/ee_per_series.csv` | sha256 `6ede2a71…28bd` |
| E-CONFIRM 逐序列 | `main:…/e_confirm/results/ec_per_series.csv` | `vus_win`、AP/VUS 欄 |
| E-LAYER A | `main:…/elayer/resultsA/elayer_A_per_series.csv` | A3：A0 0.4404、PONLY 0.4955、DIFF 0.9027、ORIG 0.3762、CHRONOS 0.8808（本次重算） |
| G1 confirm | `main:…/g1/results_confirm/G1_CONFIRM_RESULT.md` | 協定 `f1cb20a`；M1 A 0.0650、B 0.3101 |
| AUDIT-1／AUDIT-2／PH1／PH2 | `ram:research/ram/upstream_audit/…` | AUDIT-2 程式 `2c1da66`、PH1 宣告 `eebd03b`、PH2 宣告 `06e11b5` |
| TSB-AD VUS | 本地 tsb-ad 1.5 | `evaluation/metrics.py` sha256 `13957d15…094d`（與 repo 釘選值相同） |

## 2. Dataflow 與會重分配局部訊號的操作

完整的逐行表見 `ram:…/CLIP_SCORE_FAILURE_LOCALIZATION_AUDIT.md` §1，本文不重複。下表只列出會改變**時間上局部性**的步驟：

| 步驟 | 對 1 點事件的作用（w240） | 證據 |
|---|---|---|
| 整條序列 detrend＋min-max、ylim(0,1) | 高尖峰決定值域，正常段被壓扁；窗口內**不**重新縮放 | 上游 `preprocess.py` L20–47、L179–183 |
| 1 點 = 1 px，linewidth 1 pt（約 1.4 px） | 1 點尖峰與 2 點脈衝只差約 1 px 寬 | P0-C C1 |
| 16×16 patch | 時間粒度 16 點 | conv1 stride 16 |
| 全窗 self-attention | token 帶長距離 context（E-CTX：drift 0.18·Ḡ，C0 為 0） | PR #53 |
| L 3×3、M 2×2 在 token 空間平均 → harmonic 回投 | 擴散到 ±2／±1 個 patch column | P0-C C2：L-only FWHM 43–48、M 31 |
| ORIG `isin(idx+1)` | L／M 左移 1 patch（理想偵測器峰值偏移 −9 點，OR） | Addendum 1；E-ALIGN／PR #61 |
| bilinear 15→240 | patch 內再擴散；P-only FWHM 20 | C2 |
| top-60 列平均 | 垂直方向；AUDIT-1 在 A3 無法辨識（E = 208） | AUDIT-1 |
| 4 窗 stitch 平均 | 4 個相位不同的 patch 格線平均，展寬並平滑 | C2 |

## 3. 已有證據能回答什麼、不能回答什麼

### 3.1 可以從現有證據得到的

| 問題 | 答案 | 來源 |
|---|---|---|
| A3 事件在 token 裡線性可解碼嗎？ | 是（序列內 0.935）；但只用斜率就是 1.000，像素 CNN 0.981，CLIP_HGB 0.955 | AUDIT-2 PH1／PH2 |
| A3 上 token 有超出斜率的事件資訊嗎？ | 沒有證據（天花板，`PH2_SLOPE_SHORTCUT_SUFFICIENT`） | PH2 |
| A3 上 memory 政策能修嗎？ | 增量小：OEWK +0.0146、PPM +0.024、PH +0.04；k／phase／RXF 都不改變 A3 結論 | MM-D、PR #62、MM-2 |
| 較淺層有用嗎？ | A3 B6 +0.030（探索），未讀 SMD 上 B6 −0.050（HARM） | E-LAYER |
| L／M pooling 有代價嗎？ | A3 PONLY − FIXED +0.055；NABDEV −0.066 | E-LAYER A |
| 預訓練 CLIP 比像素有用嗎？ | 整體是（Z：FIXED − PIX +0.140）；**A2 點異常也是**（+0.244，下節） | E-ENC |
| w28 有用嗎？ | A3 M1 +0.245（confirm）；NAB guardrail 失敗 | G1 |

### 3.2 本次從已提交 CSV 重算的跨族對照（描述性）

`ee_per_series.csv`（E-ENC）、`ec_per_series.csv`／`elayer_A_per_series.csv`（E-CONFIRM／E-LAYER）的 VUS-PR macro 平均：

| 族 | n | 每 240 點的標籤點（中位） | FIXED | PONLY | PIX | DIFF | CHRONOS |
|---|---|---|---|---|---|---|---|
| Yahoo A2 | 100 | 0.68 | **0.844** | 0.873 | 0.600 | 0.656 | 0.950 |
| Yahoo A1 | 67 | 1.68 | 0.535 | 0.553 | 0.367 | 0.558 | 0.591 |
| Yahoo A3 | 100 | 1.43 | 0.440 | 0.495 | — | **0.903** | 0.881 |
| Yahoo A4 | 100 | 1.29 | 0.268 | — | — | 0.689 | — |

- A2：FIXED − DIFF = +0.188 [0.152, 0.218]（92/100）；FIXED − PIX = +0.244 [0.169, 0.323]；FIXED − CHRONOS = −0.106 [−0.141, −0.076]；PONLY − FIXED = +0.029。
- E-ENC 的 POINT 層（n = 89，大多是 A1/A2）：PIX − FIXED = −0.244 [−0.332, −0.159]。E-ENC 報告中「X 的 POINT 層 PIX > FIXED」只有 n = 7，**不能**代表點異常的一般情況。
- 族內密度與（FIXED − DIFF）的 Spearman：A3 −0.28、A2 +0.30，方向相反。密度不是一致的解釋。

**讀法：** 在斜率**不足以**判斷的點異常族（A2），CLIP 管線勝過 |diff| 和像素，但輸給 forecasting residual（Chronos）。在斜率完全足夠的 A3，CLIP 管線輸給 |diff|。Issue 擔心的「尖峰像正常陡峭轉折」這種情況，在現有證據裡是 vision **相對較強**的地方，不是最弱的地方。這只是跨研究、已讀資料的描述，A2 與 A3 在密度、週期、雜訊、標籤生成方式上同時不同。

### 3.3 仍不可辨識的

- 「slope-matched 尖峰」在 CLIP token 裡是否可分：A3 無此族群；A2 沒有 token cache，也沒有 stroke-level 標籤契約。
- A3 讀出之前的損失（0.955 → 0.750）來自 memory 參考、距離度量，還是無監督本身：OEWK／PPM 的 patch 層級 AUROC 從未計算。
- G1 增益中「CLIP 解析度」與「讀出時間寬度」各自的作用：本次只證明讀出寬度**足以**產生同量級，沒有排除前者。

## 4. 競爭假說（相互排除的預測）

| 代號 | 假說 | 預測 | 目前證據 |
|---|---|---|---|
| H-R | Renderer：1 px／點讓尖峰與正常脈衝在像素上不可分 | 提高 px／點會提高 event-vs-pulse 對比 | C1：h = 3 為 `RENDER_WEAK`（CNR 1.29），h = 1 在每個 w 都 `RENDER_COLLAPSED`；提高 px／點**不**單調改善（雜訊也一起放大）。對 A3（斜率足夠）則像素 CNN 0.981，像素沒有丟失 |
| H-T | CLIP 深層 attention 抹平點資訊（shallow 假說） | 淺層 token 對點異常較好；CLIP < PIX | A3 B6 僅 +0.03 且 SMD HARM；A2 上 CLIP ≫ PIX；PH2 沒有超出斜率的資訊（天花板）。**證據偏反對** |
| H-M | Token → memory／metric 遮蔽 | 換參考或度量能提高 patch 層級分離 | A3 上參考政策增量小；0.955 → 0.750 的落差存在，但混合了監督 vs 無監督。**未辨識** |
| H-O | 讀出（L／M、bilinear、stitch）擴散與位移 | 理想偵測器也受上限限制；換讀出會改變點層級指標 | C2／Addendum 1–2：上限遠低於 DIFF-like；PONLY 真實 +0.055；G1 量級可由上限重現。**模型無關地成立** |
| H-D | 每窗事件密度／memory 組成 | 降低密度會改善 | A2 較稀疏而好，但族內相關方向相反；MM／RXF 對 A3 無效。**弱** |

## 5. P0-C 結果（CPU、純合成、0 模型）

宣告：`p0c/P0C_DECLARATION.md`（sha256 `796063f1…b4b5`，在執行前寫成）。本地 matplotlib 3.11.2 與 kuo 3.10.7 不同，只依賴幾何量級。兩次工程修正（multiprocessing 的 makedirs race、縮排）不改設計，記在 `out/p0c_result.json`。

**C1 Renderer 可分性（每格 200 對；CNR = 事件 vs 同族正常結構的 ink 差 ÷ 只重抽雜訊的 ink 差）**

| 族 | h | w240 | w60 | w28 |
|---|---|---|---|---|
| PULSE2 | 3 | **1.29 WEAK**（34% ≤ 1） | 1.95 WEAK | 1.48 WEAK |
| PULSE2 | 1 | 0.46 COLLAPSED | 0.73 COLLAPSED | 0.62 COLLAPSED |
| PULSE3 | 3 | 2.18 WEAK | 2.16 WEAK | 1.66 WEAK |
| EDGE | 3 | 2.21 WEAK | 1.57 WEAK | 1.20 WEAK |
| PULSE3／EDGE | 1 | 0.78／1.73 | 0.88／0.99 | 0.80／0.78 |

主格（PULSE2、h = 3、w240）= `RENDER_WEAK`。CNR 是 L1 ink 量，不是任何偵測器的表現，所以「WEAK」不代表資訊不存在，只代表它和雜訊造成的像素變化同量級。

**C2 讀出點擴散（96 個相位；理想偵測器 b = 0.1、a = 0.1）**：P_ONLY FWHM 中位 20 點、FUSED_MEAN 27、FUSED_OR 29.5、M_ONLY 31–32、L_ONLY 43–48；峰值偏移 ≤ 4 點；FUSED 的非零支撐 108 點。判定 = `READOUT_BROADENS_BEYOND_TOLERANCE`。依宣告的映射，C1 = WEAK 與 C2 = BROADENS 屬於「其他組合」，照實回報。

**Addendum 1／2（事後，執行前另外宣告；描述性）。** K = 10 個孤立事件，24 條序列，s = 0.01。

| 讀出 | w | FWHM（點） | 零容忍 AP 上限 | VUS-PR 上限 | 真實 A3（已提交） |
|---|---|---|---|---|---|
| ORIG（上游未修正） | 240 | 32–36 | 0.036–0.080 | 0.34–0.57 | AP 0.066；VUS 0.376；G1 M1 0.065 |
| FIXED 融合 | 240 | 27–29.5 | 0.19–0.20 | 0.72–0.75 | AP 0.116；VUS 0.440 |
| P_ONLY | 240 | 20 | 0.21 | 0.77 | AP 0.133；VUS 0.4955 |
| ORIG | 28 | 5 | 0.31–0.34 | 0.88–0.89 | G1 M1 0.310 |
| FIXED 融合 | 28 | 5 | 0.62–0.71 | 0.93–0.95 | — |
| 不經讀出 DELTA／DIFFLIKE | — | — | — | 0.86／0.93 | DIFF：AP 0.559；VUS 0.903 |

![讀出點擴散與上限](fig_readout_ceiling.png)

圖：(a) 理想 patch 偵測器經上游讀出後的時間響應（w240，96 個相位的平均，各自正規化到峰值 1；灰帶為 A3 VUS 的最大容忍 ±12）。(b)(c) 藍色橫條 = 理想偵測器上限（OR／MEAN 兩個邊界；P only 沒有邊界），紅點 = 已提交的真實 A3 數字（w28 紅點為 G1 confirm 80 條的 M1）；虛線 = 真實 |diff|。

## 6. 什麼證據能區分「真正的 point-event 資訊」與捷徑

| 捷徑 | 為什麼會假裝成事件訊號 | 必要的區分證據 |
|---|---|---|
| Slope shortcut | A3 事件斜率完全可分 | 在**同一批** patch 上比較「斜率／GEO」與「斜率＋特徵」的增量（PH2 已做，天花板）；或改用 slope-matched 族（C1 的 PULSE2／EDGE），讓 SLOPE 的 AUROC 依構造接近 0.5 |
| Render artifact | 外框、markersize、ink 擴張使前景遮罩飽和（AUDIT-1 E = 208） | 同背景、同雜訊的雙胞胎渲染（C1），以 CNR 對照雜訊重抽 |
| Selection geometry | 正負例由不同幾何規則選出 → 像素 probe null 0.681 | 正負例用同一 stroke 規則（AUDIT-2 A3 修正） |
| Series prevalence | 合併 AUROC 被序列類型混淆（CLIP null 0.615） | 序列內 AUROC（PH1） |
| Reference effects | 參考集大小改變距離分布 | cardinality-matched 隨機排除（MM-D／RXF） |
| **Readout ceiling（本次新增）** | 指標變化可能只是讀出寬度改變，與特徵無關 | 理想偵測器上限；任何「w 更短／層更淺變好」的主張都要先對照它 |

## 7. 先例與新穎性

- **Patch 圖粗糙、必須上採樣**是影像 AD 的標準問題：PatchCore／AnomalyDINO 用 bilinear 加 Gaussian（σ = 4）；CLIP 類 zero-shot 方法常被指出 anomaly map 粗糙，並用 SAM 等分割做細化（例如 PSMP-CLIP，需訓練）。
- **時間解析度受影像輸入解析度限制**：ITF-TAD（2408.14756）明說可達的時間解析度等於影像輸入解析度。2026 的 VLM TSAD 工作（2605.30344）也指出異常附近的有效視覺解析度比影像解析度本身重要。
- VLM4TS 原文說窄尖峰可以在 patch 解析度被定位，並把 w28 的增益解讀為 resolution–context dilemma。
- Guided／joint bilateral upsampling、guided filter 是既有的影像導引上採樣方法。
- **可能的增量（搜尋非窮盡）：** 在 rendered-TS ViT 管線中，以模型無關的理想偵測器量出讀出 operator 的時間響應上限；證明 G1／附錄 w28 的增益量級可由「固定在像素上的讀出寬度」重現，因此修正「解析度讓 CLIP 看清尖峰」的解讀。這是測量與解讀上的貢獻。R_INK 本身只是已知導引上採樣的應用，不能宣稱 operator 新穎。

## 8. 最支持與最反對的路線

- **最支持：讀出（score→point）。** 唯一被模型無關地證明的上限（feature-independent）；它解釋了 PONLY 在點族的增益、PONLY 在 NAB 的退步，也能重現 G1 的量級。可以用固定 token、0 encode 檢驗。主要風險：A3 上 DIFF 0.903 仍遙遙領先，即使成功也只是 ViT4TS 內部的改善；而且任何銳化都可能變成「把斜率注入分數」的捷徑，所以 placebo 與 DIFF 對照是必要的。
- **最反對：shallow-layer feature 融合。** PH2 天花板代表 A3 無法回答；A2 顯示深層 CLIP 已優於像素；B6 在未讀 SMD 上 HARM；C1 顯示在 w240，slope-matched 族的像素對比本身就弱，任何層都受此限制。而且只要讀出上限不變，換層的點層級增益會被上限吃掉（A3 AP：A0 0.116、B6 0.122、B9 0.118）。

## 9. 唯一下一步 protocol：RO-1（只提案，未執行）

**問題：** 在固定的真實 A3 token 與固定的 M0 memory 下，讀出的時間擴散是否**實際**約束 ViT4TS 的點層級表現？

**運算子（全部 label-free，只用影像）。** 對每個窗口 i、pixel column c：s(c) 為上游 FIXED 的 column 值（bilinear＋top-60）；v(c) 為該 column 中 ink > 0.2 的像素數（去掉 2-px 外框）。

- **R_INK：** s′(c) = s(c) · (1 + v(c)) / max_{|c′−c|≤16}(1 + v(c′))。
  - 最大值保持：s′ ≤ s，局部最高 ink 的 column 不變；
  - 只壓低同一 patch 寬度內 ink 較少的 column，不可能把分數抬高到 patch 分數以上；
  - γ = 1、鄰域 16 px，事前固定，不調參；之後照常 stitch 與 align。
- **R_SHUF（placebo）：** 每個窗口內把 v 的 column 順序以固定 seed 打亂，再套同一公式。壓低的量相同，位置錯誤。
- **對照：** FIXED（A0）、PONLY（較簡單的配對替代）、DIFF（不同方法，不是 oracle）。

**資料與前置檢查。**
- 資料：A3 100 條（主要）；NABDEV 11、NABU 34 只作描述性傷害報告。全部是已讀資料，所以只能是 exploratory，`CONFIRM_BLOCKED`。
- token：kuo `mmd_tokens_w240` 145 檔，sha 與 `mm/mmd/out/token_manifest.json` 相符；影像用上游逐位元重繪（與 AUDIT-1 P2 相同）。
- parity：由 token 重建 FIXED，max|Δ| ≤ 1e−6（與 AUDIT-1 P3 相同）。
- CPU 正對照（先在合成資料上跑）：R_INK 的理想偵測器 VUS 上限必須比 FIXED 高 ≥ 0.05，否則 `TECH_STOP`。
- 分數先算完、先雜湊，之後才接上已讀標籤。

**估計量與判定（A3，以序列為 cluster 的配對 bootstrap，10,000 次，95%）。**
- 主要：Δ1 = VUS(R_INK) − VUS(FIXED)。特異性：Δ2 = VUS(R_INK) − VUS(R_SHUF)。

| 標籤 | 條件 |
|---|---|
| `RO_READOUT_BINDING_ON_REAL` | Δ1 ≥ +0.02 且 CI 下界 > 0，**並且** Δ2 的 CI 下界 > 0 |
| `RO_SHARPENING_NOT_STROKE_SPECIFIC` | Δ1 > 0，但 Δ2 的 CI 包含 0 |
| `RO_NO_MATERIAL_EFFECT` | Δ1 的 CI 完全落在 ±0.01 內 → 讀出不是真實資料的約束，下一步改為 memory／metric probe（M-1，另立協定） |
| `RO_HARM` | Δ1 的 CI 上界 < 0 |
| `RO_INCONCLUSIVE` | 其他 |

- 次要（描述）：零容忍 AP 的同一組對比；真實值與理想上限的比例；R_INK − PONLY；NAB 的 VUS 變化。NAB 退步要揭露，**不作否決**（Issue §3：允許單一目標族的增益）。

**成本與邊界。**
- 0 encode、0 GPU；CPU：M0 median memory＋重繪 145 條（AUDIT-1 實測 107 s）＋VUS（145 條 × 5 臂）。單一 job，wall ≤ 30 分，輸出 ≤ 200 MB。
- 不新增資料、不讀新標籤、不改主線 scorer，不把結果寫成方法確認。
- **需要另行授權：** kuo 存取、token cache 讀取、已讀 A3／NAB 標籤的再次使用（Reviewer 審查＋owner 授權）。

## 10. 反方自審

1. **理想偵測器的設定是我選的**（b、a、s、OR／MEAN、stroke 規則 ink > 0.2、事件間距 ≥ 130）。與 G1 的吻合可能有巧合成分。真實 A3 每條 9.5 個事件，有些彼此很近，擴散會重疊；這會讓真實上限更低，不會推翻方向。它是「只標記 stroke patch 的偵測器」的上限，不是任意偵測器的嚴格上界。
2. 真實 ORIG 的 AP（0.066）落在理想上限的區間內，可能代表 A3 尖峰在 patch 層級幾乎被完美偵測，也可能代表模型設定恰好吻合，兩者無法分開。FIXED 的真實值（0.116）低於上限（0.19），這符合「上限」的意義。
3. C1 的 CNR 是像素 L1 量，不是偵測器；小型 CNN 可能利用局部結構。所以「WEAK」不代表資訊消失。
4. A2 與 A3 的對照跨了兩個研究，資料生成也不同。E-ENC 的 harness gate 重現了 E-ALIGN FIXED（max|Δ| = 0），管線相同，但族群差異的原因未識別。
5. R_INK 會把影像上的「垂直 ink 量」（約等於斜率）帶進分數。最大值保持設計可以減輕這件事，但它仍可能是部分的斜率捷徑；所以 R_SHUF placebo 與 DIFF 對照都是必要的，E-HYB／ASH／VG 的「注入 raw 就傷 NAB」先例也要一起報告。
6. A3 已被反覆讀取，任何 RO-1 的結果都只能是假說。

## 11. 檔案

- `I65_DIAGNOSIS.md`（本檔）、`fig_readout_ceiling.png`
- `p0c/`：
  - `P0C_DECLARATION.md`、`P0C_ADDENDUM_1.md`、`P0C_ADDENDUM_2.md`；
  - `p0c_run.py`、`p0c_addendum1.py`、`p0c_addendum2.py`；
  - `SHA256SUMS_*`（執行前與實際執行的 sha；工程修正後的最終 sha：p0c_run `d0b0868b…`、addendum1 `3c3da77a…`、addendum2 `0035517c…`）；
  - `out/`（c1_pairs、c1_summary、c2_psf、c2_summary、c2_profiles、p0c_result.json）、`out_add1/`（a1／a2）、`out_add2/`（a3_vus）。
- 重跑方式：`python p0c/p0c_run.py <VLM4TS@0be0fc5> <SOURCE_MANIFEST.json> p0c/P0C_DECLARATION.md p0c/out 12`；addendum 腳本同樣的參數形式（需要 torch、torchvision、matplotlib、scikit-learn、tsb-ad 1.5）。
