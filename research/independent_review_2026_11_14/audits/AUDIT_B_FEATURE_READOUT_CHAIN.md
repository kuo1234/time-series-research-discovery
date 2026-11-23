# AUDIT B — CLIP 特徵抽取 / 渲染幾何 / token→時間映射 / L-M-P 聚合與點縫合（唯讀稽核）

審查基準：repo `ef9785b`（PR #76）、e-layer 分支 `origin/research/e-layer-midlayer`、上游 VLM4TS `0be0fc5`（raw.githubusercontent 取得 `src/models/{clip_vision,model_utils,vision_inference_subproc}.py`、`src/preprocessing/{draw_image,preprocess}.py`）。
只用本機 CPU；未碰遠端、未下載資料、未碰 seed 7201–7220、未載入預訓練 CLIP 權重（open_clip 3.3.0 隨機初始化只用來驗證結構）。
分類：CONFIRMED_DEFECT / EVIDENCE_SUPPORTED / UNVERIFIED_HYPOTHESIS。「重算」＝我在 `work/` 以本機 CPU 重跑。

## 0. 範圍與偏離（請先看）
1. 無預訓練權重：所有「token 行為」只來自 repo 已提交的 `results/layer_probe_346e53f/tokens.npz`（4 張 A3 影像、[4,225,896]）與 `results/waveform_probe_v1/response_maps.npz`（1040 張 oracle 配對回應圖）。這些數字是**已提交的遠端 GPU 輸出**，我沒有重新前向。
2. 本機 open_clip 為 3.3.0，遠端為 3.2.0；結構檢查（grid、`ln_post`、CLS、flatten 順序）在 3.3.0 隨機初始化下通過，與 3.2.0 一致性為 EVIDENCE_SUPPORTED（layer_probe 在 3.2.0 上有 `ln_post(B12)=final` 誤差 0 的提交紀錄）。
3. 「閘控上界」那段只有 5 條有標籤的 A3 序列（`real_baselines/aligned_arrays` 內 A3 中有正樣本者），**provisional**。
4. 渲染數字用本機 matplotlib 3.11.2 / Pillow 13.0.0（遠端 3.10.7 / 12.0.0）；我用同一份上游 `draw_image` 重渲染 waveform_probe 的第 1 張，與已提交 `inputs.npz` 逐像素完全相同（max abs diff 0.0, 0 像素不同），所以幾何結論可信，但別的波形上的 anti-alias 灰階可能有 ±1/255 差異。
5. L/M 回投 FWHM（20→29.5）我**沒有**獨立重現，引用 ARCH_dataflow 報告（標 CITED）。

## 1. 端到端資料流（含形狀）
| # | 階段 | 位置 | 形狀 / 行為 |
|---|---|---|---|
| 1 | 預處理（上游） | `preprocess.py:20-49,179-183` | 整條序列 detrend + 全域 min-max；`ylim(0,1)`；窗內不重縮放 |
| 2 | 渲染 | `draw_image.py:114-142`；`preprocess.py:302` | `figsize=2.4in,dpi=100`→240×240；`subplots_adjust(0..1)`、`margins(0,0)`、無刻度；線寬 1pt≈1.389px、marker `*` 0.1pt（不是 draw_image 預設 2）、黑線白底、Agg 反鋸齒；PNG→RGB→`ToTensor` ∈[0,1]，**無 CLIP mean/std**（`clip_vision.py` 把 `preprocess` 丟掉）→ `[n,3,240,240]` |
| 3 | ViT | `clip_vision.py:79-88,127` | `ViT-B-16-plus-240`/`laion400m_e31`，width 896、12 層、14 heads、patch16、pos_emb `(226,896)`；**240 = 原生解析度，grid 15×15，沒有位置編碼內插**（重算：`v.grid_size=(15,15)`、`positional_embedding.shape=(226,896)`，記憶庫與查詢走同一函式）。`output_tokens=True`、`final_ln_after_pool=False`→`ln_post` 套在全部 token，再丟 CLS，**不乘 `proj`**→ `[n,225,896]`（重算：`ln_post(B12 輸出)[:,1:]` 與 `tokens` 最大誤差 0.0；`proj` 為 (896,640) 但未使用） |
| 4 | token 順序 | open_clip conv1→flatten | row-major `idx=row*15+col`（重算：擾動 pixel rows 40–45、cols 100–105 → conv1 僅 token 36 = 2*15+6 改變）。`reshape(15,15)` 正確，沒有轉置 |
| 5 | 中間層 | `layer_probe/probe.py:22-27`、`g2/encoder.py:149-160`、`elayer_score.py:35-36` | forward hook 取 `resblocks[k-1]` 的**輸出**（殘差流，block 後、尚未 LN）`[:,1:,:]`。probe：raw / `ln_post`（學習參數）/ 無仿射 LN 三版；G2：B3=`F.layer_norm`（無仿射 eps1e-5）；**E-LAYER B6/B9：raw 殘差流直接進 M0**（見 B7） |
| 6 | 記憶與距離 | `model_utils.py:96-111` | 每尺度：逐座標 `median` 跨窗（未正規化 token）→ L2 normalise；`0.5*(1-cos)` 對**全部 N_s 個位置取 min**（位置無關）。cos 在上游/FIXED/OEWK/G2 全部一致（G2 近鄰搜尋用 L2-normalised 半向量的歐氏距離，與 cos 單調） |
| 7 | L/M | `clip_vision.py:33-55` | L：3×3 stride1→169 組；M：2×2→196 組；皆為**已全局注意力後 token 的算術平均**；回投到 patch 用 harmonic（`model_utils.py:43-58`） |
| 8 | 尺度融合 | `vision_inference_subproc.py:73-77` | `(L+M+P)/3`；`nan_to_num` |
| 9 | 上採樣 | `:84` | `F.interpolate(15×15→240×240,'bilinear')`，align_corners=False；token 中心在 px `16c+7.5` |
| 10 | 列→欄 | `model_utils.py:287-290` | 每個像素欄取**240 列中最大 60 列的平均**（`agg_percent=.25`）→ `[240]` |
| 11 | 縫合 | `model_utils.py:334` | step=60，4 窗**等權平均**；欄 j 直接對應窗內第 j 點 |

渲染幾何（重算，`render_geom2.json`、`spike2.csv`）：
- 水平：x 軸涵蓋樣本 0…w−1，px = t·240/(w−1)。w=240→**1.0042 px/點**；w=120→2.017；w=60→4.068；w=28→8.889（ARCH 報告寫 8.57，此為 240/28，與真實 240/27 差 4%，不影響結論）。一點尖峰的質心與 `t·240/(w−1)` 的誤差：w240 平均 0.004 px（最大 0.05 px）、w60 最大 0.36 px、w28 最大 1.35 px → **欄→時間映射沒有 off-by-one，邊界也沒有位移**。
- 1 個樣本的水平足跡**不是 sub-pixel**：w240 時 90% 變化質量落在 3.0 欄、>2% 的欄有 4.0 欄（反鋸齒＋線寬 1.39px＋尖峰的兩條斜線）；w120 4.6/5.7 欄；w60 8.0/9.8 欄；w28 15.7/19.2 欄。相對一個 token 欄寬 16 px，w240 的單點事件只佔 3/16 欄寬。
- 垂直：ylim 跨度 1.0 ↔ 240 px，**1 px = 1/240 = 0.0042（全序列 min-max 單位）**；一個窗內的值域只佔全序列值域的 r，則該窗只有 240·r px 的垂直解析度。
- 墨水比例（240 點窗，重算）：sin 振幅 0.1 → ink 像素 4.9%、空白 16×16 patch 58%；振幅 0.25 → 7.1%/45%；振幅 0.4+噪聲 0.02 → 10.2%/31%；純噪聲 0.02 → 7.0%/61%。
- 單點尖峰（高度 h = 佔 ylim 的比例；強度變化 >0.1 的像素；兩種底波的平均，5 個位置）：

| h | 高度 px | 變動像素 | 變動欄 | 變動列 | 質量變化>1px 的 patch | ΔInk/總 Ink |
|---|---|---|---|---|---|---|
| 0.01 | 2.4 | 11–13 | 3.4 | 5–7 | 1.0–1.2 | 0.3–0.5% |
| 0.05 | 12 | 42–45 | 4.0 | 15–17 | 1.8–2.2 | 1.8–2.3% |
| 0.10 | 24 | 80–83 | 4.0–4.2 | 27–29 | 2.2–2.4 | 3.6–4.5% |
| 0.25 | 60 | 194–198 | 4.2 | 63–65 | 5.0–5.6 | 9–11% |
| 0.50 | 120 | 374 | 4.2 | 119 | 8.2–8.4 | 17–22% |

  注意：不能用「任何像素有差」計數——matplotlib 的 path simplification（threshold 0.111）會讓微小擾動使 ±6 欄的反鋸齒灰階改變（我第一次計數得 13 欄，已捨棄並用強度門檻重做）。

## 2. 發現清單

### B1 — 上游 `isin(idx+1)` 位移（CONFIRMED_DEFECT，上游；repo 已修正）
`model_utils.py:51` 對 0-based 棋盤使用 `idx+1`。重算（`unfold` 同邏輯）：L、M 各只有 patch 224 無任何組別（0/0→NaN→`nan_to_num`=0）；內部列的 L/M 回投取的是**右邊一欄**的組別（列 7 的欄偏移 +1.0，第 14 欄換行到下一列第 0 欄，偏移 −13/−13.5）。repo 的 FIXED 以 `geometry(mask, original=False)` 修正（`g2/legacy.py:13-15,46`），ORIG 保留舊行為。影響：只影響 ORIG；FIXED/OEWK/G2 比較基準不受影響。

### B2 — waveform probe 的「半高寬 B3 16 vs final 23.75」主要是格點下限，不是淺層優勢（CONFIRMED_DEFECT：解讀；數據本身可重現）
- `waveform_probe/run.py:186-188` 的 `token_halfmax_width` 是「15 列求和→線性插值到 240 欄→半高寬」，**不是**生產讀出（bilinear 後 top-60 列平均）。單一 token 欄響應經線性插值，半高寬恰為 16（重算：B3 在寬度 1 與 4 皆恰為 16.00）。所以 B3=16.00 是 token 格點的物理下限；final 23.75 只比下限寬 7.75 px（不到半個 token）。重算以生產讀出，final 為 22.85（rowmean 23.75 與 repo 數字完全一致，確認我重現了其流程）。
- 真正有資訊量的是質量：重算後在「受影響 token（像素差異所觸及的 3.55 個 cell）」內，B3 96.7%、B6 52.0%、B9 33.5%、final 26.6%（寬度 1；均勻期望 1.6%）。repo 報的 98.9% vs 43.7% 是「整個受影響欄（含所有 15 列）」的質量（我讀 `metrics.csv` 確認 .9892/.4368，未自行由響應圖重算該欄質量；但由響應圖重算的半高寬 23.75 與其完全一致，故流程可重現）。
- 事件位置固定在 px≈120.5（token 欄 7 的中心，欄範圍 112–127），`support_columns` 平均恰為 1.0。這是對格點最有利的情況；跨欄邊界的事件（px 127.5 附近）未測。EVIDENCE_SUPPORTED（設計事實；PROTOCOL 已承認位置固定，但未量化它對「欄質量」的偏高）。
影響：「淺層局部/深層擴散」的方向性結論（質量 97%→27%）成立；「寬度」的差異不應被引用為證據。

### B3 — 生產列讀出（top-60/240 列平均）的結構性屬性（CONFIRMED_DEFECT：屬性；未測其對真實 AP 的影響）
重算（`chain_psf.json`）：單一高值 token（其餘 0）經 bilinear + top-60 平均，峰值只剩 **0.258**（任何列位置相同，邊緣列因 clamp 亦同）；3 個垂直相鄰高值 token → 0.771；整欄高值 → 0.969。因此欄分數同時編碼「異常強度」與「**垂直延伸（高值列數）**」：陡峭線段（多列有墨）天然比平坦線段多 3× 增益，而空白 patch 不是被平均稀釋（因為取的是最大 60 列，不是 15 列平均）。
上游/repo 是否測過：AUDIT-1 因 E 中位=208>200 TECH_BLOCKED（CITED）；真實分數上的替代列讀出 **UNTESTED**。

### B4 — oracle 回應圖上：換列讀出算子只動 ≤1.3×，換深度動 ~50×（CONFIRMED_DEFECT 的反面：這是我「無法追究」的結論；以 EVIDENCE_SUPPORTED 記）
資料：`response_maps.npz` 1040 張 [225] 配對 cosine 距離圖；對 20 base×4 width×{B3,B6,B9,final}（shared-LN）套 6 種讀出，指標=峰值 / 遠場最大值（|Δt|>64，寬度 64 用同一遠場，較寬鬆）。寬度 1，final：生產 top-60 **17.3**、15 列 max 13.9、15 列 mean 13.5、ink 加權 15.5；B3：845 / 785 / 671 / 501。
- 同一層上讀出算子差 ≤1.3×（生產 top-60 在 final 是最佳 SNR）；B3→final 的 SNR 掉 49×。
- final 的 argmax 位置誤差：寬度 1/4/16 平均 0.4/0.6/0.5 px，|誤差|≤8 px 的命中率 100%（寬度 64：90%）。**final 沒有丟失事件的位置，只是峰值相對遠場背景變小。**
- 遠場洩漏偏愛空白 patch：寬度 1 final，未受影響 token 上空白 patch 平均響應 0.021、有墨 patch 0.013（1.6×）；空白占未受影響質量 52%（其 cell 占比 43%）；B6 為 66%（寬度 1），比 final 更偏向空白 patch。這是 ink-masked 列池化有理論動機的唯一數據證據。
限制：配對 clean 反事實是 oracle，非部署分數；沒有「正常變異」背景，故不能推論記憶庫距離下的偵測力（B6 的 E-LAYER 結果就是反例，見 B7）。

### B5 — 疊窗平均與 4 個子 patch 相位（CONFIRMED_DEFECT：屬性；未測）
窗口 step=60，60 mod 16=12 → 同一時間點在 4 個疊窗中的 patch 內相位為 {0,12,8,4}（重算 `(60i)%16`）。亦即 **repo 已經隱含「4 相位子 patch 平移系集」，但是以算術平均而不是交錯/交集使用**。理想盒狀模型（事件只點亮其所在 token；`chain_psf.py`）：等權平均縫合 FWHM=19.7（18–22）、峰值 0.206；改取 4 窗最小值（交集）FWHM=9.5（6–10）、峰值 0.163。這是**理想模型**，不是真實分數；min 對噪聲脆弱。真實分數上的 max/min/幾何平均/窗內位置加權 **UNTESTED**（ARCH RD3）。

### B6 — 逐 token 相似度結構：未見「深度越深越同質化」（EVIDENCE_SUPPORTED；僅 4 張影像）
`tokens.npz`（4 張 A3 TS2 影像，內容未提供，**無法區分有墨/空白**）。重算（`tok_stats.json`，shared-LN）：影像內任兩 token 平均 cos：B3 0.571、B6 0.394、B9 0.426、final 0.484；**跨影像同一位置** cos：0.903/0.875/0.870/0.858。token 相似度由位置/背景主導，在所有深度都 ≈0.86–0.90；final 並不比 B3 更同質。意義：(1) 「最後層 token mixing 使 token 趨同」不被這個統計支持；(2) 因為空白背景＋位置編碼主導，cosine 距離的有效訊號落在剩餘 ~10–15% 的方差，mean-centering/殘差子空間類改法有動機，但 MA 已測 C-centering inconclusive/harmful（CITED），所以不是 free win。

### B7 — E-LAYER 把「深度」與「是否經過 ln_post」混在一起（CONFIRMED_DEFECT：設計混淆）
`elayer_score.py:35-36` 將 B6/B9 hook 到 `o[:,1:,:]` 殘差流並**直接**送入 `m0`（median→L2 normalise→cos），而 A0 是 `encode_image` 回傳的 `ln_post` 後 token。ERRATA 已承認；layer_probe/waveform_probe 之後補了 shared/unit-LN 對照，但**真實資料的 E-LAYER 結果（Stage A/B）沒有重做 LN 對照**。我重算 E-LAYER：Stage A A3 B6−A0 = +0.0297 [+0.0016,+0.0516]、82/100；Stage B B6−A0 = −0.0501 [−0.0900,−0.0127]、11/44；PONLY−A0 A3 = +0.0551 [+0.0468,+0.0635]（91/100）、NABDEV −0.0661、Stage B −0.0158 [−0.0357,+0.0023]（我的 bootstrap seed 0，10 000 次，n=44 因 2 列 NaN）。
影響：Stage B 的負結果不能乾淨地讀成「淺層局部特徵沒用」，因為 raw 殘差流有大範數離群通道。反過來，waveform probe 顯示 raw 與 LN 版的響應質量幾乎一樣（B3 support .9875 vs .9892），所以 LN 混淆**可能不大**——但這是 oracle 響應，不是記憶庫距離。結論級別：EVIDENCE_SUPPORTED（混淆確實存在；其量級未量測）。

### B8 — G2 特徵抽取的 LN 與 hook 假設（UNVERIFIED_HYPOTHESIS，低風險）
`g2/encoder.py:149-160`：B3 用無仿射 LN，final 用學習 `ln_post`，兩者的 B3-vs-final 對比含 LN 差；`out[0] if isinstance(out, tuple) else out` 加 `[:,1:,:]` 隱含 `batch_first=True`，encoder 內沒有 assert（layer_probe 有）。遠端 open_clip 3.2.0 的 batch_first=True（probe 通過），所以現行安全；換版本時會靜默切到 batch 維度（若換版本後形狀不符，後續 `reshape(15,15)` 會報錯而非靜默，故風險低）。

### B9 — G2 真實資料 clip 造成像素級資訊丟失（CONFIRMED_DEFECT：已被 G2 RESULT 披露；從我的軌道補量化意義）
`g2/run.py:33-34` 以參考段 min/max 縮放並 `np.clip(...,0,1)`；G2 RESULT 報 MSL 測試段 63.54% 樣本落在參考範圍外。被 clip 的樣本在 ylim(0,1) 內渲染成飽和平台，所有超出參考範圍的局部形態被抹平。這與上游「全序列 min-max 含異常」的渲染 **不是同一個輸入分佈**，所以 G2 real vs ORIG/FIXED 的比較是在不同圖像分佈上（FIXED/ORIG 用 G2 的同一組 clip 輸入，故 AP 對比內部一致，但對上游原生分佈的外推不成立）。

### B10 — 可疑但**無法證實**或**已排除**的項目
- row-major 轉置：已排除（見上，conv1 token index 測試）。
- 影像列 0=頂端：top-60 排序與 ink 加權皆與列方向無關；G2 `ink_weights` 為 `[row,col]` 並由 `reshape(NROW,PATCH,NCOL,PATCH).sum((1,3))` 產生，與 token `reshape(15,15)` 一致（`encoder.py:39-48`）。已排除。
- 欄→時間：上游欄 j 直接對應窗內第 j 點，真實像素中心對應時間為 (j+.5)·239/240，最大偏差 <1 樣本，w240 可忽略。
- 記憶/查詢預處理不一致：上游同一 `encode_image`，G2 同一 `Encoder.render`；未見不一致。
- 位置編碼內插風險：**不存在**（240=原生 15×15；任務前提「14×14 內插」對此 checkpoint 不成立）。ViT-B-16-plus-240 的位置編碼就是 226×896。
- CLIP mean/std 缺失：程式碼事實確認（輸入 [0,1]，白=1.0，正規化後約 1.93）；其效應 **UNVERIFIED_HYPOTHESIS**（無權重不能測；ARCH 的 E7 提案仍未執行）。

## 3. 「局部資訊在哪被弱化」逐項對照（任務 3）
| 位置 | 機制 | 本稽核量到的 | repo 是否已測 |
|---|---|---|---|
| (i) 列池化 | top-60/240（≈最大 3.75 列），非 15 列平均 | 單 token 峰值剩 0.258，3 列 0.771（B3）；oracle 上換算子 ≤1.3× 變動（B4） | 真實分數：UNTESTED；AUDIT-1 TECH_BLOCKED |
| (ii) 欄上採樣 | bilinear 15→240，中心 16c+7.5 | 格點下限 FWHM=16；峰值位置無偏移（119 vs 119.5） | 理想偵測器 + waveform probe 測過 |
| (iii) 疊窗平均 | 4 窗等權；相位 {0,12,8,4} | 盒狀模型 FWHM 19.7 vs min 9.5（B5） | UNTESTED |
| (iv) 跨尺度平均 | (L+M+P)/3，L/M 為已混合 token 的平均＋harmonic | 我只重現 PONLY−A0（B7）；L/M 擴散 20→29.5 為 CITED | 尺度開關已測（與事件長度/來源共線） |
| (v) 最後層 token mixing | 全局注意力 | 受影響 cell 質量 97%→27%；argmax 仍準；遠場洩漏偏空白 patch（B4）；token 相似度不隨深度更同質（B6） | waveform probe（oracle）、E-CTX（合成）、E-LAYER（真實，但 LN 混淆 B7） |

## 4. 業主核心問題：「CLIP 是否已含有用的局部異常資訊，卻在最後 token 聚合/讀出階段被弱化？」
證據判讀（僅限程式碼與已提交結果）：
1. **局部資訊存在於淺層**（oracle 配對）：B3 受影響 token 質量 96.7%。這不等於「異常特異」：配對回應會被正常的斜率/相位改變同樣引起（PROTOCOL 自己承認）。
2. **final 層沒有丟掉位置**：argmax 誤差 <1 px、100% 命中；SNR 比 B3 低 ~49×（17 vs 845），仍有 17×。損失是**幅度/背景**問題，主要來自表徵（深層注意力擴散），不是列讀出：換 6 種列算子僅 ≤1.3×（B4）。
3. **真實資料上「換淺層」沒有穩健勝出**：B6 A3 +0.030、Stage B −0.050（B7）；且 B6 為 raw 殘差流，結論受 LN 混淆。PONLY 在 A3 +0.055 但 NABDEV −0.066：這是讀出（尺度融合）側的 trade-off，與事件長度/來源共線。
4. 因此：**「局部資訊在最後階段被弱化」只有 oracle 上的一半證據（質量下降）**；「弱化發生在讀出算子」被 B4 反駁（≤1.3×）；「弱化發生在表徵（深層混合）」被 oracle 支持，但沒有任何真實資料測試把它與 LN、正常變異、來源共線分開。

最小的讀出側/表徵側判別實驗（皆需**新前向**——repo 內沒有可用的 token 快取：waveform tokens 在遠端 `kuo:~/tsad_next_round_20261113/waveform_probe_v1`（1.05 GB，未進 git）；E-LAYER 只留縫合後分數；G2 的 `patch_b3/patch_final/ink_weights` 沒進 git；本機只有 4 張影像的 tokens 與 oracle 響應圖。A3 100 序列 3000 次前向 ≈39 s，成本很低）：
1. **最小、先做**：同一次前向用 hook 取 B11 輸入殘差流 + final，固定上游 L/M/P/stitch 完全不變，只換 `clip_vision.py:127` 的 token 來源：(a) 原 final、(b) 最後 block 注意力換成 identity（只留 V/out_proj 路徑；MaskCLIP/ClearCLIP 風格，捨棄殘差/FFN 為變體）、(c) 同上但 NACLIP 風格鄰域注意力。若 (b)/(c) 在 A3 與 NABDEV 都不勝過 (a)，則「最後一個 block 的混合」不是瓶頸（因為 B1–B11 已混合；B4 顯示 B6 的遠場洩漏已大於 final）。**需新前向**，改動只在 `clip_vision.py:127` 和 `encode_image` 新增 `dense_tokens()`，下游 `multi_scale_aggregation`、`few_shot`、`harmonic_aggregation`（`model_utils.py:43-58`）、`vision_inference_subproc.py:73-84` 完全不改。
2. **B 對照（LN 混淆）**：B6/B9 以 `ln_post` 與無仿射 LN 重跑 `elayer_score.py:m0`（只需改 :35-36 兩行 hook 後加 `v.ln_post`）。同樣需要新前向。**這是目前最能挽救/終結 E-LAYER 負結果的一行改動**。
3. **列讀出算子**（max / ink 加權 / top-k 掃描）：改 `model_utils.py:287-290`（`aggregate_anomaly_map`）與 `vision_inference_subproc.py:84` 之後；需要**每窗 [15,15] 融合圖**（post-`nan_to_num`），repo 內只有縫合後 1D 分數，故**不能用現有快取評估**；但這一步不需要新前向，只要在原 pipeline 加一行存 `normal_vision_score`。預期效果 ≤1.3×（B4）。
4. **淺×深乘法閘控**：需要同一窗口的 B3(unit-LN) 與 final 的 [15,15] 距離圖；一次 hook 前向即可；修改點是 `elayer_score.py:m0` 回傳兩個圖後在 :`F.interpolate` 之前相乘。縫合後分數級的閘控（可用 `aligned_arrays`）只能用 DIFF 當淺層代理：5 條 A3 序列（provisional）OEWK AP 0.107、DIFF 0.594、rank 幾何平均閘控 0.415、min 0.375、OEWK×dilated-DIFF 0.125 → 乘法閘控無法超過其中較強的局部訊號本身，只在局部訊號弱的情境才有價值；**這不是 CLIP 淺層的結果**。
5. **子 patch 平移渲染系集**：把窗口以 k=4 個水平位移（0,4,8,12 樣本）渲染，交錯欄位；需 4× 前向。注意 repo **已經**在 step=60 隱含 4 相位（B5），所以最便宜的版本是**不新增前向**，只在每窗的 [240] 欄向量層（`aggregate_anomaly_map` 之後、`stitch` 之前）把 `final_scores[start:end]+=` 換成 min/幾何平均/依窗內位置加權（`model_utils.py:334`）。需要每窗欄向量（原 pipeline 加存檔即可，不需重新 encode）。盒狀理想模型顯示 FWHM 19.7→9.5，真實分數未測。

## 5. 我「無法質疑」的既有結論
1. FIXED 修正（`isin(idx)`）的正確性與 ORIG 的位移描述（B1 重算一致）。
2. `final` token 的定義：`ln_post` 後、未投影、CLS 已丟、row-major（重算＋layer_probe 誤差 0）。
3. 渲染參數（240×240、dpi100、線寬1、marker 0.1、`ylim(0,1)`）與欄↔時間映射無偏移；waveform_probe 的渲染與我用上游 `draw_image` 的重渲染逐像素相同。
4. waveform probe 的支持質量數字（`metrics.csv` 的 .9875/.9892、.4368 已核對；以 cell 級定義我重算得 96.7% vs 26.6% 同方向）。
5. E-LAYER 與 PONLY 的統計（我的 bootstrap 與報告在 ±0.003 內一致）。
6. layer_probe 的工程性結論（形狀、誤差 0），以及 repo 對「深層擴散」一詞的使用——僅限 oracle 響應。
7. 記憶庫與查詢走相同渲染/抽取路徑；距離函數 cos 與 `0.5(1−cos)` 一致。

## 6. 產出
- `work/` 內腳本：render_geom2.py、spike2.py、readout_oracle.py、chain_psf.py、tok_stats.py、oc_check.py（皆本機 CPU）。
- 結果：render_geom2.json、spike2.csv、oracle_readouts.csv、oracle_decomp.csv、chain_psf.json、tok_stats.json、gate_ceiling_A3.csv。
