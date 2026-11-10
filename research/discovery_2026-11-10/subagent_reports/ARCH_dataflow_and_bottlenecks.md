# ARCH_dataflow_and_bottlenecks.md — ViT4TS 架構分析（以程式碼為準）

> 角色：Architecture Analysis Agent。來源：`upstream_VLM4TS_0be0fc5/src/**`、`repo_head_c317488/research/vlm4ts_o1_temporal_scale/**`、`side_branch_ppm_2cfeeb6/**/telco_confirm.py`。
> 引用格式 `檔名:行號`。上游檔案路徑省略 `upstream_VLM4TS_0be0fc5/src/`；專案檔路徑省略 `repo_head_c317488/research/vlm4ts_o1_temporal_scale/`。
> 標籤：**VERIFIED-CODE** = 我讀了程式碼；**RAN** = 我在本機用 numpy/matplotlib 跑過；**CITED** = 轉述 repo 內文件/結果檔（我只讀了摘要或 CSV，未獨立重現）；**NOT_VERIFIED** = 未讀原文或無法在本環境驗證。

## 0. 範圍偏離與限制（先看）

1. **未讀 VLM4TS 論文（arXiv 2506.06836）全文。** 所有「論文 vs 程式碼」不一致（例如尺度融合論文用 harmonic、每欄聚合論文用 q-quantile）都來自 repo 文件 `evidence/vlm4ts_optimization_points.csv` C04，標為 CITED / NOT_VERIFIED。我沒有做文獻檢索（任務聚焦在程式碼架構）。
2. **沒有真實資料。** snapshot 的 `upstream/data/` 只有 `.DS_Store`，Yahoo A3/A4 等資料都不在。所有渲染、memory 污染數字都用**合成序列**（T=1680、週期 24＋168 的正弦＋σ=0.1 雜訊＋9 個 1 點尖峰），屬 **provisional**；不可當 A3 的實測。
3. **沒有載入 CLIP／torch。** 所有 token 層級（encoder、memory 距離）的結論只能來自程式碼推導或 repo 已存結果；我沒有重現任何模型輸出。
4. **環境差異：** 本機 matplotlib 3.11.2／Pillow 12.3.0；repo 記載 kuo 為 3.10.7／12.0.0。像素級結果不保證逐位元相同；我只依賴幾何量級。`draw_image.py` 以 stub 取代 torch/torchvision（`ToTensor` ＝ ÷255、HWC→CHW），其餘原樣載入。
5. **只讀了部分研究目錄。** 完整讀了：upstream 的 `draw_image/preprocess/clip_vision/model_utils/vision_inference_subproc/vision_ts_dataset/evaluation_utils`、`paper11_scale_p0/{mm_score,mm_common,p11_common}.py` 與其結果 CSV、`i65_point_bottleneck/{I65_DIAGNOSIS.md, p0c/*摘要與 CSV, paper11_c/p11_metrics.py 前段}`、`elayer/ERRATA`、`e_enc/E_ENC_RESULT.md` 與 CSV、RAM 分支的 AUDIT-1/2 結果。**只讀標頭或用 grep 看過：** `e_align`、`g1`、`ectx`、`elayer/run`、`telco_confirm.py`、`mm/README.md`、`gx_geometry/README.md`。**沒讀：** `syn1/`、`s1_score_to_alert/`、`s2_candidate_discriminability/`、`proposal_o2_plot_overlay/`、`i38–i48`（Stage 2）。表中標 CITED 的狀態就是這個意思。
6. 我用 `pip download` 取得 open_clip 3.2.0 與 TSB-AD 1.5 的 wheel **只讀原始碼**（未安裝、未載入模型），用來核對 `_pool`、`ln_post`、`generate_curve`。上游 `requirements.txt` 的 `open_clip_torch` **未釘版**；3.2.0 以外版本的 token 語意為 NOT_VERIFIED。
7. 上游 `vision_inference_subproc.py` 原樣不能執行（L155 `semi_supervised = args.semi_supervised` 但 parser 無此參數；`vision_inference.py` L65 傳 `--n_shot` 但 subproc 無此參數；`evaluation.py` 讀 `_agg_allshot.npy`）。專案用 `phase_r/patch_upstream.py` 的三個「中性」字串替換（B1/B2/B6）修掉，三者只改參數傳遞與檔名，不改數值路徑（VERIFIED-CODE，`phase_r/patch_upstream.py:10-17`）。

## 1. Dataflow 規格表

窗口預設：w=240、step=60（`preprocessing/preprocess.py:268,270,205`：`--window_size 240`、`--window_step_ratio 4` → `int(240/4)=60`）。tensor 形狀以單一窗口 / 單一 batch 表示。

| # | 階段 | 檔案:行 | 運算與形狀 | 狀態 |
|---|---|---|---|---|
| 1a | detrend | `preprocess.py:20-38` | `scipy.signal.detrend(ts)`（線性，整條序列一次擬合，**含異常點**）。輸入 `[T]` → `[T]` | VERIFIED-CODE |
| 1b | min-max | `preprocess.py:40-49` | `(x-min)/(max-min)` 用**整條序列**的極值（常數序列 → 0）。專案複本 `paper11_scale_p0/mm_common.py:7-9` 與之逐字等價 | VERIFIED-CODE |
| 1c | y 軸 | `preprocess.py:179-183` | `standardization=True` 時 `plot_params[-1]=(0,1)` → `plt.ylim(0,1)`（`draw_image.py:119-120`）。**窗口內不重新縮放**（AUDIT-1 的錯誤句已被其自身更正：`ram/.../AUDIT_1_RESULT.md` §4） | VERIFIED-CODE |
| 1d | 時間軸 | `preprocess.py:187,241` (`draw_image.py:241`) | `use_count_as_timepoints=True` → x = 0…T-1；切窗 `range(0, T-w+1, step)`，**尾端不足一步的點沒有窗口**（`draw_image.py:241`），評估時以線性外插補（`evaluation_utils.py` align 段） | VERIFIED-CODE |
| 2a | 畫布 | `draw_image.py:111-114` | `figsize=(240/100,240/100)`、`dpi=100` → 240×240 px；`subplots_adjust(0..1)`、`margins(0,0)`、無刻度（L139-142）。**x 軸剛好涵蓋第 0 到第 w-1 點 → 240/239≈1.004 px/點**（RAN：端點 ink 在欄 0 與 239） | VERIFIED-CODE + RAN |
| 2b | 線型 | `preprocess.py:302`→`draw_image.py:117-118` | `('-', 1, '*', 0.1, 'black')`：線寬 1 pt = 100/72≈1.39 px；marker `*` 0.1 pt（≈0.14 px，實質不可見）；Agg 預設抗鋸齒 → 灰階邊緣。**`draw_image` 自己的預設 marker 大小是 2（L20），但管線用的是 0.1**；RAM 分支的 dataflow 表寫 marker 2 與實際不符（見 §2 的 M1） | VERIFIED-CODE |
| 2c | 1 點尖峰長相 | RAN（`arch/arch_render_probe.py`）| 尖峰＝上升＋下降兩條斜線，底寬約 2 px，高 = 240·h px（h=占 ylim 比例）。與 2 點平台脈衝相比，h=0.05/0.1/0.25/0.5/0.75 時只有 **1/1/3/5/6 個 16×16 patch** 的 ink 質量差 >2 px（本機渲染；基線用緩坡避免 Agg 對純水平線做 pixel snapping 的假差異） | RAN（合成） |
| 2d | 空白比例 | RAN（合成 A3-like，25 窗） | 尖峰高度 = 0.25/0.5/1/2/4 倍季節半幅時：**全域 min-max 後季節帶（p5–p95）占 188/135/146/84/52 px、雜訊 σ≈8.3/5.9/6.6/3.7/2.3 px、空白 patch 比例 0.11/0.26/0.21/0.42/0.51**（`arch/render_probe.json`）。真實 A3 的白背景像素比例（序列中位）= 0.841（CITED：`ram/.../audit1/result/AUDIT_1_RESULT.md` §2，是像素不是 patch） | RAN 合成 / CITED |
| 2e | 輸出張量 | `draw_image.py:151-153` | `PIL.convert("RGB")` → `ToTensor` → `[3,240,240]`，float32 ∈ [0,1]（255 階量化）；window stack `[n,3,240,240]` 存 npy（L290,295） | VERIFIED-CODE |
| 3 | CLIP 輸入 | `vision_ts_dataset.py:69`；`clip_vision.py:87` | 資料集只做 `torch.from_numpy(img).float()`；`create_model_and_transforms` 的 preprocess 回傳值被丟棄（`self.model, _, _`）。**沒有 mean/std 正規化**（open_clip 預設 OPENAI mean=(0.481,0.458,0.408)、std=(0.269,0.261,0.276)，`open_clip/constants.py`）；沒有 resize（240 = 原生解析度，位置編碼不需內插）。白背景輸入值 = 1.0（正規化後應為≈1.9） | VERIFIED-CODE |
| 4a | encoder 結構 | `clip_vision.py:79-88` | `ViT-B-16-plus-240`、`laion400m_e31`、width 896、12 層、patch 16、image 240 → conv1 stride 16 → 15×15=225 patch ＋ CLS；絕對位置編碼；全域 self-attention | VERIFIED-CODE |
| 4b | 取用哪些 token | `clip_vision.py:127`；open_clip 3.2.0 `transformer.py` `_pool` L816-823、`forward` L912-923 | `_, patch_tokens = model.encode_image(x)`：`output_tokens=True` 時 `forward` 回傳 `(pooled, tokens)`；預設 `final_ln_after_pool=False` → `x = ln_post(x)`（對所有 token）→ 拆出 CLS；`tokens = x[:,1:]` **未乘 `proj`**，形狀 `[B,225,896]`。**CLS 丟棄**；`class_tokens`（L139）= patch 平均，之後未使用 | VERIFIED-CODE（open_clip 3.2.0；其他版本 NOT_VERIFIED） |
| 5a | L 尺度 | `clip_vision.py:33,38-55`；`model_utils.py:20-28` | `unfold(idx_board[1,1,15,15], kernel=3, stride=1)`（kernel 48 px/16、stride 16 px/16）→ 13×13=**169** 個 pooled token，每個 = 3×3 個**已含全窗 attention 的 patch token 的算術平均**（`selected.mean(dim=1)`，L50）。**不是重新 encode 裁切**，沒有遮罩 | VERIFIED-CODE（RAN：我重算 169/196） |
| 5b | M 尺度 | `clip_vision.py:34` | kernel 2 → 14×14=**196** 個 pooled token（2×2 平均） | VERIFIED-CODE |
| 5c | 回投到 patch（ORIG） | `model_utils.py:43-58`（bug 在 L51） | 對每個 patch `idx∈[0,225)`：取所有「成員含 `idx+1`」的 pooled token 的分數，**調和平均**（`n / Σ(1/s)`）。但 board 是 0-based（`torch.arange(0,225)`, L26）→ **錯位 1 格**。RAN 結果：patch 224 沒有任何窗口（0/0 → NaN，由 L77 `nan_to_num` 變 0）；14 個右緣 patch（第 0–13 列的第 14 欄）繼承**下一列最左欄**的窗口（換行）；理想偵測器下 L/M 回投的峰值向左偏約 8–13 點 | VERIFIED-CODE + RAN |
| 5d | FIXED | `paper11_scale_p0/mm_score.py:24-28` | 以 AST 取出函式，將 `isin(idx+1, …)` 換成 `isin(idx, …)`（斷言恰好出現 1 次）；`harmonic_fast`（L36-39）以 membership 矩陣向量化，與 FIXED 逐元比對 ≤1e-9（gate G1，L131） | VERIFIED-CODE |
| 6a | memory 範圍 | `model_utils.py:138-193`；`vision_inference_subproc.py:45` | `build_memory(model, test_dataloader, …)`：dataloader = **該序列的全部窗口（含被評分窗口自己、含異常窗口）**；以 `shuffle=True` batch 20 取出但逐窗 encode（L171-185），順序不影響 median | VERIFIED-CODE |
| 6b | **M0（上游）** | `model_utils.py:96-103` | 每個尺度 s：`mem_s ∈ [n,N_s,D]`；原型 `μ_s[r,:] = median_j z_{j,r,:}`（**逐座標** `torch.median(dim=0)`；n 為偶數時取較小的中位數）→ `[N_s,D]`，再 L2 正規化。評分：`d_{i,p}=0.5·min_r(1−cos(z_{i,p}, μ_r))`，r 遍歷**全部** N_s 個原型 token（**位置無關**，`row_wise=False`，L105-112）。值域 [0,1] | VERIFIED-CODE |
| 6c | AP_med_self | `mm_score.py:56-68,104` | `d_{ijp}=0.5·min_r(1−cos(z_{ip},z_{jr}))`（r 遍歷窗口 j 的全部 token）；`score_{ip}=lower-median_{j≠i} d_{ijp}`（`torch.median(dim=1)`）。= 論文 Table 5 all-pairs（CITED） | VERIFIED-CODE |
| 6d | AP_k3_self | `mm_score.py:67` | 同 6c，改取第 `k_eff=min(3,|V_i|)` 小（`kthvalue`），`V_i={j≠i}` | VERIFIED-CODE |
| 6e | **OEWK = AP_k3_ovl** | `mm_score.py:29,63-68,79-81`；`paper11_scale_p0/p11sc_score.py:1-3` | `V_i={j: |i−j|>3}`（`OVL=3`；步長 60 → 偏移 ≥240 → **與 i 完全不重疊的窗口**），取第 `min(3,|V_i|)` 小的 `d_{ijp}`。窗口少於 4 時 `V_i` 可能很小（`k` fallback） | VERIFIED-CODE |
| 7 | 距離 | `model_utils.py:92,99-111` | 在 **896-d、ln_post 後、未去中心化** 的 token 上算 cosine；query 與 memory 都 L2 正規化；`0.5·(1−cos)`。沒有 whitening、沒有 PCA（MG1 的 `Wcos` 為專案另加的白化臂，CITED） | VERIFIED-CODE |
| 8 | 跨尺度融合 | `vision_inference_subproc.py:73-77` | L、M 各自回投（5c）→ 15×15；P 直接 reshape；`(L+M+P)/3.0`（**算術平均**，不是 harmonic）→ `nan_to_num(nan=0,±inf=0)`（吞掉 5c 的 0/0 與 1/0）。尺度間振幅未正規化 | VERIFIED-CODE |
| 9a | 上採樣 | `vision_inference_subproc.py:84` | `F.interpolate(15×15→240×240, 'bilinear')`，`align_corners=False`：源座標 `u=max(0,(y+0.5)/16−0.5)`；邊界 8 px 只吃單一 patch | VERIFIED-CODE（公式用 numpy 重現，RAN） |
| 9b | 列→欄 | `model_utils.py:266-291`（k 在 L287） | 每個 pixel column：`k=⌈240·0.25⌉=60`，取該欄 240 個列值中**最大的 60 個的平均**（**不是**分位數）→ `[240]` | VERIFIED-CODE |
| 9c | 縫合 | `model_utils.py:293-340` | `step=int(240/4)=60` 欄；`final[s:s+240]+=vec_i`、`count+=1`，逐點平均。內部每點平均 4 個窗口；**每個窗口等權、與該點在窗內位置無關**。長度 `60(n−1)+240` | VERIFIED-CODE |
| 9d | 時間對齊 | `evaluation_utils.py` `align_anomaly_vector`（L133 起） | 內插到 `covered_length=w+(n−1)·step`，不足 T 則以最後兩點斜率線性外插。w=240 時 1 欄 ≈ 1 點；w=28 時 1 點 ≈ 8.57 欄（**讀出擴散固定在像素上**） | VERIFIED-CODE |
| 9e | 讀出點擴散 | RAN（`arch/arch_readout_probe.py`） | 理想 patch 偵測器（事件 patch=0.2、其餘 0.1；L/M 用 OR 模型）、w240：**P-only FWHM=20 點；FUSED(FIXED)=29.5（列 5–9）；FUSED(ORIG)=37、峰值偏移 −8**。與 repo P0-C 摘要 P-only 20、FUSED_OR 29.5、ORIG 36／−9 一致（±1）。圖見 §3 | RAN + CITED 對照 |
| 10 | 後處理 | `evaluation_utils.py:50-52,55-71` | `span=max(1,int(0.01·T))`；`pd.Series.ewm(span).mean()`（**單向因果**，adjust=True）；門檻 `μ+z·σ`（`z=norm.ppf(1−α)`，`method="mean"`，全域，α∈{0.1,0.01,0.001}）。A3 T=1680 → span=16。EWMA 與讀出平滑疊加，並造成約 `(span−1)/2≈7` 點的重心延遲 | VERIFIED-CODE |
| 11a | 區間 F1 | `evaluation_utils.py:291-318,237-253` | TP：每個偵測區間**重疊到幾個真實事件就加幾**（L307-310）；FP：沒重疊任何真實事件的偵測區間；FN：沒被任何偵測區間重疊的真實事件。Precision=TP/(TP+FP)。**一個寬偵測區間吃下多個事件 → TP 可大於偵測數**；寬讀出在事件密集序列（A3 平均 1.34 事件/窗）有利 | VERIFIED-CODE |
| 11b | VUS-PR | `i65_point_bottleneck/paper11_c/p11_metrics.py`（`one()` 內）；TSB-AD 1.5 `evaluation/basic_metrics.py:6-20`、`metrics.py:15` | `generate_curve(label, score, win, "opt", 250)[7]` = VUS-PR（回傳第 8 項 `avg_ap_3d`）。`win=find_length_rank(x, rank=1)`（ACF 最高局部極大的 lag，`slidingWindows.py:7-`）。對 buffer ℓ=0…win 各算一次 PR-AUC 再**平均**；標籤向兩側延伸 `ℓ//2` 點（權重 `sqrt(1−d/ℓ)`，`basic_metrics.py:421-437`）；PR 曲線只取 **250 個門檻**（等距排名）。A3 `vus_win` 中位 24、平均 29.6（CITED：`elayer/resultsA/elayer_A_per_series.csv`，我重算平均） | VERIFIED-CODE（TSB-AD） |
| 11c | 其他指標 | `p11_metrics.py:5-6` | M1 = 零容忍點級 AP；M2 = 對分數做 causal EWMA 後的 AP；F1 用上游 `compute_detection_intervals`＋`make_window_eval_record` 的 repo-rule 計數 | VERIFIED-CODE |

## 2. 設計選擇：forced / arbitrary / bug，以及 repo 是否測過

「測過」只指該選擇有**被改動的執行結果**（不是只有文件或提案）。研究目錄名見括號。

| ID | 階段 | 選擇 | 分類 | 狀態 |
|---|---|---|---|---|
| S1 | 1 | 整條序列線性 detrend（含異常） | (b) 任意 | **UNTESTED**（我 grep 全 repo 的 md/py，未找到改變此項的執行；`evidence/vlm4ts_optimization_points.csv` C08 也寫未消融） |
| S2 | 1 | 全域 min-max（極值含最大尖峰）＋固定 `ylim(0,1)` | (b) 任意；與 §3(i) 直接相關 | **UNTESTED**（`gx_geometry/` 只做渲染幾何的 CPU 合成與 readiness，`BLOCKED_PROVENANCE`、無分數；`gx_geometry/README.md`） |
| S3 | 1 | 離線、transductive（整序列統計＋memory 含自己） | (a) 論文定位為 offline | 無需測 |
| R1 | 2 | 240×240 px、dpi 100（≈1 px/點 @w240） | (a) 受 ViT 原生 240 輸入約束；但「用多少 px 表示一個點」是 (b) | 間接：改 w（G1：w28=8.6 px/點，`g1/`，CITED）；**同 px/點下的畫布大小／patch 對齊 UNTESTED** |
| R2 | 2 | linewidth 1、marker 0.1、黑線白底、抗鋸齒 | (b) 任意 | **UNTESTED**（未找到執行） |
| R3 | 2 | 窗口 w=240、step=60（patch 16 與 step 60 互質相位：同一時間點在 4 個窗口的 patch 內偏移為 {0,4,8,12}，RAN） | (b) 任意；w 是論文超參 | w28：**TESTED**（`g1/`：A3 M1 0.065→0.310，NAB guardrail 失敗，CITED）；w∈{60,120}、step≠60 **UNTESTED** |
| R4 | 2 | 窗口邊界：無 padding；尾端不足 step 的點外插 | (b) | UNTESTED（`gx_geometry` 設計了 PAD28/PARTIAL120 但未執行） |
| I1 | 3 | **略過 CLIP mean/std 正規化**（輸入 [0,1]，白=1.0） | (b)；疑似實作疏漏（preprocess 被丟棄） | **UNTESTED**（C06；`AUDIT` v1 §P1 明說不得與 row 讀出同次混測，之後未執行） |
| E1 | 4 | `laion400m_e31` ViT-B-16-plus-240 | (b) 任意 | 預訓練 vs 隨機/像素：**TESTED**（`e_enc/`：RVIT≈PIX＜CLIP；**A3/A4 不在 E-ENC 的 P/X/Z 群**，我用 `ee_per_series.csv` 核對：P 群只有 MSL/SMAP/YAHOOA1/YAHOOA2）；其他預訓練權重 UNTESTED |
| E2 | 4 | 取最後一個 block 經 `ln_post`、未投影 token；丟 CLS | (b)；`ln_post` 是否套用是 open_clip 版本相依 | 較淺層 **TESTED**（`elayer/`：B6/B9，但 B6/B9 沒經 `ln_post` → 深度與 LN 混淆，`elayer/ERRATA_2026-11-04_Ea_Eb.md`）；`ln_post` 單獨 **UNTESTED** |
| E3 | 4 | 全域 attention（token 帶全窗 context） | (a) ViT 固有 | 洩漏量 **TESTED**（`ectx/`；I65_DIAGNOSIS §2 引述 drift 0.18·Ḡ，CITED） |
| P1 | 5 | L/M＝已 attention 後 token 的平均（非重新 encode） | (b) | **UNTESTED** 替代（WinCLIP 式 token 子集重過 transformer 未做；`audit_2026-10-27/image_ad_literature_audit.md` 僅文獻） |
| P2 | 5 | L=3×3、M=2×2（時間上＝±1~2 patch ≈ 48/32 點）、無更粗尺度 | (b) | on/off 與單尺度 **TESTED**（`paper11_scale_p0/result/`、`elayer` PONLY）；核大小 **UNTESTED** |
| **B1** | 5 | `isin(idx+1)` 錯位 | **(c) bug**（RAN 確認：左移 1 patch＋換行＋patch 224 歸零） | **TESTED**（`e_align/`；修正後 A3 VUS ORIG 0.376→FIXED 0.440，來源 `elayer_A_per_series.csv` 我重算；A4 +0.021 為 CITED） |
| B2 | 5/8 | 尺度內用 harmonic（min-like）；尺度間用算術平均；論文宣稱 harmonic 的位置 | (c) 論文 vs 程式碼不一致（**CITED/NOT_VERIFIED**，我沒讀論文） | 融合規則 **UNTESTED**；harmonic→mean/max 的**替換** UNTESTED；只測了各尺度開關 |
| M1 | 2 | 文件寫 marker size 2（RAM 分支 `AUDIT` 表 §1.1 #3） | (c) 文件 vs 程式碼不一致：實際 0.1（`preprocess.py:302` 覆蓋 `draw_image.py:20`；`gx_geometry/README.md` 也寫 star0.1） | n/a（文件勘誤） |
| MEM1 | 6 | memory ＝同序列全部窗口（含自己、含異常） | (b) transductive | 排除自己/重疊鄰居 **TESTED**（`mm/`、`mmd`、`rxf`：RXF F1 +0.0263；UCR OEWK−M0 +0.290，CITED）；**跨序列／外部 normal reference UNTESTED** |
| MEM2 | 6 | 逐座標 median 原型（每位置合成一個 token） | (b)；論文 Table 5 all-pairs 較佳（CITED） | median→kNN **TESTED**（`mm/`：原型壓縮 +0.1235、median→k3 +0.1650，UCR，CITED）；**mean／medoid／coreset UNTESTED** |
| MEM3 | 6 | k=3 order statistic | (b) | **TESTED**（k1/k3/med；k1 UCR 較佳、WSD k3 較佳，CITED）；A3 上增量小（OEWK +0.0146，I65_DIAGNOSIS §3.1，CITED） |
| MEM4 | 7 | min over **全部**位置（位置無關） | (b) | row-wise／位置對齊：論文已測（CITED C07）；**row band ±δ UNTESTED**；repo 的 PPM/phase memory（`ppm/`，side branch）測的是**相位**不是垂直位置 |
| D1 | 7 | cosine on `ln_post` token（未去中心、未白化） | (b) | 白化 cosine（`mg1_eval` 的 `Wcos`，NAB/A3 strata）**TESTED**（結果我沒讀）；其他距離（L2、去中心、殘差子空間）UNTESTED |
| F1 | 8 | (L+M+P)/3 算術平均，無尺度正規化 | (b)/(c) | **UNTESTED**（只測各尺度單獨） |
| RD1 | 9 | bilinear 15→240 | (b)；patch 格網決定的解析度限制是 (a) | **TESTED 於合成**（P0-C C2／Addendum 1–2；我 RAN 重現 FWHM）；**真實分數上的替代讀出（RO-1）已提案、未授權、未執行**（`i65_point_bottleneck/RO1_PROTOCOL_v2.md` 標題；CITED） |
| RD2 | 9 | 每欄取最大 60 列平均（top-25%） | (b)；論文用 quantile（CITED） | 論文只測 q∈{12.5,25,50}%（CITED）；repo AUDIT-1 因 A3 的 E 中位=208>200 **TECH_BLOCKED**（無法辨識）；**UNTESTED** |
| RD3 | 9 | 4 窗等權平均縫合 | (b) | **UNTESTED**（max / 依窗內位置加權 / 中位）。RAN：T=1680 有 360 點（21.4%）少於 4 個窗；算術推導（未另跑）：內部時間點在 4 個窗中的窗內位置為 `r, r+60, r+120, r+180`（r=t mod 60），r<16 或 r≥44（32/60≈53%）時其中一個窗落在最左/最右 patch 欄 |
| PP1 | 10 | 因果 EWMA，span=1%T | (b) | 因果 vs zero-phase **TESTED**（`e_align` post-hoc，CITED）；span **UNTESTED** |
| PP2 | 10 | 全域 mean/std Gaussian 門檻 α | (b) | UNTESTED（只報 3 個 α；`s1_score_to_alert/` 我沒讀，可能相關） |
| EV1 | 11 | VUS 的 `win` 由 ACF 決定（A3≈24 → ±12 點；對 ℓ=0…win 平均） | (b) 評估自選 | 以 M1/M2/VUS 並列：**TESTED**（`p11_metrics.py`）；win 掃描、事件級 hit@k UNTESTED |
| EV2 | 11 | 區間 F1 的 TP 計數（一偵測吃多事件 ＝ 多 TP） | (b)/(c) 上游評估設計 | **UNTESTED**（我沒找到對此規則的敏感度測試；repo 另算 `oc.contextual_confusion_matrix`，`g1_pilot_metrics.py:52`，CITED） |
| EV3 | 11 | VUS-PR 只用 250 個排名門檻 | (b) TSB-AD 預設 | UNTESTED（對罕見點標籤會粗取樣：T=1680 約每 6–7 排名一個門檻）；P0-C `DELTA` 上限僅 0.864（CITED）可能含此效應 |

## 3. 瓶頸辨識分析（我自己的判斷）

### 3.0 證據底（我實際讀到／算到的）

- **同一管線在不同「點異常」族群差異極大**（`paper11_scale_p0/result/p11sc_per_series_arm.csv`，我重算）：

| 族 | VUS FIXED | VUS DIFF | VUS CHRONOS | M1(AP) FIXED | M1 DIFF | M1 CHRONOS | M1 ROLLMAD |
|---|---|---|---|---|---|---|---|
| A2 | 0.844 | 0.656 | 0.950 | 0.246 | 0.329 | 0.823 | 0.811 |
| A3 | 0.440 | 0.903 | 0.881 | 0.116 | 0.559 | 0.522 | — |
| A4 | 0.268 | 0.689 | 0.739 | 0.068 | 0.490 | 0.496 | — |

  重點：A2 的 FIXED 在 **VUS 上贏 DIFF**（+0.188）、在**零容忍 AP 上輸**（0.246 vs 0.329，與 CHRONOS/ROLLMAD 差 3 倍以上）。→ 「ViT4TS 對點異常差/不差」**取決於指標**，(vi) 不是次要因素。
- **A3 內 patch 層級（CITED，`ram/.../audit2/ph2/AUDIT_2_PH2_RESULT.md`）：** 同一批 patch 上序列內 AUROC：只用斜率 1.000；像素 CNN 0.981；CLIP 線性 probe 0.935；CLIP-HGB 0.955；**ViT4TS 自己的 M0 距離 0.750**（AUDIT-2 結果檔 §2）。→ 事件資訊在渲染影像與 token 中都存在，損失發生在「無監督 memory 距離」與讀出。
- **讀出上限（RAN 重現＋CITED）：** 理想 patch 偵測器、w240、VUS win=24：FUSED(FIXED) 0.72–0.75、P-only 0.77；不經讀出的 `DIFFLIKE` 0.93（`i65_point_bottleneck/p0c/out_add2/a3_vus_summary.csv`，我重算）。真實 A3：FIXED 0.440、PONLY 0.495、DIFF 0.903。零容忍 AP 上限：FIXED ≈0.19–0.20（`out_add1/a2_summary.csv`）。**這些損失不可相加**（repo 自己也這樣警告）。

### 3.1 逐項：點異常（單點尖峰，A3/A4）

| 候選 | 程式碼推導 | 我算到的 | 判別證據 |
|---|---|---|---|
| (i) 渲染幾何／正規化 | 1 px/點；尖峰是 2 px 寬的直線，高 240h px；min-max 用含最大尖峰的極值 → 尖峰越高，正常波動越被壓扁、空白 patch 越多 | 合成 A3-like：尖峰=4×季節半幅時，季節帶 52 px、雜訊 σ 2.3 px、**51% patch 為空白**；尖峰=0.25× 時尖峰僅 12 px 高、與雜訊 σ 8 px 同量級（`render_probe.json` C 段，provisional）。尖峰 vs 同底雜訊重抽的 patch ink 變化比：K=0.25/1/4 → 0.04/0.37/1.97（D 段；分母是整窗雜訊重抽，偏保守） | 但 **A3 的像素 CNN 0.981、斜率 1.000**（CITED）→ 在 A3 上渲染**沒有**把事件資訊丟掉；(i) 對「token/memory 為何只 0.75」不是首要解釋，對 NAB 類（尖峰淹沒小事件）更可能 |
| (ii) encoder 表徵 | 16×16 patch、全域 attention、空白 token 與有線 token 都帶全窗 context；尖峰 token 與正常 token 的差只佔 patch 內數個 px | 無（未載模型）。repo：RVIT≈PIX＜CLIP（E-ENC，不含 A3/A4）；A2 上 CLIP 勝 PIX +0.244（VUS）。A3 的 CLIP 線性 probe 0.935 < 斜率/CNN | 在 A3/A4 跑 PIX 與 CLIP 的同管線對照（目前缺）；以及 token→斜率的非線性/無監督可讀性（AUDIT-2 §4 的 1、2 未做） |
| (iii) L/M 池化與融合 | L=3×3、M=2×2 平均後，1 patch 事件佔 L 的 1/9、M 的 1/4；回投用 harmonic（min-like）→ 只有**所有**含該 patch 的 pooled token 都高才高；等於對事件**空間尺寸**做低通 | RAN：若 pooled 距離隨異常 token 占比線性，L/M 圖的事件峰值只有 P 的 **0.111／0.25**（OR 模型為 1.0，真值介於兩者，**未測**）。讀出展寬：FWHM 20→29.5 | **CITED 實測**：A3 P_ONLY 0.506 > FULL 0.455 > M_ONLY 0.376 > L_ONLY 0.306（`p11sc_per_series_arm.csv`，我重算）；NAB_Art 相反（L_ONLY 0.804 > P_ONLY 0.573）。→ L/M 是「大事件濾波器」，對點事件有害，這個方向與程式碼推導一致 |
| (iv) transductive memory × 重複異常 | M0：逐座標 median → 污染只看**該位置**的出現率；AP/OEWK：`min_r` 位置無關 → 只要**任何**參考窗口含像樣的尖峰 token，就會被匹配 | 蒙地卡羅（`memory_contam_sim.json`，T=1680、Poisson(9.5) 事件、w240/s60）：窗口含 ≥1 事件的比例 0.743（真實 A3 0.704，`evidence/vlm4ts_yahoo_window_density.csv`）；**每個 token 欄的事件率 0.086**（repo 稱 per-position 污染 2–12%）；含事件的 query 窗口，其 |i−j|>3 參考窗口中**平均 74% 含事件**，**≥3 個含事件的機率 0.998** | repo 以 per-position 2–12% 否證「污染」，這只適用 M0 的逐位置 median；對 AP/k3 位置無關匹配，相關的是窗口層級 74%。**但 A3 實測 OEWK 僅 +0.0146、PPM +0.024、PH +0.04**（CITED）→ 尖峰 token 在不同窗口間未必互相近；要量化需 token（見 §3.3 實驗 E4） |
| (v) 窗口→點讀出 | 15×15 patch 圖 → bilinear → top-60 → 4 窗平均；擴散固定在像素 | RAN：P-only FWHM 20、FUSED 29.5、ORIG 37 且偏移 −8（圖）。上限（CITED）：w240 AP 0.19、VUS 0.72–0.77；w28/w60 VUS 0.93–0.96 | **這是模型無關的上限**，且對 A3（win=24，容忍 ±12）剛好壓在邊界。真實分數上的讀出替代（RO-1）未執行 |
| (vi) 指標容忍 | VUS 容忍 ≤±win/2、對 ℓ 平均；A3 win 中位 24；區間 F1 的 TP 對寬偵測有利 | A2 同分數在 VUS 贏 DIFF、在 AP 輸 CHRONOS 3×（上表）；`DELTA` 理想分數的 VUS 只有 0.864（CITED） | 對同一份分數掃 win、報零容忍 AP、事件級 hit@k |

![讀出點擴散（numpy 重新實作；事件 patch 整欄被標為高分，所以曲線不對稱是 patch 內相位造成，不是讀出本身不對稱）](../figures/arch_readout_psf.png)

![合成 A3-like 窗口：尖峰=0.25×、1×、4× 季節半幅（紅線 = 16 px patch 格網）；4× 時正常波動被壓進下 20% 畫面](../figures/arch_render_probe.png)

**整體判斷（點異常）：** 依證據強度排序：(v)＋(vi) 的交互 > (iv)/(ii)（無監督距離 0.75 vs 監督 0.935）> (iii) > (i)。(v) 有模型無關的上限；(iii) 有實測方向（P_ONLY > FULL on A3）；(i) 在 A3 上被「像素 CNN 0.98」壓低重要性，但 **UNTESTED** 且只在合成上量過；(iv) 的窗口層級污染率很高，但實測增益小，因此機制不明。

### 3.2 逐項：長/脈絡型異常（區間事件，NAB/NASA）

| 候選 | 程式碼推導 | 證據 |
|---|---|---|
| (i) | 全域 min-max 對**水平位移**型事件不壓縮；但整序列線性 detrend 會吸收緩慢漂移型事件（擬合含異常）；事件 > 240 點時任何窗口都只看到片段 | detrend 吸收：UNTESTED。事件長度 72–816 點（CITED，`evidence/vlm4ts_optimization_points.csv` C01） |
| (ii) | 全域 attention 對形狀/情境是合適的；token 洩漏使事件資訊擴散到整窗（`ectx`，CITED） | E-ENC 分層：LONG 層 CLIP 優勢最大（X 0.442 vs 0.226；Z 0.620 vs 0.463，CITED） |
| (iii) | 池化對大事件是**加分**：L/M 平均抑制單 patch 雜訊；harmonic 要求 3×3 全高 | NAB_Art L_ONLY 0.804 vs P_ONLY 0.573；NAB_AWS 0.543 vs 0.437；A3/A4 反向（`p11sc_per_series_arm.csv`，我重算）。**P11SC erratum E1：POINT 層 282/282 為 Yahoo、LONG 層 116/121 為 NAB/NASA → 事件長度與資料來源完全共線**（CITED） |
| (iv) | 事件長度接近或超過窗口 → 事件佔參考窗口比例高 → median 原型被「異常」佔據（遮蔽）；k3＋時間排除可緩解 | RXF／MM-D：時間排除在 NAB 有效（F1 +0.0263）；P1 合成 `K3_ANTI_MASKING` 支持（CITED） |
| (v) | 擴散 20–37 點相對於 72–816 點事件可忽略；但邊界定位（onset/offset）仍受影響 | 理想上限只在點事件上算過（NOT computed for long events） |
| (vi) | NABDEV 的 `vus_win` 平均 140（A3 29.6；來源 `elayer_A_per_series.csv`，我重算；NABU 未計）→ 容忍 ±70 點，讀出擴散幾乎不計 | `elayer_A_per_series.csv` 重算 |

**判斷（長事件）：** (iii)＋(iv) 最重要；(v)(vi) 幾乎不是因素；**來源與長度共線**使「長度效應」目前無法與資料集效應分開（需要同底、只改事件長度的合成注入；`syn1/` 存在但我沒讀）。

### 3.3 實驗中互相混淆的配對，以及最小分離實驗

| 配對 | 為何混淆（有程式碼/結果依據） | 最小分離實驗（皆不需新 encode，除非註明） |
|---|---|---|
| (v) × (i)/(ii)：窗長 | G1 把 w240→w28 同時改變 px/點（1→8.6）、patch 內容、**與**讀出的點擴散（固定像素 → 5 點）。repo 已承認 w28 增益量級可由讀出幾何重現（I65_DIAGNOSIS §0.4，充分性而非因果） | **E1**：固定 w240 快取 token 與 M0/OEWK，只替換讀出：(a) RO-1 的 image-guided sharpening vs (b) 位置打亂的 placebo vs (c) 與 bilinear 等寬度的 Gaussian（dose 控制）。若 (a)>(c)≈(b)，讀出幾何是主因，不必假設「CLIP 在短窗看得更清楚」。反向：w28 的分數再以 w240 等效點寬（≈29 點×8.57 欄）模糊，看增益是否消失 |
| (iii) × (v)：P_ONLY vs FULL | FULL 的 FWHM 29.5、P-only 20（RAN）；兩者差同時含「L/M 資訊」與「更寬點擴散」。P_ONLY−FULL（A3 +0.051）因此不能全歸因 L/M 的資訊損失 | **E2**：用 `p11sc_score.py` 已存的 `sc_L/sc_M/sc_P`：把 P 圖以 5c/9a 等價的核（3×3 平均後 harmonic 回投）人工模糊成與 FULL 同 FWHM，再走同一讀出；比較 P_blur vs FULL vs P_ONLY |
| (ii) × (iv)：encoder vs memory | A3/A4 沒有 PIX/RVIT/RAWV（E-ENC 不含）；encoder 與 memory 的貢獻無法在 A3 分開。A2 上 CLIP−PIX=+0.244 不能推到 A3 | **E3**：2×2：{CLIP, PIX}×{M0, OEWK} 在 A3/A4（PIX 無需 encoder；`ee_arms.py` 已有 harness） |
| (iv) × (ii)：尖峰 token 在窗口間是否互相接近 | 位置無關 `min_r` 讓重複尖峰互相遮蔽的可能性很高（窗口層級 74%）；但 OEWK 實測增益小 | **E4**（需已快取 token、已讀標籤，僅診斷）：對含尖峰 query，比較 `d_{ijp}` 在「含事件參考窗口」vs「不含事件參考窗口」的分佈；以及 oracle purge（刪掉含事件的參考窗口）vs 等量隨機 purge 的 VUS/AP 差 |
| (v) × (vi)：讀出擴散 vs 指標容忍 | A2：同一分數 VUS 好、AP 差；A3 的 win=24 剛好落在讀出 FWHM（20–30）附近 | **E5**：同一組快取分數，報 win∈{0,4,12,24}、M1、event-level hit@k、區間 F1（含「一偵測一事件」的嚴格計數）；全部 CPU |
| (i) × (iv)（global min-max × memory 可比性） | 若改 per-window min-max，會同時破壞跨窗口可比性（memory 比對的前提） | **E6**：只改全域正規化：N1 ＝ 在 min-max 前以穩健邊界（如中位數±6 MAD）截斷極值（保留尖峰可見但不壓縮正常帶），N0 ＝ 現行；**不用** per-window 重縮放（會與 memory 混淆）。A3 100 條×25 窗≈2500 影像，量級很小，但需 encode（我未做） |
| (i) × (ii)：CLIP 輸入正規化 | 白底=1.0 vs 正規化後≈1.9，改變 conv1 輸入分佈；與任何 row/readout 變更混測會不可辨 | **E7**：只加 OPENAI mean/std，其餘全凍結，A3/A4/NAB 各取 20 條（需 encode；`AUDIT` v1 已要求獨立成單一介入） |

## 4. 「尚未被任何人檢查」的階段（依我的搜尋；「沒找到」≠「沒人做」）

1. **全域 detrend／min-max／ylim 的正規化選擇**（S1、S2）——沒找到任何改變它的執行結果。
2. **CLIP 輸入 mean/std**（I1）——僅有「不應混測」的設計敘述。
3. **畫布/線型/marker/抗鋸齒與 patch 格網對齊**（R1、R2、R3 的 step≠60）。
4. **縫合規則與窗內位置偏差**（RD3）：等權 4 窗平均；RAN 估計 53% 的時間點有一個窗口讓它落在最左/最右 patch 欄（那裡 attention 的 context 與 bilinear 邊界都不對稱），是否造成系統偏差沒有人測。
5. **top-60 列聚合**（RD2）：AUDIT-1 因 A3 上 ink 可及列中位 208>200 而 `TECH_BLOCKED_MECHANISM`，實際上也**沒有**替代聚合的執行結果。
6. **尺度內聚合形式**（harmonic 的 min-like 行為）：只測過尺度開關，沒測「harmonic→mean/max」。
7. **融合時的尺度正規化**（F1）。
8. **區間 F1 的 TP 計數規則與 VUS 的 250 門檻量化**（EV2、EV3）。
9. **跨序列/外部 normal reference**（MEM1 的另一半）。
10. **距離函數的非 cosine 家族**（D1；只測過白化）。

## 5. 未測設計選擇的排序（對「點異常」與「長事件」可能造成的影響）

排序依據：(1) 程式碼推導的機制強度；(2) 是否有模型無關的證據顯示它有上限；(3) 與其他因素的共線程度；(4) 驗證成本。這是我的判斷，不是結論。

| 排名 | 選擇 | 主要影響對象 | 理由 |
|---|---|---|---|
| 1 | 真實分數上的讀出替代（RD1/RD2；RO-1 已提案未執行） | 點異常，尤其 VUS win≈24 與 AP | 模型無關上限：w240 AP ≤0.20、VUS 0.72–0.77（vs 0.93）；真實 A3 只有 0.44–0.50；0 encode 就能做 |
| 2 | 無監督距離（D1/MEM4：min over all N、cosine、`ln_post` token） | 點異常 | 同批 patch 上 0.75 vs 監督 0.935 vs 斜率 1.0；memory 政策調整在 A3 只帶來 +0.015~0.04，說明瓶頸可能在「距離」而非「參考集」 |
| 3 | 全域 min-max/ylim/detrend（S1、S2） | 點異常（尖峰壓縮其餘）、緩慢漂移型長事件（被 detrend 吸收） | 合成顯示尖峰=4×時 51% patch 空白、正常帶 52 px；A3 上被「像素 CNN 0.98」部分抵銷，故排在 3 |
| 4 | L/M 尺度內聚合形式與尺度融合（B2、F1、P2） | 兩者（方向相反） | 點：P_ONLY>FULL（A3 +0.051）；長：L_ONLY 在 NAB_Art/AWS 大幅勝出。非單調 → 應做**尺度自適應**而非固定 /3 |
| 5 | CLIP mean/std（I1） | 兩者 | 實作疏漏的可能性高、成本低；但效果方向未知，且 ViT 對全白背景的適應性可能使它影響不大（NOT_VERIFIED） |
| 6 | 縫合與邊緣（RD3、R4） | 兩者；邊緣事件 | 53% 時間點含一個邊緣欄投票；A3 邊緣事件比例 21.6%（CITED C04，與均勻期望 21.4% 相同 → 未見事件集中在邊緣） |
| 7 | 區間 F1 計數規則與 VUS 量化（EV2、EV3） | 方法間比較的公平性 | 不改變分數，但可能偏袒寬讀出；成本極低 |
| 8 | 窗口長度與 step、畫布/線型（R1–R3） | 點異常 | w28 已知有效，但與讀出混淆（見 E1）；先分離再決定 |
| 9 | 跨序列 reference、mean/medoid prototype（MEM1、MEM2） | 長事件（遮蔽）、A3 重複異常 | 時間排除已知有效；A3 增量小 |
| 10 | EWMA span、門檻統計量（PP1、PP2） | 告警層（F1），不影響 VUS 排序 | 與讀出擴散疊加，但因果延遲約 7 點相對 VUS 容忍較小 |

## 6. 產出與重現

- `arch/arch_render_probe.py`：載入上游 `draw_image.py`（torch 以 stub 取代），輸出 `render_probe.json`、`render_probe.png`。
- `arch/arch_readout_probe.py`：numpy 重新實作 `unfold` 成員、ORIG/FIXED 回投、bilinear、top-60、縫合與理想偵測器的點擴散，輸出 `readout_probe.json`、`readout_psf.png`。
- `arch/arch_memory_contam_sim.py`：重複事件的窗口層級污染蒙地卡羅，輸出 `memory_contam_sim.json`。
- 所有數字（除標 CITED）可由上述腳本與 JSON 重現；CITED 者請回到所列 repo 檔案核對。
