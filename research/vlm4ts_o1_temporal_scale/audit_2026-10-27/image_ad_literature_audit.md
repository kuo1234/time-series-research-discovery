# ViT4TS / VLM4TS 之影像異常偵測側文獻與新穎性稽核（desk audit，唯讀）

- 稽核日期：2026-10-27；稽核錨點：`kuo1234/time-series-research-discovery@bf848e8`、`ZLHe0/VLM4TS@0be0fc5`。
- 範圍限制：無 GPU、未載入任何 CLIP/ViT 權重、未重跑任何 pilot、未讀取受限的 Yahoo 原始資料。所有影像 AD 公開倉庫皆為 `--depth 1` 淺層複製，commit 見表 A。
- 論文全文來源：多數為 alphaXiv 的 `get_paper_content(fullText=True)` 抽取文字（非原 PDF，數字可能含抽取誤差）；ICML 2026 RAD 為 PMLR 官方 PDF（pypdf 抽取）。arXiv 直連極慢（測試時單檔 22 MB PDF 耗時約 154 秒，我中斷等待後改走 alphaXiv，之後才知該請求其實完成），`openaccess.thecvf.com` 被 allowlist 擋下（未申請放行；ReMem 僅讀到搜尋摘要）。
- 狀態標記：`VERIFIED_METHOD`＝讀過方法段原文；`VERIFIED_CODE`＝讀過程式碼；`ABSTRACT_ONLY`；`UNVERIFIED_*`＝未讀。2026-06 之後的 arXiv 皆為**未經同儕審查的 preprint**。

## 0. 結論先行

1. **ViT4TS 的 Stage 1 在程式碼層是 `zqhang/Accurate-WinCLIP-pytorch@eef4f8c`（非官方 WinCLIP 重現）的改作，不是 WinCLIP+ 原樣。** `patch_scale`/`make_mask`、`harmonic_aggregation`、`compute_score`/`compute_sim`、`CLIP_AD.encode_image` 回傳六元組、`few_shot`、`(m_l+m_m+m_p)/3` + `nan_to_num` 的函式名、簽名與主體邏輯逐字同源。VLM4TS 的 README 與論文都沒有標示此來源；論文全文只在參考文獻列了 WinCLIP，且**完全未出現 MuSc、PatchCore、AnomalyDINO 的名字**（字串計數 0）。
2. **相對 Accurate-WinCLIP 有五處偏離**（§B.1–B.3）：(i) 記憶庫由「全部 patch（D×NL）」改為「每位置座標中位數」（K·225 → 225 tokens）；(ii) 視窗特徵由「視窗 token 子集重新過 transformer 取 CLS」改為「最後一層 patch token 的 3×3/2×2 平均池化」（論文 §Multi-Scale Embedding Extraction **有明言**以 kernel k、stride 1 的 average pooling 取得多尺度，並引 Jeong 2023 作為「penultimate patch map」的慣例，故此項是有聲明的替換，但 L/M 因此只是 P 的低通版、與 WinCLIP 視窗嵌入不等價這點未被討論）；(iii) 去掉 CLIP mean/std 正規化；(iv) 去掉語言分支與影像級尺度；(v) **off-by-one 是 VLM4TS 移植時引入**：所有走 `idx+1` 的公開重現都用 `arange(1, N+1)`，只有 VLM4TS 改成 `arange(0, N)` 卻保留 `idx+1`。
3. **「同一 resize/crop 套用於 reference 與 query」是 PatchCore、WinCLIP 系、AnomalyDINO、MuSc、UniVAD 等的事實標準**（逐一讀碼確認，§C-a）。但這是資料集（固定相機、物件大致對齊）所保證的，不是演算法保證的；有姿態/尺度/視角變異時，文獻的處理方式是**增強 reference（旋轉）、配準（RegAD）、旋轉不變特徵（GraphCore）、空間鄰域容忍（RAD/PatchCore）、或乾脆不與 normal 比較（2610.18295）**，沒有人採用「query 與 reference 刻意不同幾何」的設計。
4. **GX 的核心現象（同像素、不同 FOV/pad → 不同 token → 分數漂移）在影像 AD 文獻中有間接證據但沒有直接對應研究**：SCLIP/Registers/BoundarySupport 說明 ViT patch token 帶全域脈絡；2610.18295（preprint）顯示 zoom-out 只加在 test 影像時 normal-reference 方法掉 9.7–34.1 AUROC 點。
5. **(d) 的結論偏保守**：影像側「reference 可靠度/覆蓋/對齊」在 2026 年已高度擁擠（RAD、RAID、CleanCon、BoundarySupport、ProCon、SPARC、MeDS、ReMem…）。我只能指出兩個可證偽但窄的缺口（§C-d：D1 FOV/尺度非對稱失配、D3 k≤4 無標籤 reference 選擇），且 D1 很可能被 reference 端 zoom 增強吸收、D3 與你們自己的 S2 負結果同向。**不建議把「純影像 AD」當作高機率論文來源；若 pivot，價值在 evaluation protocol（crop/zoom/capture-shift），不在新 scorer。**
6. **兩個 owner 引用的條目需更正**：`proceedings.mlr.press/v306/zhang26ck.html` 的實際標題是 *Is Task-Specific Training Necessary for Anomaly Detection?*（ICML 2026, PMLR 306:156406–156436），方法名 RAD（Retrieval-based Anomaly Detection）；`10.1109/TIP.2026.3663923` 是 *Unified Anomaly Detection via Multi-Scale Contrasted Memory*（Jézéquel 等，TIP 35:2802–2815，2026-02-24），為**訓練式**記憶增強對比學習，與 frozen-encoder retrieval 無直接關係。

## A. 已驗證參考表

| # | 條目 | 場合/年 | 連結/ID | 我讀了什麼 | 程式碼（repo@commit:path） | 狀態 |
|---|---|---|---|---|---|---|
| A1 | PatchCore | CVPR 2022 | arXiv 2106.08265 | 實驗設定、§3 局部鄰域、Eq.7 | amazon-science/patchcore-inspection@fcaa92f：`src/patchcore/datasets/mvtec.py` L74-80；`patchcore.py` `PatchMaker.score`；`common.py` `NearestNeighbourScorer.predict`；`sampler.py` | VERIFIED_METHOD+CODE |
| A2 | WinCLIP / WinCLIP+ | CVPR 2023 | arXiv 2303.14814 | §4.2 窗口特徵、式(3)(4)(5) | 無官方碼可讀；讀非官方：A3、A4、A5 | VERIFIED_METHOD |
| A3 | Accurate-WinCLIP-pytorch（非官方） | 2024-12 | github zqhang/Accurate-WinCLIP-pytorch | 整檔核心函式 | @eef4f8c：`reproduce_WinCLIP.py` L157-175、L196-222、L267-274；`src/open_clip/transformer.py` L427-520 | VERIFIED_CODE |
| A4 | caoyunkang/WinClip（非官方） | 2024-03 | github caoyunkang/WinClip | 視窗遮罩、gallery、融合 | @a2ee822：`WinCLIP/model.py`；`WinCLIP/CLIPAD/transformer.py` L585-603、L683-760 | VERIFIED_CODE |
| A5 | anomalib WinCLIP | 2026-10 | openvinotoolkit/anomalib | 視窗索引、few-shot | @0cc8e63：`src/anomalib/models/image/winclip/torch_model.py` L262-297、L360-394；`utils.py` L169-210 | VERIFIED_CODE |
| A6 | 其他 WinCLIP 衍生 | — | SkiddieAhn/Code-WinCLIP、18baby/DS503_Unbiased_WinCLIP、Jay-zzcoder/clip-fsac-pp | 只 grep 索引板與 `idx+1` | @f7db326 / 473730b / 8869411 | grep-level |
| A7 | AnomalyDINO | WACV 2025（README） | arXiv 2405.14529 | §3.1–3.2、附錄 B、C.1、C.4 | dammsi/AnomalyDINO@b9d1c26：`src/backbones.py` L100-135、L159-174；`src/utils.py` L7-18、L72-137；`run_anomalydino.py` | VERIFIED_METHOD+CODE |
| A8 | MuSc | ICLR 2024（標頭） | arXiv 2401.16753 | §3.1–3.3、消融 | xrli-U/MuSc@b76b93d：`models/modules/_MSM.py`、`configs/musc.yaml`、`datasets/mvtec.py` | VERIFIED_METHOD+CODE |
| A9 | ReMem | CVPR 2026 Findings pp.7697–7705 | openaccess.thecvf.com（被擋）；github fork1917/ReMem | 僅搜尋摘要 | @0737324 已 clone **未讀** | ABSTRACT_ONLY |
| A10 | INP-Former | CVPR 2025（任務說明；README 無） | arXiv 2503.02424 | 摘要、引言、方法概述 | luow23/INP-Former@17d2653 **未讀** | PARTIAL |
| A11 | Dinomaly | CVPR 2025（標頭） | arXiv 2405.14325 | 摘要、§4.1 實作 | guojiajeremy/Dinomaly@1f252be **未讀** | PARTIAL |
| A12 | UniVAD | CVPR 2025（README） | arXiv 2412.03342 | CAPM 段 | FantasticGNU/UniVAD@64d3287：`UniVAD.py` L113-147 | VERIFIED_METHOD(CAPM)+CODE(transform) |
| A13 | InCTRL | CVPR 2024（README） | arXiv 2403.06495 | Eq.1-2 patch residual | mala-lab/InCTRL@2a08559 **未讀** | VERIFIED_METHOD(局部) |
| A14 | AnomalyCLIP | ICLR 2024 | arXiv 2310.18961 | DPAM 段 | zqhang/AnomalyCLIP@3911738：`test.py` L71、L90、L184 | VERIFIED_METHOD(局部)+CODE |
| A15 | AdaCLIP | （未核對） | arXiv 2407.15795 | 僅摘要/相關工作 | caoyunkang/AdaCLIP@b762ac4：grep 無 few-shot 記憶碼 | ABSTRACT_ONLY |
| A16 | PromptAD | CVPR 2024（README） | arXiv 2404.05231 | 未讀方法 | FuNz-0/PromptAD@0f86ce0：`PromptAD/model.py` L170-227 | VERIFIED_CODE(gallery) |
| A17 | APRIL-GAN | CVPR 2023 VAND workshop | arXiv 2305.17382 | few-shot 段 | ByChelsea/VAND-APRIL-GAN@f13b8a6：`test.py` L136-200、`test_few_shot.sh` | VERIFIED_CODE |
| A18 | RegAD | ECCV 2022（README） | arXiv 2207.07361 | 摘要、引言 | MediaBrain-SJTU/RegAD@5e2c1f8：`test.py` L37、L100-130 | VERIFIED_CODE |
| A19 | GraphCore | ICLR 2023（標頭） | arXiv 2301.12082 | 摘要 | 未找到/未讀 | ABSTRACT_ONLY |
| A20 | Santos 等 *Optimizing PatchCore for Few/many-shot AD* | 2023 | arXiv 2307.10792 | 摘要 | — | ABSTRACT_ONLY |
| A21 | FastRecon | （ICCV 2023，憑記憶） | 未能在 alphaXiv 找到 | — | — | **UNVERIFIED** |
| A22 | RAD *Is Task-Specific Training Necessary…* | ICML 2026 | https://proceedings.mlr.press/v306/zhang26ck.html ；PDF raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ck/zhang26ck.pdf；arXiv 2601.22763 | 摘要、§1、§3 記憶庫與空間條件段、§5.1 | longkukuhi/RAD@f6b6a1c **未讀** | VERIFIED_METHOD(局部) |
| A23 | *Unified AD via Multi-Scale Contrasted Memory* | TIP 35:2802–2815, 2026-02-24 | doi 10.1109/TIP.2026.3663923；前身 arXiv 2211.09041 | 僅摘要/元資料 | — | ABSTRACT_ONLY |
| A24 | RAID | 2026-02 preprint | arXiv 2602.19611 | 摘要 | — | ABSTRACT_ONLY |
| A25 | 2026 preprint 群 | 2026-05~10 | 2608.23295 CleanCon；2608.23299 BoundarySupport；2608.22082；2608.18585 SPARC；2607.04894 ProCon；2602.23013 SubspaceAD；2605.10628 Hyper-FSAD；2610.18295；2610.11489；2609.12454 Spatial-FAD；2609.03655 PL-SCEA | 摘要；SPARC 與 2610.18295 另讀指定段落 | 各自 repo 未讀 | ABSTRACT_ONLY（局部段落） |
| A26 | 已抓取但**未讀** | — | 2605.26676 MeDS、2511.10047 MuSc-V2、2608.04210 PADFormer、2606.29714 UniVAD v2、2609.05091 | — | — | UNVERIFIED_METHOD |
| A27 | 基準 | — | MVTec AD 2：arXiv 2503.21622；Real-IAD：2403.12580（CVPR 2024）；VisA：2207.14315（SPot-the-Difference） | 僅讀與姿態/光照/視角相關段 | — | PARTIAL；MVTec AD 原文與 MVTec LOCO 原文**未讀** |
| A28 | 局部性文獻 | — | MaskCLIP 2112.01071；CLIP Surgery 2304.05653；SCLIP 2312.01597；ClearCLIP 2407.12442；Registers 2309.16588（ICLR 2024） | 指定段落 | — | VERIFIED_METHOD(局部) |
| A29 | open_clip | — | mlfoundations/open_clip `src/open_clip/transformer.py` @v2.20.0、v2.24.0、v2.29.0 | `VisionTransformer.forward` 末段 | — | VERIFIED_CODE |
| A30 | VLM4TS 論文 | — | arXiv 2506.06836 | §3 匹配式、median-reference 段、引用掃描 | — | VERIFIED_METHOD |

## B. 機制比較

| 系統 | 預處理（ref vs query） | backbone / 取用層 | 記憶庫 | 匹配算子 | 聚合 | 尺度處理 |
|---|---|---|---|---|---|---|
| PatchCore | 同一 `transform_img`：Resize(256)→CenterCrop(224)→ImageNet mean/std（train/test 共用，`mvtec.py` L74-80）；CLI 的 `--augment` 被 `**kwargs` 吞掉、未使用；論文：不做增強 | WRN-50 layer2+3 | 全部 patch（局部鄰域聚合）+ greedy coreset | 全域 kNN（k=1 預設） | image score = patch 分數最大值；**論文 Eq.7 reweighting 於 `src/` grep 無對應** | 鄰域 patchsize=3 |
| WinCLIP+（論文） | 同一 pipeline | CLIP ViT-B/16+ 240 | R＝K 張 reference 的全部特徵（Eq.4 無位置下標） | min over r∈R ½(1−⟨F,r⟩) | Eq.5：三尺度**算術平均**；零樣本視窗重疊用調和平均（Eq.3） | 2×2、3×3 視窗 + penultimate patch |
| Accurate-WinCLIP（碼） | `model.preprocess`（含 OpenAI mean/std）改 Resize/CenterCrop 後，memory 與 test 共用 | 自製 open_clip；window＝**token 子集重新過 transformer 取 CLS**；patch＝最後一層（ln_post 前）token | `few_shot`：`memory[i].permute(2,1,0).reshape(D,-1)`＝**D×NL 全部 patch** | 全域 min | 對 L/M 做 `harmonic_aggregation`；`(m_l+m_m+m_p)/3` | 3×3、2×2 視窗 |
| caoyunkang WinClip | `self.transform`＝Resize→CenterCrop→Normalize（共用） | CLIPAD；窗口遮罩 token 子集+CLS 重編碼；scales(2,3,15) | 每尺度 gallery 為全部 reference 視窗 | 同尺度 gallery 的 max cos | `token_weights` 平均（非 idx+1） | 2、3、全圖 |
| anomalib WinCLIP | 模型自帶 transform | 同上，`masks+1` 處理 CLS 偏移 | 全部 patch 與視窗 | `visual_association_score` | 調和平均，各尺度 mean | (2,3)+patch |
| **ViT4TS（VLM4TS@0be0fc5）** | **ToTensor only（無 mean/std）**；memory 與 query 來自同一序列的視窗圖 | pip `open_clip` ViT-B-16-plus-240（laion400m_e31）；token＝最後一層、v≥2.24 為 ln_post 後 896-d；window＝**patch token 平均池化** | **每位置座標中位數**（`torch.median(mem, dim=0)`），含查詢視窗自身 | 全域 min over 225 個中位 token | L/M 走（有位移的）`harmonic_aggregation`；(L+M+P)/3→`nan_to_num` | 3×3(L)、2×2(M)，無影像級 |
| AnomalyDINO | `prepare_image`（Resize 短邊+Normalize，ref/test 共用）；**只對 reference 做 8 角度旋轉**；test 才做 PCA 前景遮罩；per-category 手設 mask/rotation 表 | DINOv2-S/14，448 或 672，`get_intermediate_layers` 預設（末層） | 全部 reference patch（+旋轉副本） | faiss kNN | 取最高 1% 距離平均（tail value at risk） | 解析度可調 |
| MuSc | Resize→CenterCrop→ImageNet mean/std（CLIP 權重也用 ImageNet 統計）；518 | CLIP ViT-L-14-336，層 [5,11,17,23]，r_list [1,3,5] 鄰域聚合 | **其他測試影像本身**（排除自己） | 對每張他圖取 patch→圖最近距離 | **取最小的 30% 區間平均**（`topmin_max=0.3`） | 多 degree 鄰域 |
| APRIL-GAN | 同 `preprocess` | ViT-L-14-336，層 6/12/18/24 | 每層全部 patch | 全域 min cos | 各層分數相加 | 層級 |
| PromptAD | WinClip 風格 transform | CLIP | `shot*grid*grid` gallery ×2 階段 | 全域 max/min | — | — |
| InCTRL | 同一 preprocess | CLIP 多層 | few-shot prompts 全部 patch | Eq.1：最近 patch | 多層平均 | 層級 |
| RegAD | 同 resize；support 固定檔 `support_set/*.pt` | STN 配準 + 特徵 | support（含推論期小角/90°旋轉、平移、翻轉增強） | Mahalanobis | — | STN `rotation_scale` |
| UniVAD | Resize+Normalize（共用） | 多編碼器 | K 張 normal | **組件內**匹配（C³ 分群遮罩約束） | 多層級 | 組件 |
| RAD | 同 preprocess | DINOv3 ViT-B/16，層 4/7/10/12 | 全部 patch + [CLS] 全域描述子 | **先以 CLS 檢索 K 個相容 reference，再在 ℓ∞ 半徑 ρ 內做空間受限 patch 匹配** | 層融合 w=0.25 | ρ 依資料集：MVTec 1、VisA 2、Real-IAD 0、3D-ADAM 1 |

### B.1 VLM4TS 與公開 WinCLIP 重現的血統與 off-by-one（回應主 agent 要求 1）

| 倉庫@commit | 索引板建構 | harmonic 檢查 | 備註 |
|---|---|---|---|
| **VLM4TS@0be0fc5** `src/models/model_utils.py` L26、L51 | `torch.arange(0, N)`（0 基） | `torch.isin(idx+1, mask_patch)` | 與 `clip_vision.py` L48 `index_select(tokens, 1, indices)`（tokens 無 CLS）搭配：**池化正確，aggregation 偏一格** |
| zqhang/Accurate-WinCLIP-pytorch@eef4f8c `reproduce_WinCLIP.py` L168、L216 | `torch.arange(1, N+1)` | `torch.isin(idx+1, mask_patch)` | 1 基 ID 同時是 `src/open_clip/transformer.py` L459-463 中 `index_select(x, 1, i)` 的索引——`x` 以 CLS 在位置 0，所以 patch ID 需 +1；`idx+1` 與之自洽 |
| SkiddieAhn/Code-WinCLIP@f7db326 `func_WinCLIP.py` L76、L109 | `arange(1, N+1)` | `idx+1` | 同上 |
| 18baby/DS503_Unbiased_WinCLIP@473730b `reproduce_WinCLIP.py` L168、L216 | `arange(1, N+1)` | `idx+1` | 同上 |
| Jay-zzcoder/clip-fsac-pp@8869411 `exp.py` L234 | `arange(1, N+1)` | （同檔系列） | 同上 |
| caoyunkang/WinClip@a2ee822 `CLIPAD/transformer.py` L587-600 | `arange(h*w)`（0 基）；CLS 另行 prepend | 無 `idx+1`：以 mask 賦值 + `token_weights` 平均 | 無此問題 |
| anomalib@0cc8e63 `torch_model.py` L278、`utils.py` L208 | 0 基 + 明確 `masks + 1`（CLS 偏移） | `patch_ids = arange(h*w)` 對 0 基 mask | 無此問題 |

結論：**所有沿用 `idx+1` 的公開實作都用 1 基板；VLM4TS 是唯一把板改為 0 基卻保留 `idx+1` 的**，故 off-by-one 為移植引入（根因：原碼的 1 基 ID 兼作 CLS 偏移索引，VLM4TS 因改用無 CLS 的 `tokens` 而把板改成 0 基，沒同步改 aggregation）。我另以純 numpy 重現（無 torch）：1 基板 0 個零覆蓋格、行 0 覆蓋為 [1,2,3,…,3,2,1]；0 基板有 1 個零覆蓋格 (14,14)，行 0 為 [2,3,…,3,2,1,2]；code 格 (0,0) 聚合的視窗集合恰等於「覆蓋真實格 (0,1)」的視窗集合，code 格 (0,14) 恰等於覆蓋真實格 (1,0) 者（換行）。與主 agent 的 CPU 驗證一致。H5 文件把此缺陷稱為「已知 `idx+1` defect」並刻意保留；本稽核補上的是**來源（移植引入）與公開重現的對照**。

### B.2 視窗特徵：WinCLIP 是「遮罩/子集重編碼」，VLM4TS 是「末層 token 池化」（回應要求 2）

- **WinCLIP 論文**：窗口嵌入 F^W_ij = f(x ⊙ w_ij)，即對遮罩後影像重新過編碼器；ViT 上可「丟掉被遮的 patch」只送未遮的 patch（類 MAE），窗口嵌入編碼的是窗口**內**的全域資訊（來自 class token）。零樣本視窗重疊以調和平均（式3）；few-shot 由 patch、小視窗、中視窗三個記憶庫各自做式(4)並**算術平均**（式5）。
- **公開重現**：A3 於 `transformer.py` L450-480 對每個視窗以 `index_select` 取「CLS+視窗 patch（已加位置嵌入）」→ `ln_pre`→ 完整 transformer → `ln_post`→`proj`，得到視窗級 CLS 嵌入（640-d）；A4 L683-760 同構；A5 L262-297 同構。三者都是**獨立前向**。
- **VLM4TS**：`clip_vision.py` `multi_scale_aggregation` 只對**一次前向**得到的末層 patch token 做 3×3（kernel 48）與 2×2（kernel 32）的平均池化，stride 1 patch。因此 L/M 分支是 P 分支的**局部低通版本**，與 P 高度相關；不具備 WinCLIP 視窗嵌入的「視窗內重新注意力」性質。論文 §Multi-Scale Embedding Extraction 明言「對基底 patch 特徵圖以 kernel k、stride 1 做 average pooling」，並以 Jeong 2023 為取 penultimate patch 特徵圖的慣例依據——所以替換**本身有聲明**；論文**沒有**聲明的是 (1) 程式碼血統（全文無 zqhang/Accurate/unofficial 字樣，README 亦無）、(2) 這使 L/M 退化為 P 的低通版而非 WinCLIP 的視窗嵌入、(3) 以 WinCLIP 為慣例依據的只有「penultimate patch map」一點。另：論文稱 penultimate、程式碼取的是 pre-projection 的末個 block 輸出（pip open_clip `output_tokens=True`）；二者是否同義有歧義（WinCLIP 論文的「penultimate」措辭同樣含糊），我不判定為不一致。
- 另：Accurate-WinCLIP 的 patch token 是 ln_post **前**的殘差流（舊 open_clip 行為）；VLM4TS 用未釘版本的 `open_clip_torch`（`requirements.txt` 無版本）。我讀了 open_clip `VisionTransformer.forward`：**v2.20.0 僅對 pooled 做 `ln_post`、tokens 未過 LN；v2.24.0 與 v2.29.0 預設 `final_ln_after_pool=False` 時對全部 token 做 `ln_post`**。→ 同一份 VLM4TS 碼在不同 open_clip 版本下餵給 `few_shot` 的特徵不同（LN 前/後）。請核對 owner 環境版本（未驗證）。

### B.3 末層 CLIP token 的空間局部性與輸入正規化（回應要求 3）

| 來源 | 與主題相關的主張（轉述） | 與 ViT4TS 的關聯 |
|---|---|---|
| SCLIP 2312.01597 | CLIP 的注意力圖在許多來源點間高度相似，作者據此認為 CLIP 學到對位置不敏感（spatial-invariant）的整體表示；密集預測需要 spatial-covariant 特徵，故提出 CSA | 末層 patch token 局部性弱 → 對其平均池化不會產生「窗口內語意」；也使 token 對整張圖的脈絡敏感（GX 現象的機理候選） |
| ClearCLIP 2407.12442 | 影像-文字對比訓練強調全域特徵而犧牲局部可分性；vanilla 分割圖可分解為雜亂的殘差支路與較乾淨的注意力輸出；改法：去殘差、self-self attention、去 FFN | 末層殘差支路含全域雜訊；ViT4TS 取的正是末層 token（且 v≥2.24 還經 ln_post） |
| MaskCLIP 2112.01071 | 不改權重即可得密集預測：取最後 attention 層的 value 特徵、移除 q/k | 末層 q-k 注意力的混合是密集特徵劣化的來源之一（作者設計的前提） |
| CLIP Surgery 2304.05653 | 自注意力在語意不一致區域間建立關聯，造成相反/雜訊視覺化；並非所有層皆有益 | 同上 |
| Registers 2309.16588 | 高範數 outlier token 出現在與鄰居相似、資訊量低的 patch；它們保存的位置/像素資訊較少（探針：位置預測 top-1 22.8% vs 一般 41.7%；像素重建 L2 25.23 vs 18.38），而攜帶全域資訊；**OpenCLIP B 與 L 皆有，DINOv2 僅 ≥ViT-L 才出現** | 折線圖以白底為主，大量低資訊均勻 patch → 這類 token 可能承載全域內容而非局部（**假說，未在 ViT-B-16-plus-240 驗證**）；DINOv2-S/B（AnomalyDINO 預設 S）不受此影響 |
| AnomalyCLIP 2310.18961 | 以 DPAM（Q-Q/K-K/V-V 取代 Q-K）精煉局部視覺語意，視覺編碼器凍結；程式碼 `test.py` L71、L90、L184：DPAM_layer=20、`features_list=[6,12,18,24]` | 影像 AD 社群改用**中間層**並修改末端注意力以取得局部 token |
| APRIL-GAN（碼） | `test_few_shot.sh`：ViT-L-14-336、層 6/12/18/24、image 518、4-shot；few-shot 記憶為各層全部 patch，分數逐層相加 | 同上 |
| MuSc（碼） | `configs/musc.yaml`：ViT-L-14-336、層 [5,11,17,23] | 同上 |
| Spatial-FAD 2609.12454（preprint 摘要） | 稱 CLIP 的全域對比預訓練缺乏空間監督，DINO 類模型學到空間一致的 patch 表示；以 DINO 親和先驗經 adapter 注入 CLIP | 僅作者主張，未讀實驗 |

**輸入正規化**：VLM4TS `draw_image.py` L152 只用 `transforms.ToTensor()`（[0,1]），未做 CLIP mean/std；Accurate-WinCLIP 用 `model.preprocess`（含 OpenAI mean/std）。純算術：以 OpenAI 統計，白(1.0)→(1.930, 2.075, 2.146)、黑(0.0)→(−1.792, −1.752, −1.480)；黑白對比在正規化空間為 1/σ≈(3.72, 3.83, 3.63)，未正規化時僅 1.0，即輸入對比縮為約 0.27 倍並多一個常數偏移（對 patch embedding 線性層相當於對比衰減＋偏置）。**我沒有找到專門研究「影像 AD 或折線圖輸入省略 CLIP 正規化」之文獻**；MuSc 反向地對 CLIP 權重使用 ImageNet 統計（與 OpenAI 統計接近），不構成直接證據。其對 ViT4TS 分數的影響屬未測量量，需要實驗（本稽核禁止）。

## C. 回答 (a)–(d) 與逐方法七項分析

### (a) 同一預處理是否已是標準？——是，已逐碼確認
PatchCore（單一 `transform_img`、論文明言不做增強）、WinCLIP 系三個重現（共用 transform）、APRIL-GAN（同 `preprocess`/`transform`）、PromptAD、AnomalyDINO（共用 `prepare_image`；唯一不對稱是**只對 reference 旋轉**，且 `mask_ref_images` 預設 False）、MuSc、UniVAD（`UniVAD.py` Resize+Normalize）、RegAD（同 resize；support 為固定檔）。例外只有 reference 端的**增強**，沒有任何一個刻意讓 query 與 reference 走不同幾何。PatchCore 論文稱位置不可知的記憶庫使其「較不依賴影像對齊」，並以局部鄰域聚合容忍小空間偏移。

### (b) 是否有文獻記錄 query/reference 幾何不一致的失敗？如何處理？
1. **GraphCore（ICLR 2023，摘要）**：記憶庫方法不處理特徵與其旋轉版本的關係，嚴重限制 FSAD 表現；解法＝旋轉不變的 VIIF 圖特徵。
2. **RegAD（ECCV 2022）**：以配準為代理任務，STN 預設 `rotation_scale`；推論期還對 support 做小角/90°旋轉、平移、翻轉增強（`test.py` L100-130）。
3. **AnomalyDINO（附錄 B.2/C.1）**：reference 必須涵蓋所有 normal 概念（Capsule 的印字被旋轉隱藏→誤判），1-shot 變異大；解法＝reference 旋轉增強（'agnostic' 預設）、'informed' 為手設 per-category 表（`utils.py` L72-137）。
4. **RAD（ICML 2026）**：ℓ∞ 半徑 ρ 允許小錯位/視角變化，ρ 依資料集手調（0/1/2）。
5. **2610.18295（preprint）**：test 影像隨機加亮度下降或 zoom-out，normal-reference 方法掉 9.7–34.1 AUROC 點（CSAD 97.7→68.1、SALAD 96.4→62.3）；其解法是**完全不與 normal 比較**（以合成異常訓練分類器）。這是與 GX 最接近的「只改 query 幾何」證據，但對象是 MVTec LOCO 的邏輯異常方法，非 patch-kNN。
6. **SPARC（2608.18585 preprint）**：在 MVTec AD 2 與 AeBAD-S（含工程化 shift）上，以 per-cell 子空間投影校正；PatchCore 影像 AUROC 於 MVTec AD 2 為 68.7→83.6、AeBAD-S 64.1→66.3；shift-free 的 VisA/RAD 變化小且不一（報告值為其表）。
7. **非 AD 但同構**：2610.11489（preprint）物件占影像比例（O2I）失配造成跨距離退化，12 個 backbone 中 9 個超過 80% 退化可歸因於 O2I 而非解析度；失敗**不對稱**（緊 query 對寬 gallery 較穩）；解法＝query 端 scale augmentation、crop rerank，不改 gallery。
- **基準**：VisA 論文描述各物件僅有輕微的光照與姿態/位置全域差異；MVTec AD 2 提供多光照測試與散裝物件位置隨機；Real-IAD 為 5 相機多視角。→ **標準基準的幾何變異小，這正是 identical-preprocessing 慣例可行的原因**，也意味著社群缺乏針對「crop/zoom/ROI 失配」的標準評測。

### (c) CLIP→DINOv2 是否降低位置/尺度敏感？——**沒有直接證據**
- 支持局部性優勢（非不變性）的證據：SCLIP/ClearCLIP/Registers（B.3）；AnomalyDINO 稱 DINOv2 的 patch 特徵與遮罩能力使其優於 ImageNet ViT；RAD 的編碼器排名為 DINOv3>DINOv2>iBOT>DINO>…>DeiT>MIM 系（解析度固定 224；擷取文字中未見 CLIP 列）。
- **反證/限制**：AnomalyDINO 仍必須對 reference 做旋轉增強，且自述某些物件需要旋轉不變特徵 → DINOv2 patch 特徵**並非旋轉不變**；RAD 以 DINOv3 仍須逐資料集調 ρ；AnomalyDINO 的結果隨輸入解析度變化（224/448/672/896 的消融）。
- 我**未找到**任何在固定管線下對 CLIP 與 DINOv2 比較「位置平移/尺度縮放敏感度」的研究。「換 DINOv2 就降低敏感」目前是**未驗證假設**。

### (d) 是否仍有非瑣碎、可發表、且不被 coreset／augmentation／registration／INP／MuSc 吸收的 few-shot memory-based 失敗模式？
**結論：沒有確證的；有兩個可證偽但窄的候選。**
- **D1：FOV/尺度/ROI 非對稱失配下的 ViT token 脈絡洩漏。** 動機：ViT patch token 帶全域脈絡（SCLIP、Registers）；BoundarySupport（2608.23299）顯示像素保留但脈絡被改動的 patch 其特徵不同且可作為更好的記憶參考；2610.18295 與 2610.11489 顯示 query 端 zoom 造成大退化且不對稱。
  - 可證偽測試（MVTec AD、VisA，單卡）：query 端 center-crop 比例 r∈{1, 0.8, 0.6} 與 zoom-out（補邊）因子 {1, 1.25, 1.5}；方法＝PatchCore(WRN-50)、AnomalyDINO-S/B、WinCLIP+；條件＝(i) reference 不變、(ii) reference 套同一變換（matched）、(iii) reference 加 zoom bank、(iv) query 端多尺度 TTA 平均。**H1**：ViT 類方法在 (i) 的 AUROC/AU-PRO 掉幅顯著大於 CNN（例如 r=0.6 差 ≥3 AUROC 點）。**H2（吸收判準）**：(iii) 或 (iv) 追回 ≥80% 差距 → D1 被增強吸收，結論為「無缺口」。H1 不成立亦直接證偽。
  - 風險：2610.18295 已顯示現象存在；若 H2 成立，只剩 protocol 價值。
- **D3：k≤4 時的無標籤 reference 選擇。** AnomalyDINO 附錄 B.2 與 1-shot 變異、Santos 2023（增強「可能但不保證」改善）、RegAD 用固定 support 檔、WinClip 倉庫 `seeds_mvtec/*.txt` 固定種子，都顯示 reference 選擇影響大但缺乏標準做法。CleanCon（2608.23295）比較 random/medoid/local/global coverage 選擇器，但情境是**含污染的訓練集選記憶**，不是挑 k≤4 張 reference。
  - 可證偽測試：MVTec AD/VisA 1/2/4-shot，每類別 ≥20 組隨機 reference；量測 oracle（事後最佳 k 張）與隨機的差距，檢驗一條無標籤規則（如 DINOv2 CLS 空間 medoid / 覆蓋最大化）是否追回 ≥50% oracle 差距。與你們 S2「5 條 label-blind 規則皆失敗」同向，**預期偏負**。
- **被吸收者**：reference 污染/純度（CleanCon、MeDS、`2608.22082`、HITL 記憶修正、ReMem）；位置容忍（RAD ρ、PatchCore 鄰域）；旋轉（AnomalyDINO、GraphCore、RegAD）；零樣本轉導（MuSc、MuSc-V2、ReMem）。

### 逐方法七項（(1) 解決的問題；(2) 未解限制；(3) 與 GX 的關係；(4) 同題其他方法；(5) 具體微改；(6) 是否常見工程技巧；(7) 公開資料單卡可行性）

| 方法 | (1) | (2) | (3) GX 關聯 | (4) 同題 | (5) 微改 | (6) 工程技巧？ | (7) 可行性 |
|---|---|---|---|---|---|---|---|
| PatchCore | 位置不可知記憶+鄰域聚合，降低對齊依賴 | 無增強；k=1；無 reweighting 於碼；對 FOV 失配無機制 | 全域 NN 不看位置，但 CNN 局部感受野使 FULL/PAD 失配影響可能小於 ViT（**假說**） | GraphCore、AnomalyDINO 旋轉、RAD | reference 端 zoom bank | 是（增強） | MVTec/VisA 單卡輕鬆 |
| WinCLIP / WinCLIP+ | 零/少樣本；視窗嵌入對齊語言；全 patch 記憶 | 視窗為獨立前向，成本高；位置不可知；CLIP 末層局部性弱 | ViT4TS 記憶＝中位數 1-shot 版 WinCLIP+，但視窗特徵被替換 | A3–A5、PromptAD、APRIL-GAN | 還原視窗重編碼 vs 池化的 ablation（對照 B.2） | — | 可行（anomalib 內建） |
| AnomalyDINO | DINOv2 patch kNN + 前景遮罩 + 旋轉增強 + top-1% 聚合 | 需手設 per-category mask/rotation（informed）；reference 涵蓋不足（B.2） | 最強簡單基線；提示「增強 reference」是標準答案 | SubspaceAD、Hyper-FSAD | reference 加 scale/crop 副本（D1 的 H2 控制組） | 是 | 可行 |
| MuSc / MuSc-V2 / ReMem | 轉導：用未標記測試影像互評；ReMem 迭代演化記憶以抗污染 | 假設異常稀少；MuSc 取最小 30% 區間均值，與 median 不同；ReMem 僅讀摘要 | **ViT4TS 論文 all-pairs 式＝MuSc MSM 結構（median 取代 lowest-30% mean），且未引用 MuSc**；代碼用的 median-reference 為其縮減版 | RAID、CleanCon | 以 MuSc 的區間統計取代 median 做對照（時序側） | — | MuSc 單卡可行（ViT-L 518）；ReMem 未讀 |
| INP-Former | 從**單張測試影像**抽內在正常原型（可學抽取器）+ 引導解碼器 | 需訓練；few-shot/零樣本為次要能力 | 與「測試序列自建記憶」同哲學（transductive prototype），但為學習式 | MuSc、Dinomaly | 不適用（訓練式） | — | 訓練式，單卡可行但非 frozen（僅讀摘要與方法概述） |
| Dinomaly | 多類別重建：Noisy Bottleneck、Linear Attention、Loose Reconstruction；resize 448→center-crop 392 | 需訓練；對 FOV 失配同樣依賴 center-crop 慣例 | 其 crop 慣例即「同一 FOV」假設 | RAD（宣稱免訓練追平） | — | — | 單卡可行（ViT-B/DINOv2） |
| UniVAD | 組件分群遮罩，**在同一組件內**做 patch 匹配 | 依賴分割品質；跨組件誤配（其自述動機） | 組件約束是「語意式對齊」，與位置無關 | RAD（全域檢索）、配準 | 時序側類比：依形態分群再匹配 | — | 需 SAM/DINO 等；單卡可 |
| InCTRL | 訓練一次後少樣本 in-context 殘差（Eq.1 最近 patch） | 需輔助資料訓練；仍用全 patch 最近鄰 | 同全域 NN | WinCLIP+、AnomalyCLIP | — | — | 可行 |
| AnomalyCLIP / AdaCLIP / PromptAD / APRIL-GAN | 零/少樣本 CLIP；中間層+DPAM；提示學習 | 末層 CLIP 局部性弱（B.3）；PromptAD/APRIL 少樣本仍為全 patch gallery；AdaCLIP 無 few-shot 記憶碼 | 支持「換層/改注意力」而非「調 scorer」 | MuSc、AnomalyDINO | 改取中間層 token 重做 ViT4TS Stage 1（時序側最便宜的對照） | 是（取中間層） | 可行 |
| GraphCore / RegAD / FastRecon | 旋轉不變特徵／配準 | 需訓練（RegAD）；FastRecon 未能核實 | 若 ViT4TS 的時間平移＝影像平移，則配準/平移不變為正解之一 | AnomalyDINO 旋轉增強 | 時序側：對 reference 做時間平移/縮放增強 | 是 | 可行（FastRecon 未驗） |
| RAD (ICML 2026) / RAID / TIP 2026 | 先 CLS 檢索相容 reference 再空間受限 patch 匹配；層融合 | 仍為全記憶 patch；ρ 需調；TIP 2026 為訓練式 | RAD「全域相容性檢索＋空間條件」是 **D1 的最近競爭者** | 2026 preprint 群 | 時序側：先以全域描述子檢索相近視窗再做 patch 匹配 | — | RAD 倉庫已 clone 未讀；單卡可行 |

## D. 已飽和 vs 仍開放

**飽和（再做新 scorer 無空間）**：MVTec AD（Dinomaly 影像 AUROC 99.6；AnomalyDINO 1-shot 96.6；SubspaceAD preprint 1-shot 影像 97.1/像素 97.5；RAD 單張 reference 像素 AUROC 96.7）；patch-kNN + coreset；換更強編碼器（RAD 的編碼器排序）；reference 旋轉增強；轉導式零樣本（MuSc→MuSc-V2→ReMem）；記憶污染/純度（2026-08 一組 preprint）；CLIP 文字提示系。
**相對開放**：MVTec AD 2（論文稱既有方法平均 AU-PRO 低於 60%，含多光照；測試 GT 在評測伺服器，私有測試集無法離線評）；Real-IAD（Dinomaly 影像 AUROC 89.3）；capture-shift（2610.18295）；姿態不可知（PADFormer 等，未讀）；k≤4 無標籤 reference 選擇；**crop/zoom/ROI 失配的標準化評測**（我未找到）。

## E. 任何提案必須打敗的最強簡單基線

1. **AnomalyDINO-S（448/672，rotation 增強，top-1% 聚合）**：1-shot MVTec 影像 AUROC 96.6（論文）。
2. **SubspaceAD**（DINOv2 + PCA 殘差，免記憶庫，preprint）：1-shot MVTec 97.1/97.5、VisA 93.2/98.2（影像/像素 AUROC）。
3. **PatchCore few-shot 調參版**（Santos 2023，摘要：超參與增強可改善）。
4. **WinCLIP+**：1-shot MVTec 93.1/95.2（論文摘要）。
5. **MuSc（批次零樣本）**：MVTec 97.8、VisA 92.8（AnomalyDINO Table 4 引用）。
6. **RAD 1-shot**：MVTec 像素 AUROC 96.7（vs 全資料 98.5）。
7. **對 D1 類實驗的必備控制**：(i) matched-transform 控制；(ii) reference 端 zoom/crop bank；(iii) query 端多尺度 TTA 平均（2610.11489 的做法）；(iv) 前景遮罩/ROI 裁切到物件（AnomalyDINO）；(v) 無位置資訊的 bag-of-patches。
8. **對你們時序側的直接對照（來自本稽核）**：把 ViT4TS 記憶改回 WinCLIP+ 式全 patch（K·225）或 MuSc 的 lowest-30% 區間統計；把 L/M 還原為視窗重編碼；改取中間層；補 CLIP mean/std；修正 `idx+1`。這些是**已知公開做法**，不構成新方法，但決定你們的 GX/G1 結論有多少來自「移植偏離」而非時序圖像本身。

## F. 無法驗證／未讀項目

- 官方 WinCLIP 程式碼（未找到，未檢查 Amazon 發布）；GraphCore 程式碼；FastRecon（未能在 alphaXiv 找到）。
- 已 clone 但**未讀**：ReMem、RAD、INP-Former、Dinomaly、InCTRL；僅 grep：Code-WinCLIP、DS503、clip-fsac-pp；`yongheng0011/WinCLIP` 因與 `caoyunkang/WinClip` 在大小寫不敏感檔案系統上目錄同名衝突而**未讀**（僅有程式碼搜尋命中）。
- 已抓全文**未讀**：MeDS 2605.26676、MuSc-V2 2511.10047、PADFormer 2608.04210、UniVAD v2 2606.29714、2609.05091；MRAD（ICLR 2026）僅搜尋摘要。
- ReMem 全文被 allowlist 擋（未申請放行，摘要足以判斷其角色）；TIP 2026 全文為 IEEE 付費牆，僅讀摘要/元資料；因 arXiv 直連過慢而未逐篇對照原 PDF。
- 會議年份僅憑 README/標頭者已標；AdaCLIP、MaskCLIP（ECCV 2022）、ClearCLIP、CLIP Surgery、SCLIP 的場合為記憶，未核對。MVTec AD 與 MVTec LOCO 原始論文未讀。
- GX 的數字（common-time MAD 0.08–0.14 vs 0.007–0.034、Spearman 未回復）取自任務說明，未重新驗證。
- open_clip 版本：已讀 v2.20.0/v2.24.0/v2.29.0 行為差異，但 owner 實際環境版本與 `main` 目前行為**未驗證**。
- 「DINOv2 降低位置/尺度敏感」「ViT-B-16-plus 末層 token 有 outlier 行為」「省略 CLIP 正規化的影響量」皆為**未驗證假說**。
- 2026-06 後的 preprint 未經同儕審查；alphaXiv 抽取文字的數字未逐一對照原 PDF。
