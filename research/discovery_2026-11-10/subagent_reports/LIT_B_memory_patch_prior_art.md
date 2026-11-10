# LIT_B：memory-based / patch-based AD、discord discovery、adaptive memory — 先前技術獨立盤點

作者：Literature Research Agent B　日期基準：2026-11-10
範圍：2019–2026，重點 2024–2026。語言：繁體中文，技術詞保留英文。

## 0. 偏離任務要求之處（必讀）

1. **沒有任何一篇做到「逐頁完整閱讀」。** 我把 arXiv PDF 以 pypdf 抽字後，只讀了與本題相關的段落（方法公式、消融、limitation）。標為 `PARTIAL` 者＝讀過方法公式或消融段落；標為 `SNIPPET` 者＝只讀到 web_search 回傳的摘要／片段，**不能當作我讀過方法**。沒有任何一列標 FULL。
2. 已下載但**未實際閱讀**（因此不列入「已讀」，其內容一律 `NOT_VERIFIED`）：VAND/APRIL-GAN（2305.17382）、AnomalyCLIP（2310.18961）、Sketching Multidimensional TS（2311.03393）。
3. 取不到全文、只靠搜尋片段：DAMP、MERLIN、MADRID、J-distance / K-distance discord、DRAG、Suzuki 2013、Hara 2015、InReaCh、Online-InReaCh、SPADE 細節、PaAno 細節、TS-RAG、TimeRAF。`cs.ucr.edu` 不在網路白名單，我沒有申請存取。
4. `PARTIAL` 以上的論文數：約 25 篇（見 §1 讀深欄）。**讀深普遍淺於「方法＋實驗＋消融＋limitation 全讀」的要求**，所有「某論文沒做 X」的陳述都限於我讀到的段落。
5. 沒有跑任何新實驗；我只做了：讀 PDF 文字、讀 TSB-AD 公開程式（raw.githubusercontent）、讀 snapshot 內的程式與文件。`stumpy` 預設 exclusion zone 我沒有核對成功，標 `NOT_VERIFIED`。
6. 所有「與 OEWK 的等價性」判斷是我對公式的代數／程式比對，**沒有數值驗證**。
7. 規則提醒：repo 內的標註資料都已被讀過；我引用的數字只來自**論文自己的結果**，不是對本專案資料的獨立確認。

## 1. Prior-art matrix

讀深：`P-M`＝PARTIAL（讀過方法公式／段落）；`P-A`＝PARTIAL（只讀到摘要＋引言）；`SN`＝搜尋片段；`CODE`＝讀過程式。

### 1A. 影像 AD：記憶體 / 檢索 / 污染

| # | 論文（年） | id / URL | 讀深 | 機制＋關鍵公式 | 對記憶體乾淨度／重複異常的假設 | 限制或消融（我讀到的） |
|---|---|---|---|---|---|---|
| 1 | PatchCore（2022） | arXiv 2106.08265 | P-M | locally-aware patch（鄰域 p×p 聚合，Eq.1）；greedy coreset；測試 patch 分數＝到記憶庫最近鄰距離，再以最近 b 個鄰居做 re-weighting（Eq.7）；影像分數＝max patch | 記憶庫＝**乾淨 nominal** 訓練影像（cold-start） | 對訓練污染敏感：SoftPatch 報告 noise 下 pixel AUROC 最多掉 3.7%（見 #14） |
| 2 | PaDiM（2020/21） | arXiv 2011.08785 | P-M | 每個空間位置一個 Gaussian；Mahalanobis `M(x_ij)=sqrt((x-μ_ij)^T Σ_ij^{-1}(x-μ_ij))`（Eq.2）；影像分數＝map 的 max | 乾淨 nominal；位置對齊（每位置各自統計） | 位置固定的統計，與 OEWK 的「不對位置」匹配相反 |
| 3 | SPADE（2020） | arXiv 2005.02357 | SN／摘要 | 先以全影像 kNN 選出少數相似 normal 影像，再做多解析度 feature-pyramid 對應 | 乾淨 nominal | 細節 NOT_VERIFIED |
| 4 | WinCLIP / WinCLIP+（2023） | arXiv 2303.14814 | P-M | 多尺度 window 特徵；同一像素的多個 window 分數以**調和平均**聚合（Eq.3，偏重趨近 0 即「正常」的分數）；多尺度（2×2/3×3/…）再聚合；WinCLIP+ 加 few-normal 視覺參考 | few-shot 參考為乾淨 normal | 文字分支與本題無關；VLM4TS 的 harmonic fusion 源頭 |
| 5 | **MuSc**（ICLR 2024） | arXiv 2401.16753 | P-M（深） | **LNAMD**：對 patch token 在 r×r（r∈{1,3,5}）做 adaptive average pooling，並跨 ViT stage l；**MSM**：Eq.1 `a_{i,l}^{m,r}(I_j)=min_n ‖p̂_{i}^{m,r}-p̂_{j}^{n,r}‖₂`（對每張其他影像 j，取該影像內所有 patch 位置的最小距離）；Eq.2 對 N−1 個分數取**最小 X% 的平均**（X=30%，「In the MSM module, we use the minimum 30% anomaly scores」）；Eq.3 對 stage 與 r 取**原始距離算術平均**；**RsCIN**：class-token 相似度圖 W=F_i·F_j，k-NN window mask M_k，Eq.5 `Ĉ=(Σ_k D⁻¹(M_k⊙W)C + C)/(K+1)` | 假設「多數影像的多數 patch 是 normal；異常 patch 只在少數影像找到相似 patch」；**影像視為獨立樣本，只排除自己（D_u\I_i）**；無時間鄰近排除 | Table 4（MSM 取樣策略，MVTec AD 的 AC/AS、VisA AC/AS）：min 96.8/94.1、91.0/98.4；max 83.8/92.9、74.9/95.7；mean 95.0/96.8、89.6/98.4；30%+mean 97.8/97.3、92.8/98.7。Table 10：把最小 Y% 去掉（只留 Y–30%）會變差。Table 5：RsCIN 對 AC 有增益（MVTec AUROC 97.4→97.8；VisA 90→92.8）。Limitation：test 集愈大時間/記憶體成本愈高；切 subset（42–167 張）下降 <1.1%(AC)/<0.2%(AS) |
| 6 | MuSc-V2（TPAMI 2026） | arXiv 2511.10047 | P-A | 加入 2D/3D、IPG、SNAMD（similarity-weighted pooling, SWPooling）、MSM、CAE、RsCon | 同 MuSc；影像獨立 | 公式未讀 → NOT_VERIFIED；Pith 機器審稿指出核心假設缺證據（二手，僅 SN） |
| 7 | **AnomalyDINO**（2024）— Appendix D 批次 zero-shot | arXiv 2405.14529 | P-M | 記憶庫 M_j＝其他所有 test 影像的**全部 patch pooled**（Eq.5）；因 M_j 含異常 patch 不能用 1-NN，改用 Eq.7 `s(p)=mean(L_α(D(p,M_j)))`，α=0.1%：**對 pooled 距離分佈的最低分位尾部取平均**；cosine distance | 明講「多數 patch 是 nominal」；只排除自己那張影像 | 附錄只示範，未見針對 α 或污染率的消融（我讀到的段落） |
| 8 | RAD（2026） | arXiv 2601.22763 | P-M | 多層記憶庫；**global-context retrieval**：以 CLS 的 cosine 取 Top-K 最相似乾淨影像 N_K(x)，再做 spatially-conditioned patch retrieval；Prop. D.1：若測試點即記憶體內點，retrieval 分數為 0（自檢索） | 乾淨 anomaly-free 記憶；MUAD | Table A5 消融：multi-layer／global retrieval／spatial conditioning 各有增益（MVTec P-AP 70.3→75.6）；limitation：儲存與延遲 |
| 9 | MRAD（ICLR 2026） | arXiv 2602.00522 | SN／摘要 | 用 auxiliary 資料建 image-level 與 pixel-level 兩層記憶庫（key-value），推論直接相似度檢索 | auxiliary 資料有標籤 | 細節 NOT_VERIFIED |
| 10 | RAID（2026） | arXiv 2602.19611 | SN | 階層向量庫（class/semantic/instance prototypes）檢索 | 乾淨模板 | NOT_VERIFIED |
| 11 | Mahalanobis PatchCore（2026） | arXiv 2605.27748 | P-M | 全域共變異數 whitening（shrinkage + Cholesky）後做 Euclidean NN＝Mahalanobis retrieval；streaming 建庫；摘要：MVTec 影像層 AUROC 接近 offline PatchCore，peak memory 5.41→2.78 GB | 乾淨 nominal 的 Σ | 消融細節未讀；摘要指出 Euclidean 忽略 anisotropy／相關性 |
| 12 | Witnesses Explain Anomalies（2026） | arXiv 2609.03826 | SN（低權重） | 玩具設定：在**被污染**的共變異數上 whitening 會抑制異常方向；ResNet-18 embedding：whiten ON 0.882 vs OFF 0.980（raw） | 污染 Σ | 單一小資料集片段，不可外推 |
| 13 | **SoftPatch**（2024） | arXiv 2403.14233 | P-M | coreset 前用 noise discriminator（LOF／nearest／Gaussian）給 patch 離群分數，過濾並把分數存入記憶庫做軟加權；預設 LOF-K=6、τ=0.15 | **記憶庫可能含異常**（noise ratio 0–0.15） | PatchCore noise 下 pixel AUROC 最多降 3.7%；Table 1/2 在 MVTecAD-noise-0.1 |
| 14 | InReaCh（ICCV 2023） | 無 arXiv id；CVF open access | SN | 跨影像「channel」：只保留跨影像**互為最近**的 patch 對作 nominal 集合（高精度）；GitHub 自述 99.9% nominal-patch precision、容忍 ≤40% 污染 | 完全無標註；**假設異常彼此異質（不重複）** | 二手：Beyond Academic Benchmarks（2503.23451）指 InReaCh 仍不勝多數 one-class（SN） |
| 15 | Online-InReaCh（ECCV 2024） | ECVA 07868 | SN | 在線維護 nominal channel 模型，適應 non-stationary 分佈 | 無標註串流 | 細節 NOT_VERIFIED |
| 16 | FUN-AD（2024） | arXiv 2411.16110 | P-A | 兩個觀察：normal–normal 配對距離平均較小；互為最近的配對多為同類；IRMB 迭代重建記憶庫做偽標籤＋loss | 無標註；**假設 normal 變異小於 anomaly** | 需訓練；細節未讀 |
| 17 | BAAF / Universal Transformation（2026） | arXiv 2602.13091 | P-A | bootstrap aggregation：多個獨立訓練的 one-class 偵測器過濾訓練集 | 異常稀少且異質 | 細節未讀 |
| 18 | BoundarySupport（2026） | arXiv 2608.23299 | P-A | 摘要：**把真實缺陷影像中的 GT-normal patch 放入 DINOv2 記憶庫候選池**，P-AP 73.34→76.95（編碼器、分數、記憶庫大小固定）；距缺陷 2 個 patch 內的 normal patch 貢獻 94.70% 增益 | 乾淨記憶庫「不夠用」：缺陷附近 normal 脈絡缺失 | 證據來自**有標籤** GT-normal；預印本 |
| 19 | ProCon（2026） | arXiv 2607.04894 | P-A | 記憶檢索改成 soft normal projection，殘差為異常證據；seed 擾動記憶庫＋median＋layer consensus | 乾淨記憶 | 細節未讀 |

### 1B. 幾何：hubness、anisotropy、dense feature

| # | 論文（年） | id / URL | 讀深 | 機制 | 與本題關聯 |
|---|---|---|---|---|---|
| 20 | Suzuki et al., Centering Similarity Measures to Reduce Hubs（EMNLP 2013） | aclanthology D13-1058 | SN | 把原點移到資料 centroid 抑制 hub（內積相似度） | global centering；假設 i.i.d. |
| 21 | Hara et al., Localized Centering（AAAI 2015） | doi 10.1609/aaai.v29i1.9629 | SN | 針對「大樣本型」hubness 的局部 centering，使用 k 近鄰的局部 centroid | 在 N 大（窗口數多）時 global centering 不足 |
| 22 | Hubs and Hyperspheres（2023） | arXiv 2303.09352 | P-A | 證明 hypersphere 上均勻分佈可消除 hubness；提出 noHub；**transductive FSL** | 與「test set 即記憶體」同構的 transductive 設定；分類而非 AD |
| 23 | ViT Needs Registers（ICLR 2024） | arXiv 2309.16588 | P-M | 高範數 outlier token 出現在低資訊背景 patch（與鄰居相似的 patch）；加 register token 修復；linear probe 顯示 outlier token 的位置／像素資訊較少 | 渲染折線圖大面積空白背景＝相似 patch 多；OpenCLIP 在 LOST 上似乎對此穩健（Registers 附錄片段，**非 AD 結論**） |
| 24 | SCLIP（2023）／ClearCLIP（2024）／NACLIP（2024） | 2312.01597／2407.12442／2404.08181 | P-M | SCLIP：correlative self-attention；ClearCLIP：移除 residual connection、self-self attention、捨棄 FFN，指出 dense 預測雜訊主要來自 residual；NACLIP：加入鄰域注意 | 針對**分割／對齊文字**的 CLIP patch 修正；對「patch↔patch cosine 檢索」是否有益**這三篇都沒測**（我讀到的段落） |

### 1C. 動態／持續／test-time memory

| # | 論文（年） | id | 讀深 | 機制 | 假設與限制 |
|---|---|---|---|---|---|
| 25 | TimeRep（2025） | arXiv 2509.12650 | P-M | TSFM 中間層表徵＋記憶庫；分數＝到最近記憶項的距離；**TTAMB**：推論時若新子序列到記憶庫最近鄰距離超過 novelty threshold（訓練表徵最近鄰距離分佈的第 80 百分位）就加入記憶庫；UCR Archive 250 條 Top-1 accuracy：Ours(center) 77.6、DAMP 63.2、SCRIMP 41.6（論文表 1） | 初始記憶來自訓練（乾淨）；**插入規則是 novelty 而非 normality → 遇異常會被收進記憶**（我從規則推論，論文未討論污染） |
| 26 | PaAno（ICLR 2026） | arXiv 2602.01359 | SN | 訓練 1D-CNN patch encoder；訓練 patch 記憶庫 K-means 壓成 10%；推論＝k=3 最近原型 cosine distance 平均；TSB-AD 稱第一；附錄提及線上更新 | 需訓練；記憶來自訓練資料 |
| 27 | PatchCore 持續學習：CL benchmark（2024）、CADIC（2025）、HITL memory-bank correction（2026） | 2403.15463、2511.08634、2608.17775 | SN | 增量平均／增量 coreset／人工修正記憶庫 | 皆假設串流資料乾淨；HITL 摘要明言更新信號為「假設乾淨的訓練串流」 |
| 28 | Total Online AD（2023） | arXiv 2305.15652 | SN | 線上同時更新 prototype 記憶庫與特徵 | 需優化 |
| 29 | MEMTO（NeurIPS 2023） | arXiv 2312.02530 | P-M | Gated memory module（prototype items，K-means 初始化、incremental 更新）＋重建；latent＋input bi-dimensional deviation 分數 | 訓練時記憶進入重建，非 exemplar kNN |
| 30 | RATFM（2025）／TS-RAG（NeurIPS 2025）／TimeRAF（2024） | 2506.02081／2503.07649／2412.20810 | SN | 檢索相似 normal 範例作為 TSFM 的 in-context／補強（RATFM 為 anomaly detection；TS-RAG、TimeRAF 為 forecasting） | 檢索庫為乾淨外部知識庫；非 transductive |

### 1D. 時序：discord、kNN TSAD、rendered TS

| # | 論文（年） | id / URL | 讀深 | 機制＋公式 | 假設／限制 |
|---|---|---|---|---|---|
| 31 | **Yeh et al., Matrix Profile for AD on Multidimensional TS**（2024） | arXiv 2409.09298 | P-M | MP 擴充為 **k-th nearest neighbor（k>1）以緩解 twin-freak**；因「找第 k 個鄰居時要排除前 k−1 個鄰居的 trivial match」，不能直接用 QuickSelect，提出 exclusion-aware 高效 kNN 選擇；119 條多變量資料（TimeEval）；Fig.12：**unsupervised 資料 k>1 提升效能，k=15 通常較佳；semi-supervised（訓練集乾淨）時 k 影響很小**（因為 twin-freak 不會發生） | **unsupervised self-join（test 即記憶體）**；結論僅限其 119 條多變量資料 |
| 32 | **MMPAD**（Yeh，2026，TSB-AD 提交報告） | arXiv 2604.02445 | P-M | 在 TSB-AD 協定下 self-join；exclusion zone ℓex=⌊0.5m⌋；Alg.1：取 2kℓex 候選排序後依序接受，**若候選為「先前已接受鄰居的 trivial match」則跳過**，取第 k 個；單變量主搜 k∈{1,5,10,15}：VUS-PR 取 k=5（tuning-split 0.4256）、rank 取 k=10（0.4038）；單變量平均 VUS-PR 0.4399（Sub-PCA 0.4234）；多變量 0.3539（CNN 0.3130） | 報告自述：單變量對「broader or repeated anomalous behavior」仍弱於 Sub-PCA（Conclusion 片段）。**tuning-split 上選 k（不是 k=1）＝作者承認 1-NN 非最佳** |
| 33 | TSB-AD KNN 基準實作（程式） | github.com/TheDatumOrg/TSB-AD，`TSB_AD/models/KNN.py` | CODE | pyod 的 kNN：滑窗轉成向量；`kneighbors(n_neighbors=…)`（自身被排除）；`method='largest'` 即第 k 近鄰距離；類別預設 `n_neighbors=10`（TSB-AD 實驗用 HP 未核對） | **只排除自己，沒有 trivial-match 排除**（程式確認）；窗口 stride 是否為 1 我沒核對 → 推論：重疊窗口會成為彼此的近鄰（`NOT_VERIFIED`） |
| 34 | TSB-AD `MatrixProfile.py` | 同上 | CODE | `stumpy.stump(X, m=window)`，取 `profile[:,0]`＝1-NN；padding 後當分數 | 預設 exclusion zone 由 stumpy 決定（NOT_VERIFIED） |
| 35 | DAMP（KDD 2022） | cs.ucr.edu/~eamonn/DAMP_long_version.pdf | SN | left matrix profile（只比較過去）：「flags the first occurrence」，解 twin-freak；可串流 | 因果；第一次出現的異常被抓、重複出現者不會 |
| 36 | J-distance discord（Huang 2015）、K-distance discord、m-th discord（DRAG） | 見 arXiv 2304.01660 related work；GraphTS（PLOS ONE 2023）；ACM 3507473.3507483 | SN | 以「第 k/j 個**非重疊**最近鄰」距離（J-distance）或「k 個非重疊最近鄰距離和」（K-distance）定義 discord，專為 twin-freak | 來源間對誰先提出有出入（GraphTS 稱 DRAG 的 m-th discord；他處稱 Huang 2015 J-distance）→ 我不判定歸屬，僅標「k-th 非重疊 NN discord 為 2015 年前後既有概念」 |
| 37 | MADRID（ICDM 2023） | 僅見片段 | SN | 對一組長度（m/3–3m）跑 DAMP，彙整長度正規化的 discord 表 | multi-length；細節 NOT_VERIFIED |
| 38 | **VLM4TS / ViT4TS**（AAAI 2026） | arXiv 2506.06836；upstream code 0be0fc5 | P-M＋CODE | 窗口 Lw、stride ⌊Lw/4⌋；CLIP 倒數第二層 patch；kernel k 平均池化多尺度；**論文公式** `S_i^{(k)}[p]=median_{j≠i} U_ij[p]`，`U_ij[p]=min_r(1−cos(L_i[p],L_j[r]))`；median-reference 變體 `˜S=min_r(1−cos(L_i[p],V[r]))`，`V[r]=median_j L_j[r]`（逐位置逐維 median）；跨尺度**調和平均**；再以 row q-quantile 收成 1-D | **程式（model_utils.py L94–112，我讀過）實作 median-reference：`torch.median(mem, dim=0)` 跨窗口逐位置逐維，再 normalize，query 對所有 reference 位置取 `0.5*min(dissim)`；沒有 per-window min 再跨窗口的路徑，也沒有 window_id 排除**。論文本身把 median-reference 描述為主實驗版本，all-pairs 在附錄 |
| 39 | Decade Review（2024） | arXiv 2412.20512 | SN | 討論 discord＝與最近鄰距離最大 | 綜述 |

## 2. OEWK 等價性分析

### 2.1 精確定義（取自 repo 程式，非口頭描述）

來源：`research/vlm4ts_o1_temporal_scale/i65_point_bottleneck/paper11_c/mm_score.py`（`pairdist`、`ostat`）、`p11_common.py L31`、`C_MECHANISM_SELF_REVIEW.md §1`。

- 單位向量 u＝x/‖x‖（OEWK 之 `cos` 臂）。對每個 query 窗口 i、query patch 位置 p、參考窗口 j：`D_ij[p] = ½ · min_{p'} (1 − ⟨u_{i,p}, u_{j,p'}⟩)`（`pairdist`：`0.5 * min_r (1 - cos)`）。
- `vsets`：允許集 `J_i={ j : |i−j| > OVL }`（OVL=3，與任務敘述一致）。
- `ostat(…,'k3')`：`torch.kthvalue(D_i[p, J_i], 3)`，即在允許集中取**第 3 小**。
- `fuse`：L、M 兩尺度做 `harmonic_fast`（空間擴展），P 不擴展，三者**算術平均**，再 bilinear 與 stitch。

窗口 240、stride 60（任務敘述；repo `RESEARCH_REVIEW.md` 亦載 w240／ratio 4）：兩窗口起點差 60|i−j|，樣本重疊 ⇔ 60|i−j| < 240 ⇔ |i−j| ≤ 3。**所以 |i−j|≤3 排除＝排除所有與 query 窗口有任何樣本重疊的窗口**（算術推導，非實驗）。

### 2.2 逐項對應

| 元件 | 最接近的先前技術 | 等價程度 | 差異 |
|---|---|---|---|
| (a) 對每個參考窗口 j，取 query patch 對該窗口所有 patch 的最小 cosine 距離 | ① ViT4TS 論文公式 `U_ij[p]=min_r(1−cos)`（arXiv 2506.06836 Methodology）；② MuSc Eq.1 `min_n ‖p̂_i^m − p̂_j^n‖₂`（arXiv 2401.16753 §3.2） | **數學等價（對 ①，除常數 ½ 與單位向量化；對 ②，除 L2 與 cosine 的單調關係——單位向量下 ‖a−b‖²=2−2cos，故排序等價）** | ① 是論文公式，**但上游程式（0be0fc5）沒有實作它**（見 #38）；故 OEWK 的 per-window min 是「照論文公式實作」，不是照程式。② MuSc 的單位是**獨立影像**，OEWK 的單位是**重疊窗口** |
| (b) 在參考單位上取第 k 小（k=3） | ① ViT4TS median（`median_{j≠i}`）＝同一個 order-statistic 家族、在 50% 分位；② MuSc Eq.2 **最小 30% 的平均**（lower-tail trimmed mean）；③ AnomalyDINO 批次：pooled 距離最低 α=0.1% 的平均（Eq.7）；④ kNN 異常分數第 k 近鄰距離（TSB-AD KNN `method='largest'`，程式確認）；⑤ k-th／K-distance／J-distance discord（SN）；⑥ MMPAD／2409.09298 的 k-th NN | **k=3 的單一順序統計量不是上述任一者的字面等同，但屬於同一家族（lower-tail L-statistic / k-th NN）；視為 near-equivalent，不可主張新穎** | MuSc 用「比例」(30%)、OEWK 用「個數」(k=3)：N（窗口數）變動時對應的分位不同——此差異**先前文獻沒有討論**（見 §3 Q1）。MuSc Table 4 在其資料上顯示 min（k=1）明顯遜於 30%-mean（pixel AUROC 94.1 vs 97.3）；這是 MuSc 設定的證據，**不能轉移到 OEWK k=3** |
| (c) 時間排除區（|i−j|≤3） | Matrix Profile 的 trivial-match exclusion（MMPAD 引 [7]；ℓex=⌊0.5m⌋；2409.09298 明述要避免 trivial match） | **概念等價**（排除與 query 重疊或鄰近的候選） | ① MP 的排除區以**子序列起點**計；OEWK 以**窗口序號**計，且 240/60 下恰等於「無樣本重疊」，比 MMPAD 的 ⌊0.5m⌋ 慣例寬——**僅在假設 m=240 時**才可直接比較（⌊0.5m⌋=120 樣本＝2 個 stride，OEWK 排除到 180 樣本＝3 個 stride）；MMPAD 的 m 實際由自相關週期估計決定（MMPAD §3.2），並非 240；② MuSc、AnomalyDINO、ViT4TS 都只排除自己（j≠i），沒有時間排除，因為其單位是獨立影像 |
| (d) (a)+(b)+(c) 套在 transductive 記憶體 | **全向量版本：MMPAD／2409.09298 ＝ transductive self-join ＋ exclusion zone ＋ k-th NN（k=5/10/15）**，且 unsupervised 設定下 k>1 優於 k=1（Fig.12） | **在「窗口全向量 z-norm Euclidean」距離下，(b)+(c)+(d) 的組合已有直接先例** | OEWK 的窗口距離是「query patch 對參考窗口 patch 集合的 min」（patch-set 的單向 Chamfer 式距離，**非 metric、不對稱、不可 MP 化**），特徵為 CLIP 凍結 token，輸入為渲染折線圖 |

### 2.3 一個我認為實質的差異：鄰居間 trivial match

- MMPAD Alg.1 與 2409.09298 明確要求：第 k 個鄰居必須排除「**先前已接受鄰居**」的 trivial match（Alg.1 第 10 行）。
- OEWK 的 `ostat` 只過濾「與 query 的」重疊（`vsets`），取 `kthvalue` 時沒有處理被選中的第 1、2、3 個鄰居彼此是否為重疊窗口（程式確認：`v = Dt[i][:, list(S)]` 後直接 `kthvalue`）。
- 後果（推論，未用資料驗證）：若某個重複圖樣出現在連續重疊的窗口 j、j+1、j+2（彼此重疊 75%、50%、25%），這三個窗口可同時是 k=3 的前三名，k=3 的有效獨立鄰居數可降到 1。這與 MP 針對 twin-freak 的目的相衝突。**這點是否影響 OEWK 的結果是經驗問題，我沒有檢驗。**

### 2.4 什麼是「先前技術沒有涵蓋」的（嚴格版）

只能寫「在我讀過／搜尋到的範圍內未發現」，**不等於沒有人做過**：

1. 「per-reference-window 的 patch-set 最小距離 → 跨窗口第 k 小 → 窗口層級時間排除」**作為一個整體，套在 CLIP 凍結 patch token 的渲染折線圖、transductive 記憶體上**：未發現。但三個子操作各有直接先例，全向量類比（k-th NN＋exclusion＋self-join）就是 MMPAD。
2. 以**個數 k**（相對於 MuSc／AnomalyDINO 的**比例**）定義 order statistic 並與重複次數／窗口數的關係：未發現。
3. 「窗口數 N 隨序列長度變動時 k 或分位的校準」：未發現。
4. 「k 個被選鄰居彼此的非重疊約束」放到 patch-set min 距離上：未發現（MP 有，見 2.3）。
5. 以上都不代表有效；ViT4TS repo 的既有證據都在已讀過的標註資料上，無法獨立確認。

## 3. 開放問題（論文未回答）

每題列 3–5 篇最接近的論文與精確差異。

**Q1　transductive 記憶體中，order statistic 的「秩」該如何隨 N、污染率、重複次數調整？**
- MuSc（2401.16753）：lower-30% 平均；比例固定；影像獨立；消融只測 Y–30% 區間（Table 10）。
- AnomalyDINO 批次（2405.14529 App. D）：α=0.1% pooled 分位；未見針對 α 的消融（我讀到的段落）。
- 2409.09298 Fig.12：k 從 1 到 15 單調改善（unsupervised），k=15 通常佳；但**沒有以 k 與「異常重複次數」的關係為變數**。
- MMPAD（2604.02445）：k∈{1,5,10,15}，在 tuning split 選 k；未建模成函數。
- ViT4TS（2506.06836）：median（固定 50%）。
- 差異：以上都沒有把 k（或分位）與窗口數 N、異常占比、異常事件跨越的窗口數（≈ 事件長度/stride + window/stride）關聯起來；窗口間 75% 重疊使「樣本獨立」假設失效。

**Q2　被選中的 k 個鄰居彼此重疊（effective k）如何處理？**
- MMPAD Alg.1、2409.09298：明確排除先前鄰居的 trivial match。
- DAMP：left-only 避免 twin-freak，另一種解法。
- K-/J-distance discord（SN）：k 個**非重疊**最近鄰。
- MuSc／AnomalyDINO：單位為獨立影像，問題不存在。
- 差異：全部是全向量距離或獨立樣本；**沒有針對 patch-set 最小距離（不對位置匹配）的版本**，也沒有量測重疊窗口間 patch 位置錯位（stride=60 vs patch=16px）是否讓 min 吸收掉平移而放大 trivial match。

**Q3　exclusion zone 寬度應怎麼定？**
- MMPAD：ℓex=⌊0.5m⌋；2409.09298：只說要避免 trivial match（段落未見寬度消融）。
- ViT4TS：只排除 j=i；MuSc／AnomalyDINO：同。
- TSB-AD KNN（程式）：沒有排除。
- 差異：沒有人研究「渲染影像下，內容重疊（以 patch 計）而非起點距離」應如何決定排除寬度；也沒有人量測窄排除（只排除自己）與「無重疊」排除在同一資料上的差。

**Q4　per-unit min 再取順序統計量 vs pooled kNN？**
- MuSc（per-image min，再 lower-tail mean）、AnomalyDINO（pooled 低分位）、PatchCore（pooled，b 近鄰 re-weight）、RAD（先 CLS Top-K 影像，再 patch 檢索）、ViT4TS（per-window min→median；程式為 median-reference）。
- 差異：沒有任何一篇在同一資料上比較「per-unit min→order stat」與「pooled k-th」；兩者在「單一重複圖樣占多個 patch／多個窗口」時行為不同。

**Q5　記憶體污染下的幾何：centering / whitening / cosine。**
- Suzuki 2013、Hara 2015：centering／localized centering，目標是分類 hubness，假設 i.i.d. 且無異常重點。
- Mahalanobis PatchCore（2605.27748）：乾淨 Σ 的 whitening。
- Witnesses Explain Anomalies（2609.03826，SN，低權重）：污染 Σ 的 whitening 會抑制異常方向。
- Hubs and Hyperspheres（2303.09352）：transductive FSL，hypersphere 均勻化消除 hubness。
- Registers（2309.16588）：高範數 outlier token。
- 差異：沒有任何一篇在「**記憶體＝帶異常的 test 序列本身**＋渲染折線圖大面積空白背景」下檢驗 global mean／covariance 是否被異常拉動。（repo 的 C 臂是這個方向；`C_MECHANISM_SELF_REVIEW.md` 已自承不新穎。）

**Q6　跨尺度分數校準。**
- MuSc Eq.3：跨 stage 與 r 對**原始距離**算術平均；WinCLIP Eq.3：同尺度內調和平均；ViT4TS 論文：跨尺度調和平均（程式為算術平均，依 repo `RESEARCH_REVIEW.md`，我只核對到 OEWK 的 `fuse` 為算術平均）。
- 差異：沒有看到對各尺度距離分佈做 rank／z-score 校準的實驗；尺度間距離量級差異（`C_MECHANISM_SELF_REVIEW.md` D3 的推導）在影像 AD 論文中未被討論（我讀到的段落）。

**Q7　因果／漂移感知的 transductive 記憶體。**
- DAMP（left-only）、TimeRep TTAMB（novelty 插入）、Online-InReaCh、PaAno 線上更新（SN）、PatchCore CL 系列（假設乾淨）。
- 差異：沒有「無標註、含異常、帶 order-statistic 讀出」的線上記憶體；TimeRep 的 novelty 規則本質上會收入異常（推論）。

**Q8　context／phase 條件記憶體。**
- RAD（global CLS Top-K 篩選後再 patch 檢索；消融有增益）、MuSc RsCIN（class-token 鄰域重打分）、2409.09298（無）。
- 差異：RAD 對**乾淨多類別**記憶體；RsCIN 作用在影像層級分數；未見用週期／相位條件化窗口記憶體的時序版（repo 有 `phase_groups`，我沒有評估）。

**Q9　事件連續性違反 i.i.d.。**
- MuSc／AnomalyDINO／InReaCh／FUN-AD／SoftPatch 都以影像（或 patch）為近似獨立樣本；單一序列的重疊窗口和連續異常事件跨越多窗口，這一假設不成立。
- 差異：未見針對「相關樣本的 mutual scoring」的修正或理論。

## 4. PRIOR_ART_SUBSUMED（不可宣稱新穎）

1. per-reference-unit 的 patch min 距離（MuSc Eq.1；ViT4TS 論文公式）。
2. 以 lower-tail 順序統計量（k-th、最低 X%、最低 α 分位、median）聚合跨單位分數（MuSc、AnomalyDINO 批次、ViT4TS、k-th NN discord）。
3. 以 k-th NN（k>1）緩解重複異常／twin-freak（J-/K-distance discord、2409.09298、MMPAD；Keogh 教學投影片）。
4. 時間 exclusion zone／trivial match 排除（Matrix Profile；MMPAD）。
5. transductive／self-join 的記憶體（MuSc、AnomalyDINO 批次、MP self-join、TSB-AD KNN）。
6. 在 unsupervised self-join 下 k>1 優於 k=1，且乾淨訓練參考時 k 影響小（2409.09298 Fig.12）。
7. 多尺度 patch 聚合：PatchCore Eq.1、MuSc LNAMD、WinCLIP、ViT4TS 平均池化。
8. 調和平均聚合（WinCLIP Eq.3→ViT4TS）。
9. centering／localized centering／whitening 作為 kNN 前處理（Suzuki 2013、Hara 2015、MH-PatchCore）；ViT outlier token（Registers）。
10. 污染記憶庫的過濾／軟加權（SoftPatch LOF、InReaCh channel、FUN-AD、BAAF）。
11. 記憶庫壓縮／coreset（PatchCore、PaAno K-means 10%、RAD coreset 32→0.37 GB 片段）。
12. 增量／novelty 插入式記憶庫更新（TimeRep、CADIC、PatchCore CL）。
13. 以 context 先檢索相似樣本再做 patch 檢索（RAD）。
14. 將時序渲染成影像並以凍結 CLIP 做 cross-window patch 比較（ViT4TS 本身）。

## 5. NOT_VERIFIED

- VAND/APRIL-GAN、AnomalyCLIP、Sketching MTS：只下載未讀。
- MuSc-V2 的 SNAMD／SWPooling／MSM 公式；MuSc 的 Table 10 全表數字。
- WinCLIP+ 的 few-shot「min cosine reference association」細節（repo `RESEARCH_REVIEW.md` 的說法，我只讀到 WinCLIP 的 harmonic／multi-scale 段落）。
- DAMP／MERLIN／MADRID／DRAG／J-distance 的原文；K-/J-distance、m-th discord 的歸屬與年代（來源互相不一致）。
- stumpy 預設 exclusion zone；TSB-AD KNN 實驗用的 `n_neighbors` 與滑窗 stride。
- InReaCh、Online-InReaCh、PaAno、SPADE 的方法細節；RATFM／TS-RAG／TimeRAF 的檢索公式。
- MRAD、RAID、BAAF、ProCon、BoundarySupport 的實驗細節（只讀摘要＋引言）。
- Hubness 與 AD 的直接連結：我**沒有**找到把 hubness reduction 用在 patch-based AD 的論文；這是「這次沒找到」。
- Witnesses Explain Anomalies 的結論僅為單一小資料片段。
- ViCO、VideoPatchCore、SubtleDC（出現在 repo `RESEARCH_REVIEW.md`，我沒有獨立查證）。

## 6. 與 repo 既有文件的差異（讀完自己的搜尋後才讀）

1. `prior_art_positioning.md` §3 列「MuSc 跨影像聚合公式 NOT_VERIFIED」：**我已核對**。Eq.1 為對每張其他影像取 patch 最小距離，Eq.2 取最小 30% 平均（X=30%），Eq.3 對 stage 與 r 原始距離平均；`MuSc` Table 4 還給了 min/max/mean/30%+min/max/mean 的消融。→ 此文件第 3 列「差異需待核對」可以更新為：**OEWK (a) 與 MuSc Eq.1 等價，(b) 屬 Eq.2 的同族，只差「個數 vs 比例」**。
2. 同文件第 2 點把「median-reference」描述為 all-pairs 公式的省記憶體變體：**論文把它們當作兩條路徑，但上游程式只實作 median-reference，且兩者在數學上不等價**（median of per-window mins ≠ min against the elementwise-median vector）。`RESEARCH_REVIEW.md` 已指出此點；我自己讀 `model_utils.py L94–112` 後**確認**程式為逐位置逐維 median。因此「OEWK 對照 VLM4TS 基線」要明確寫是對**論文公式**還是對**程式**。
3. 同文件第 4 點只把 2409.09298 當成「k-th NN 的定義延伸」。**漏掉了關鍵證據**：2409.09298 Fig.12 與 MMPAD 在 transductive self-join＋exclusion 下實證 k>1 較佳，且 MMPAD **自述**在 TSB-AD 單變量／多變量榜首（以平均 VUS-PR；未經我獨立核對排行榜）。這使 (b)+(c)+(d) 的先例強度高於文件所述；影響結論「新意最多只在 CLIP patch＋折線圖」——我同意，且更強。
4. 同文件完全沒提 AnomalyDINO 批次 zero-shot、SoftPatch／InReaCh／FUN-AD（污染記憶）、TimeRep（時序 TTAMB）、PaAno、RAD。
5. `C_MECHANISM_SELF_REVIEW.md` 引用 Suzuki 2013／Hara 2015／Registers：與我的讀取一致；其「C 不是新方法」結論與我讀到的文獻一致。補充：這些 centering 論文假設 i.i.d. 且無異常，**沒有一篇處理「centroid 含異常」**——見 Q5。
6. `RESEARCH_REVIEW.md` 說 query 自己貢獻 median（非 leave-one-window-out）、`window_id` 未用於排除：我在程式中讀到 `window_id` 只在 batch dict 與 `window_id_i` 出現，未見排除邏輯，與其描述一致。

## 7. 關鍵事實索引

- MuSc：`txt/MuSc.txt`（arXiv 2401.16753 PDF 抽字）§3.1–3.3、Table 4/5/10、實作細節「minimum 30%」。
- AnomalyDINO：arXiv 2405.14529 Appendix D（Eq.5–7）。
- 2409.09298：Fig.12 與「unsupervised 設 k>1」段落；MMPAD：§2.3、§3.2 Table 1、§3.3。
- TSB-AD KNN：`TheDatumOrg/TSB-AD/TSB_AD/models/KNN.py`（`fit` 內 `kneighbors(n_neighbors=…)`、`method='largest'`）。
- ViT4TS：arXiv 2506.06836 Methodology「Cross-Patch Comparison」；上游程式 `src/models/model_utils.py L94–112`（snapshot `upstream_VLM4TS_0be0fc5`）。
- OEWK：`research/vlm4ts_o1_temporal_scale/i65_point_bottleneck/paper11_c/mm_score.py`（`pairdist`、`ostat`、`fuse`）、`p11_common.py L31`。
