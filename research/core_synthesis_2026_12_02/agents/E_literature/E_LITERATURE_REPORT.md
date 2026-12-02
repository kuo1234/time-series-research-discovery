# ViT4TS 視覺階段：context halo、強弱異常共存與 adapter 取捨——文獻／新穎性調查

**查核基準日：2026-12-02**

## 摘要

1. **[已驗證事實]** ViT4TS 的視覺分數會經過全域注意力、多尺度 token pooling、含污染風險的測試序列 memory、欄向聚合、重疊平均、插值與 EWMA；不是單一「CLIP attention」問題。[S01; FT+CODE]
2. **[已驗證事實]** 官方 renderer 使用整條序列共用的 y 範圍；強事件引起的 renderer 變化理應是序列級，而不是只在事件左右一個視窗。若研究 pipeline 改用每窗縮放，才會額外引入局部幅度重標定。[S01; FT+CODE]
3. **[已驗證事實]** 最近的新視覺近鄰是 SCRA-CLIP：多尺度鄰域脈絡／偏差、受限 gated residual 皆已出現；α-entmax 稀疏注意力也已用於 CLIP dense prediction。[S06; FT] [S05; FT]
4. **[合理推論]** 可研究差異不是「加入局部脈絡」、「做 adapter」或「改 overlap 算子」，而是分解同一時間點在不同覆蓋視窗中的穩定證據與事件共窗造成的分數變化，並用受控反事實確認來源。
5. **[已驗證事實]** 重疊均值、harmonic/min/max 類聚合、局部門檻、mask-and-rescore、鄰窗污染緩解、不同 tile 的同位置一致性，都已有先例；不能單獨當新穎性。[S01–S02] [S14–S20]
6. **[已驗證事實]** Anlu 的 reference-conditioned counterfactual supervision 是 TSAD 近鄰，但其目標是讓模型依正常參考規則改變判斷，不是把 ViT4TS patch score 分成 local 與 context halo。[S13; FT]
7. **[合理推論]** 頻率分支應先降為診斷／對照，而非核心貢獻：FE-CLIP 與 FreqAnchorAD 已涵蓋 CLIP/視覺異常偵測中的頻率特徵與頻率偏差錨點。[S07; FT] [S08; FT]
8. **[未驗證假說]** 強事件可能同時造成鄰點誤報（swamping/halo）及弱事件被污染 memory 或共窗脈絡壓低（masking）；哪條路徑主導尚未由本次文獻查核證實。
9. **建議方向：** 先做跨窗逐點分解與 fixed-renderer leave-event-out 歸因；只有在它能穩定識別出可干預的視覺路徑後，才考慮小幅、identity-preserving adapter。
10. **研究限制：** 本輪只做文獻／官方來源核對，未解封 CONFIRM、未做新 CLIP encode、未訓練 adapter/backbone，也未重跑模型。

## 1. 範圍、證據等級與檢索界線

研究對象是 ViT4TS 視覺階段：時間序列繪成 240×240 圖，送入 frozen OpenCLIP ViT-B/16-plus-240，取得 patch tokens，做正常記憶 kNN、L/M/P 多尺度 LMP 讀出並 overlap stitch。核心問題是頻率型異常改善是否以短弱異常、強弱共存定位或誤報退步為代價；以及能否保留全域／長事件表現。

證據記號：

- **[FT]** 查讀原始論文全文中與機制、實驗或限制相關的段落；不表示逐頁通讀。
- **[CODE]** 核對官方 repository、README、程式或授權；若只查 GitHub API metadata，CSV 會明示，不把它冒稱為 source-code audit。
- **[ABS]** 僅摘要或搜尋摘錄；**[META]** 僅書目／索引。
- **[已驗證事實]** 限於所列論文、程式或發布頁可直接支持的敘述。**[合理推論]** 是機制綜合，不等於已識別因果。**[未驗證假說]** 必須由後續實驗檢驗。

檢索聚焦：ViT4TS / visual TSAD、CLIP dense prediction 與注意力、CLIP-based anomaly detection、counterfactual / intervention、adapter 與預訓練特徵保留、TSAD 的 masking / overlap / local threshold / synthetic supervision。對「未見」的表述只限此次有限搜尋與指定來源，不代表全球文獻不存在。來源清單、查核深度、官方程式與授權狀態見同目錄 `sources.csv`。

## 2. ViT4TS 的分數路徑與可能失效來源

### 2.1 已驗證的 upstream 行為

- **Renderer。** 官方 preprocessing 對整條序列 detrend，再做全域 min-max；每個視窗共用固定 y 範圍。故 upstream 不等同「每個 240 點窗各自 min-max」。[S01; FT+CODE]
- **Token mixing / scales。** CLIP ViT patch tokens 經全域 self-attention；讀出包含單 patch 及 2×2、3×3 鄰域平均 pooling。尺度間以 harmonic aggregation 融合，並非只對單點 token 做 kNN。[S01; FT+CODE]
- **Reference memory。** 程式將同一測試序列的所有視窗放入 memory，逐 patch 位置取 median reference，再對所有 reference 位置做 cross-patch min matching。它不是乾淨、獨立、已知正常的 memory。[S01; FT+CODE]
- **Score stitching。** 實作先在每個視窗每個像素欄取 top 25% row scores 的平均，再把涵蓋同一時間點的視窗分數算術平均；之後插值與 EWMA。論文對欄向 quantile／overlap 平均的文字次序與程式有差異。[S01; FT+CODE]
- **門檻。** 預設包含全域 mean + z·std；程式另有 sliding/local threshold 選項，預設關閉。因此「提出局部門檻」不是新穎點。[S01; CODE]

### 2.2 可檢驗的失效分解（推論，不是既定因果）

可把視窗 \(j\) 中時間點 \(t\) 的分數寫成

\[
s_{j,t}=\underbrace{\mu_t}_{\text{跨覆蓋窗穩定的點證據}}
+\underbrace{c_{j,t}(\mathcal E_j)}_{\text{同窗事件／上下文改變造成的項}}
+\underbrace{r_{j,t}}_{\text{pooling、欄聚合、插值等讀出項}}
+\epsilon_{j,t},
\]

其中 \(\mathcal E_j\) 是視窗內其他高分候選事件。這是研究用的分解定義，不是 ViT4TS 已有模型或已識別出的物理成分。

1. **全域 renderer 範圍：** upstream 的固定全域範圍使強事件可能壓縮整條序列的繪圖幅度；若用 per-window normalization，則更可能產生局部幅度抹除。兩種效應需分開，不能把一個觀察到的 halo 直接歸因於 renderer。
2. **Attention 與 pooling：** 全域注意力會令 patch representation 依同窗其他 patch 改變；3×3 pooling 又擴張空間鄰域。對 15×15 patch grid，3 欄約代表 48 個時間點（240/15×3），可能把較強事件的 token 脈絡帶入附近分數。
3. **Memory contamination：** 強異常視窗進入整序列 memory，可能改變逐位置 median 或 nearest match；弱異常若與自身／類似事件形成近鄰，可能分數被壓低。這是可由 leave-event-window-out memory 直接檢驗的候選路徑。
4. **Readout 與時間效應：** top-row column reduction、overlap mean、bilinear interpolation 及 EWMA 都會改變定位與相鄰分數。尤其 EWMA 會將高分向右拖尾；這類效果應先列為 readout 項，不能稱作 ViT token 的 context halo。
5. **強弱共存的兩種相反結果：** 周邊正常點分數抬高可呈現 swamping/halo；弱異常分數降低則類似 masking。兩者可能同時發生，但在當前研究目標中仍是**未驗證假說**，也可能分別由不同機制造成。

## 3. 近鄰方法與方法家族差異

| 方法家族 | 已有先例／可支持的事實 | 與本題的邊界 |
|---|---|---|
| **CLIP dense token 的脈絡／注意力修正** | AnomalyCLIP 的 DPAM 以 V-V / self-correlation 類注意力抑制全域 Q-K 混合；SC-CLIP 偵測並以局部插值替換 CLIP 表徵中的「anomaly tokens」（表示高活化離群 token，並非資料集的異常事件），再做特徵區辨與多層融合；Sparse Attention 在最後視覺層以 α-entmax 取代 softmax，並在 segmentation / retrieval 測得效果。[S03; FT+CODE] [S04; FT+CODE] [S05; FT] | 均是影像 dense prediction，不是時間序列跨窗 halo attribution；α-entmax 也可能刪去有用訊號，需在強弱共存條件做安全性對照。Sparse Attention 的官方程式未確認；搜尋到的 `fzohra/B-CLIP` 是 β-CLIP，不能據此認作該論文程式。 |
| **局部脈絡偏差 + residual adapter** | SCRA-CLIP 的 CGVA 以 3×3/5×5 pooling 建多尺度 context 與 deviation，並以 gated、bounded residual 更新 CLIP patch representation；frozen backbone、訓練視覺／文字小模組。[S06; FT] | 這是最直接的新近方法近鄰。其任務是跨類別視覺異常定位，有監督輔助資料，不是 ViT4TS 時序 line-plot，也沒有逐 timestamp 的覆蓋窗反事實分解。因此可主張任務和識別問題不同，不可主張那些算子本身新。 |
| **頻率線索與 CLIP 異常偵測** | FE-CLIP 用 DCT 的 FFE 與 LFS adapters；FreqAnchorAD 以 local frequency compensation 與 source-derived channel-spectral anchor 做 normal/anomaly 相對判別。[S07; FT] [S08; FT] | 影像域頻率 cue / channel spectral coordinate 不等於時間序列的局部頻率異常，也不證明頻率 adapter 能兼顧弱異常與誤報。單獨「加入 DCT/wavelet/frequency adapter」新穎性風險高。 |
| **視覺異常 memory / rarity** | RareCLIP 以線上 prototype patch memory、rarity estimates 和 calibration 處理逐張測試影像中的低頻異常。[S09; FT+CODE] | 預測目標是跨影像的工業 patch rarity，不是同一條時間序列重疊視窗的 memory 污染或 temporal evidence 分解。其 GitHub repo 未標 license。 |
| **TSAD overlap / window readout** | Coulaud et al. 系統比較 stride，對涵蓋同一點的 reconstruction errors 取平均；Schmidl et al. 的 comprehensive evaluation 亦記錄重疊 subsequence score 的平均聚合，並報告 max 較差。[S14; FT] [S15; ABS] | 研究 stride 對整體評估的影響，不是估計某個相鄰事件對同一時間點 score 的因果貢獻。mean/min/max/harmonic 等聚合規則本身不新。 |
| **Mask / leave-event-out / attribution** | MMA 的 Dynamic Anomaly Filtering 偵測異常片段、以重建正常值替換並重跑，以緩解鄰近正常區 false alarms；Conditional Attribution 將異常區段換成條件正常樣本，衡量 detector 對輸入時間／特徵的 attribution。[S16; FT+CODE] [S17; FT] | 前者是單事件 reconstruction detector 的 mitigation，不報出逐點輸出分數的 context 分量；後者歸因輸入特徵／時間，不是跨視窗輸出分解。mask-and-rescore 算子已存在。 |
| **條件參考與不同 context placement** | Anlu 用同一 query 配兩個代表不同正常規則的 reference 形成 counterfactual labels；Cao et al. 的 streaming-AD 論文以左右 context 的重建式 baseline 打分並取較小值以降低 drift-period false positives。[S13; FT] [S18; FT] | Anlu 不是 ViT4TS 視覺 patch attribution；左右 context min 只選擇較低分數，不識別哪個共窗事件造成差異。SCAR 是該文的 benchmark generator 名稱，不是這個 min 算子的名稱。 |
| **位置／tile 一致性** | Buglakova et al. 將相同畫素在不同重疊 tiles 的預測差異作 tile-mismatch diagnostic；nnU-Net/MONAI 也用 Gaussian position weights 聚合 tiles。[S19; FT] [S20; CODE] | 概念上非常接近「同一點、不同窗看法不一致」；但不是 TSAD、不是逐點局部分解，也不含事件 leave-out 的因果歸因。 |
| **Adapter / 特徵保留 / 合成負樣本** | CAP 在預訓練特徵上訓練 projection，使 kNN 類 cosine 訓練目標與測試讀出對齊，並加預訓練空間約束；移除約束時結果可低於不適配 baseline。AA-CLIP 用 residual adapters 與 anomaly-aware text anchors；Anlu 使用 zero-init gated adapters。SimpleNet 已有 frozen feature adapter 加合成特徵噪聲負例的先例。[S21; FT] [S10; FT+CODE] [S13; FT] [S22; ABS] | 「adapter」「residual gate」「保持 frozen backbone」「合成異常」均不是單獨的新貢獻；需要 identity / no-adapter、feature/score retention 及事件類型分層對照。 |

### 3.1 Novelty 判斷

- **低新穎性（不建議主張）：** 多尺度局部 pooling、context deviation、gated residual adapter、soft-min/harmonic/max/mean overlap、局部 threshold、smoothing、frequency branch、mask-and-rescore、attention sparsification。
- **中等新穎性風險：** 把以上元件組在 ViT4TS 上提高弱事件或頻率異常表現。組合本身未必能防止被評為 SCRA-CLIP、FE-CLIP、CAP 或 ViT4TS 的直接應用。
- **目前較可辯護的差異（有限檢索下）：** label-free 地對**同一 timestamp 的多個覆蓋視窗分數**估計「跨窗一致」與「由哪類鄰近事件共窗而改變」的成分，並用 leave-event-out／memory ablation 分別識別 renderer、encoder-context、memory、readout 通道。本次未找到完全相同的 ViT4TS temporal formulation；這是有範圍限制的「未見」，不是優先權證明。
- **最接近的概念先例：** tile mismatch 是跨 tile 同位置輸出不一致診斷；MMA 是 leave-event-out mitigation；Conditional Attribution 是輸入端時間 attribution；Anlu 是條件參考 counterfactual supervision。新意應精確落在「輸出 timestamp × 覆蓋窗 × 事件共窗因素」的分解與識別設計，而非泛稱「首次使用 counterfactual」。

## 4. 建議的研究核心與淘汰方向

### 4.1 建議優先驗證：先歸因，後修正

1. **固定 upstream contract。** 先確認全域 detrend/min-max、y-limit、窗長與 stride，重現 top-25%-row → overlap mean → interpolation → EWMA；為每一步保留未平滑分數。單獨做 per-window renderer 對照，避免將其效果誤歸因為 attention。
2. **自然跨窗變異估計。** 對同一時間點的每個 cover window，記錄鄰近候選事件的共窗狀態、事件距離、該點在窗內的位置與 readout 選項。可先估計 \(s_{j,t}=\mu_t+\sum_k\beta_{t,k}\mathbf 1[k\in\mathcal E_j]+\gamma^\top p(j,t)+\epsilon\)，其中 \(\mu_t\) 是跨窗穩定項，\(\beta\) 是事件共窗相關項。這是 label-free 統計分解候選；自然 placement 相關不等於因果。
3. **分路徑反事實。** 對強弱共存樣本，比較 (a) 原始輸入；(b) 移除／正常替代強事件、但固定原始全域 y-limit；(c) 重繪並重估 y-limit；(d) 保留 token、只將事件視窗從 memory 排除；(e) 對未平滑／未 top-row／未 overlap 的讀出分數比較。固定 y-limit 的 (a)→(b) 主要測 encoder/pooling/memory/readout；(b)→(c) 才測 renderer range 改變。mask-and-rescore 是既有算子，本研究價值在控制對比和分解對象。
4. **只在歸因支持時做 intervention。** 若 event co-residency effect 穩定，才測 V-V / self-correlation 或 α-entmax 等 attention intervention；兩者是已有方法，僅作機制干預，不作新穎性主張。[S03–S05]
5. **adapter 是第二階段，不是起點。** 若確認核心問題為視覺 token 過度受 context 調制，再測 identity-init、bounded residual、保留原分數／特徵幾何的極小 adapter。比較 no-adapter、僅 readout correction、合成監督 adapter；設明確的長事件與誤報非劣界線。只改善頻率層、卻使弱事件或 FAR 明顯退步者淘汰。

### 4.2 下一階段可預先登記的最小因果測試（本輪未執行）

- **假說：** 在固定全域 renderer 與固定分數讀出下，強事件與弱／正常 query 點共窗會提高弱事件附近正常點分數，或壓低弱事件分數；移除強事件而不改 y-limit 會消除此差異。
- **樣本／設計：** 選 24 條已曝光 DEV base（按「強弱共存／強事件鄰域／負對照」分層；base 為統計單位）。每條固定一個 target 點及四個涵蓋該點的 placements（強事件共窗／不共窗各至少一個）。用既有 cache 分析自然 placement；再對每個 base 一個共窗原視窗做 leave-strong-event-out 重繪，固定 global y-limit。
- **新增 encode 數：** 至多 24 張 counterfactual 240×240 圖、每張一個 frozen OpenCLIP forward；原始視窗以既有結果/cache 為對照，不重算。memory leave-out 與 readout ablation 不需重新 encode。
- **計算預算：** 預留最多 **1 GPU-hour**（包含環境、載入和 I/O）；這是資源上限，不是已量測時長。先以 2 條 base 做 smoke test；若單張 counterfactual pipeline 遠高於預算或 cache 對齊失敗即停止，不擴增。
- **預先判定：** 以 24 個 base 的配對 context effect 做 bootstrap CI。只有在主要 effect 的 base-level 95% CI 不跨 0、至少 18/24 base 同方向，且 fixed-y-limit leave-out 相較原始顯著減弱 effect，才保留該路徑作下一階段核心；否則停止「attention/halo 是主因」敘事，回到 memory/readout 或反例分析。報正負 base 數與平均／中位配對差。DEV 為已曝光探索資料，結果只作機制篩選，不能當最終泛化結論。
- **界線：** 不讀取或解封 CONFIRM、不訓練 adapter/backbone；上述新 encode 只是受控後續提案，未在本輪執行。

### 4.3 建議對照及不應再投入的方向

**最低限度基線**

- 原始 ViT4TS、identity/frozen token、未平滑及官方 overlap readout；再分別報 top-row reduction、overlap mean 與 EWMA。
- 不同 overlap mean / harmonic / min / max 或 Gaussian position weighting 可作 readout sensitivity 對照，不能作獨立貢獻。
- ViT4TS 既有 sliding threshold（預設關閉）及固定 FAR 門檻；局部 threshold 僅作校準對照。
- memory 全窗 vs leave-event-window-out；保持 query token 相同，避免 memory 效果混入新 encode。
- 事件對照依型態分層：短弱局部、頻率／相位、長事件、強弱共存；報 VUS-PR/AP、事件 recall@固定 FAR、長事件覆蓋率與誤報代價。
- 數值端可列 TSB-AD SR / FFT 與 Time-RCD 的 MovingVar；局部 STFT 能量／spectral centroid 是自建對照，不可稱標準 baseline。[S11; CODE] [S12; FT+CODE]

**淘汰或降級**

1. **獨立 frequency/wavelet adapter：** FE-CLIP、FreqAnchorAD 已使「用頻率增強局部異常」本身的主張風險高；若頻率特徵改善一類、傷害弱事件，應定位為條件式輔助而非共同核心。[S07–S08]
2. **只換 attention normalizer / V-V：** 作診斷 intervention 可行；當方法新穎性主張則不足。須證明對 ViT4TS temporal halo、弱事件保留及 FAR 的增量，而不只影像分割局部化。[S03–S05]
3. **只加 residual adapter：** AA-CLIP、SCRA-CLIP、CAP、Anlu 已有相近元件；需證明是 halo attribution 指導的有界修正，且能保留 identity 長處，否則不值得投入訓練。[S06] [S10] [S13] [S21]
4. **只改 pooling / stride / window size：** ViT4TS 已有多尺度與窗長消融；改變 temporal receptive field 可能只是尺度變小，不足以證明 halo 被解決。[S01]
5. **把 context exclusion、masking 或 local threshold 當新方法：** WinCLIP、MMA、Conditional Attribution、ViT4TS 程式等已包含相關先例。[S02] [S16–S17] [S01]

## 5. 評估與新穎性風險控制

- **統計單位為 base 序列**，不是時間點。報告配對 base 差、base-level bootstrap CI、正／負 base 數；DEV 與已曝光 H1/H2/H3 明確標記，CONFIRM 維持封存。
- 事件層面需固定操作點或 FAR；不可用 test-best threshold、point adjustment、POT 結果與本地操作點混比。VUS-PR/AP 是補充整體排序指標，不足以單獨證明短弱事件或 halo 改善。
- 每條路徑報不只平均分數，也報弱事件 recall、強事件維持率、長事件覆蓋、正常鄰域 false-alarm、頻率異常子群，以及「強變好但弱變壞」的 base 數。
- **授權注意：** VLM4TS GitHub API 未偵測到 license；可引用與評估公開方法，但不要推定其程式可再散布。FE-CLIP 與 SCRA-CLIP 官方程式截至查核日未確認；RareCLIP repo 的 API `license` 為 null。Anlu 有 Hugging Face 官方權重頁（Apache-2.0 標示），但其所述 TSB-AD integration 未在本次查核的 public `main` 目錄找到 `Anlu.py`；不能把權重釋出等同訓練碼完整開源。[S01] [S06–S09] [S13]

## 6. 結論

**共同研究核心建議：** 把「視覺模型 context halo」作為待辨識失效，而不是預先承諾 adapter 或頻率分支可解決。先以同一 timestamp 的 overlapping placements 做穩定／脈絡分量估計，再用固定 renderer、leave-event-out、memory removal 及 readout 分離來定位來源。若不能在 base 層級穩定重現，應淘汰 halo 主敘事；若可以，再以極小、有界、identity-preserving correction 對應已識別機制。

**新穎性結論：** 局部脈絡偏差、gated residual、稀疏注意力、頻率線索、overlap aggregation、counterfactual rescore 各自均有先例。有限檢索中較少見、且較可守的是把這些先例轉成**時間序列視覺模型逐輸出點、跨覆蓋窗、依事件共窗因素條件化的分解與因果驗證 protocol**。目前只能標為「檢索範圍內未見」，不得宣稱已證明全球首創。

## 參照的既有內部核對紀錄

- `tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/literature/LITERATURE_NOTES.md`：ViT4TS renderer、stitch、overlap、counterfactual 與 TSAD prior art。
- `tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews/p3/LITERATURE_P3.md`：CAP、kNN readout 對齊、adapter／特徵保留、合成監督與頻率基線。
- `tsrd-core/research/i96_r1_temporal_refinement_2026_11_27/LITERATURE.md`：ViT4TS、VETime、Time-RCD、圖像域 feature / temporal refinement 先例。
