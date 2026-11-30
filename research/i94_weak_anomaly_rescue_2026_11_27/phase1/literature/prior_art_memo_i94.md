# Issue #94 文獻軌：最相近方法與新穎性備忘錄（prior_art_memo_i94）

範圍：文獻軌（不做實驗）。對照表見 `prior_art_matrix.csv`（46 列；覆蓋 `covered` 9／`partial` 33／`gap` 4，此為「該篇對該機制的覆蓋程度」，不是機制的總判定；總判定在本文第 2 節）。
證據標記：`fulltext`＝取得全文文字並以關鍵字檢索＋段落閱讀（**非逐頁精讀**）；`fulltext+code`＝另核對 GitHub 原始碼；`abstract`＝只讀摘要/頁面片段/僅核對書目；`none`＝未取得內容。

## 0. 結論先行

1. **RCTR（以正常參考決定 query/reference 共同尺度）**：在 frozen-CLIP 的 vision-TSAD 內是**空缺**（VLM4TS、VETime 程式碼皆以待測序列自身統計定尺度）；但「由情境/前綴/參考統計決定共同尺度」的**原則並非新**（VisionTS、ViTime、TSFM 前綴正規化、Anlu）。判定：**partial（實例空缺、原則已有）**。可防守的是「尺度主權」的受控消融與遮蔽證據，不是「參考條件化正規化」本身。
2. **尾端保留／robust 或非線性映射**：映射函數本身 **covered**（asinh、bi-symlog、IQR/SD/MZ 截斷、ViTime 的截斷尺度皆既有）；**沒有人在 frozen 零樣本 vision-TSAD 中系統比較過值域映射**。判定：**方法 covered，實證研究 gap（價值是經驗性的）**。ViTST 其實試過極值移除並因其「傷害表現」而放棄（見 3.2），這與前輪「D1＝ViTST prior art」略有出入：它是被否決的先例，不是被採用的方法。
3. **強異常遮蔽弱異常**：統計學概念 **covered**（Davies & Gather 1993 等，僅核對書目）；vision-TSAD 的 7 篇主要工作**無一**把它當機制處理；唯一明示動機者為 Park et al. 2024（GAF 蒸餾，單句動機，無量測）。判定：**概念 covered，vision-TSAD 的受控量測 gap**——R3 的 W→WS 介入本身是最能防守的貢獻。
4. **raw guide／跨層／小波**：**partial～covered**，新穎性窄；VETime（訓練式）、PAI（score 層幅度旁路）、FeatUp/AnyUp（影像 guide）、FE-CLIP/S2SWCLIP/ITF-TAD（頻域）皆各占一角；跨層互補另有內部負結果（PR #81）。建議降優先。
5. 總體：**方法側新穎性薄**；最能防守的是「診斷＋歸因（遮蔽由全域正規化造成）＋可解釋的簡單修復＋誠實的適用範圍」，與 R3 勘誤中「D1 為 novelty-insufficient pipeline repair」的判斷一致。

## 1. 檢索方式與限制（請讀）

- 來源：alphaXiv（discover_papers／全文文字）、arXiv、OpenAlex（VLM4TS 兩筆紀錄＋VETime 共 32 筆 citers 的標題掃描）、Crossref（經典文獻書目核對）、GitHub（VETime@4fbc56a、PRISM、PAI 等）、web_search（FE-CLIP、S2SWCLIP、ViCO）。
- 無獨立文獻 connector（`mcp-` 列表僅 alphaXiv/Exa/HF 等，已用 alphaXiv）。
- 「無人做過」一律是**關鍵字檢索＋標題掃描的結果，不是窮盡證明**；alphaXiv 抽取文字可能缺附錄/表格。
- 未取得：FE-CLIP 全文（CVF 網域未開）、S2SWCLIP 全文、ViCO（CIKM 2026）任何內容、Davies & Gather／Chen & Liu／Tsay 等經典全文（僅書目）。OpenAlex 的 32 筆 citers 只掃標題，未逐篇讀（其中 ViCO、2606.05404、2606.22126、CGAD、電池 trend-reversal spectrogram 為待讀）。

## 2. 各候選機制判定

| 候選 | 判定 | 最近先例（ID） | 實質差異（可防守） | 不可宣稱 |
|---|---|---|---|---|
| C1 RCTR | partial | Anlu 2610.06180；ViTime 2407.07311；VisionTS 2408.17253；前綴正規化 2606.09954；VETime 2602.16681（code） | 尺度由**可信正常參考**而非 query 決定，且 query/reference 以同一映射契約渲染；以 query／reference／oracle 三種尺度來源作受控消融；在 frozen CLIP 渲染 + 遮蔽介入上驗證 | 「reference-conditioned normalization」作為通用新方法；「首個共享尺度契約」（Anlu 已有以 query 統計共用） |
| C2 尾端保留映射 | 方法 covered／實證 gap | ViTST 2303.12799；ViTime（MS 截斷理論）；Webber 2012；Burbidge 1988；Park 2024 | frozen 零樣本 TSAD 內「線性/robust 截斷/asinh/分段」系統比較，附強弱事件配對與守衛；用像素預算解析（ViTime 式量化/截斷誤差）挑映射而非掃參 | asinh/signed-log/quantile 截斷為創新；把 D1 說成新方法 |
| C3 遮蔽診斷 | 概念 covered／vision-TSAD gap | Davies & Gather 1993；Chen & Liu 1993；Park 2024；MMPAD 2604.02445 | 受控配對介入（W vs WS）、歸因到全域正規化（NORM_ATTRIBUTED）、同序列自參考記憶下為「遮蔽」而非「整體抬升」 | 「首次發現異常遮蔽」；與 DROD 的 clusterlier masking 混用術語 |
| C4 raw guide／跨層 | partial | VETime PTA；PAI 2606.08935；FeatUp 2403.10516；FeatSharp 2502.16025；AnyUp 2510.12764 | training-free、frozen CLIP、以 1-D raw 序列為 guide 的上採樣/時間精緻化（算子層空缺但窄） | 跨層互補（內部已閉）；raw+vision 融合（VETime 已有，訓練式） |
| C5 小波 adapter | covered（類別） | FE-CLIP（ICCV 2025）；S2SWCLIP；ITF-TAD 2408.14756；SSDA 2605.12550 | 僅「時間軸小波用於凍結 CLIP 的渲染折線圖並保持零樣本」可算實例新，但增益機制與遮蔽問題無關 | 頻域/小波 adapter 作為貢獻 |
| C6 多視角／多尺度幅度保留 | partial | Park 2024（LGAF+GGAF）；VETime TIC；KALEIDO 2610.04786 | 在 frozen 零樣本下「雙範圍（robust 全域＋局部）渲染」；且仍須保強事件 | 「多視角渲染」或「雙範圍並用」本身 |
| C7 參考記憶/純度 | covered | MuSc 2401.16753；ReMem、SoftPatch、RAD、CHARM_ZS（前輪稽核）；2608.22082 | 無（支撐角色）；RCTR 若選參考，須與簡單數值選擇公平比較 | 任何參考選擇/純化機制 |

## 3. 三個特別問題

### (a) 「以正常參考決定 query/reference 共同尺度」是否已被涵蓋？

- **vision TSAD：未涵蓋。** VLM4TS 論文明述無 ground-truth 正常參考，改以其他視窗做自參考；y 軸為整條序列 [min,max]、所有視窗共用（2506.06836）。VETime 的 `pre_image.py`（@4fbc56a，L141–167）對輸入序列 z-score 後三成分各自 min–max；`normal_time_series` 只在 dataloader 作訓練重建目標。ViTs（2510.04710）只縮放時間索引，不改值。TAMA 以全序列 mean–variance 標準化；VisualTimeAnomaly 全文檢索無相關正規化設計。
- **影像異常偵測：問題不存在於原型。** WinCLIP+/MuSc/AnomalyDINO 的 query 與 reference 走同一固定前處理（WinCLIP Appendix A：OpenCLIP channel-wise 標準化）。最近的是 2610.18295：query 側擷取條件（亮度/zoom-out）不一致使 normal-reference 方法掉 9.7–34.1 AUROC 點，可作動機，但其解法是訓練分類器。
- **數值 TSAD／預測：原則已有。** Anlu 以整條 query 的 μ,σ 共用於 query 與 reference（尺度由 query 決定）；ViTime/VisionTS 以輸入情境統計定義共同座標並截斷；TSFM 以前綴/因果統計正規化（2606.09954）。
- **結論：partial。** 「參考而非待測決定尺度」與 Anlu 的 query 決定形成鮮明對照，是可防守的設計點；但需承認原則上承襲 context/prefix 正規化。必須處理：初次渲染的循環依賴、跨 regime 與記憶污染（2608.22082 顯示 0.5% 異常 patch 即可降 AUPRC 0.1030→0.0759）、超界值的處理（ViTime 承認截斷限制解析度）。

### (b) 非線性/robust 渲染是否已有人在 vision TSAD 做系統比較？

- **沒有找到（frozen 零樣本 vision-TSAD 的值域映射比較）。** 最近的零碎先例：
  1. ViTST 附錄 Table 6：IQR/SD/MZ 截斷 y 範圍（分類、訓練式、資料集層級；多數設定較差，作者放棄）。
  2. Park 2024 Table 3：LGAF vs GGAF（GAF、蒸餾式 CNN、3 資料集、差異小）。
  3. VisAnomReasoner Table 6：y-range 1.5×/2×（SFT VLM；2× 僅 +0.32 F1 點，且是「擴大」而非壓縮）。
  4. VETime Table 14：影像化策略（GAF/RP/折線圖…）比較，軸非值域映射。
  5. PRISM：>7000 實驗但軸為轉換族與通道化；程式碼顯示折線圖假設輸入已在 [0,1] 並 clip。
  6. ViTime：以解析式量化/截斷誤差選最佳 MS，屬預測。
- 這些先例全為訓練式或非 frozen；因此「frozen 零樣本＋遮蔽配對介入」的比較**可作為經驗性貢獻**，但價值有限（比較表，而非新方法）。

### (c) 有無 vision TSAD 明確處理同序列多異常的 masking？

- **沒有找到。** 對 VLM4TS、VETime、ViTs、VisualTimeAnomaly、TAMA、VisAnomReasoner、AnomSeer 全文文字做 masking/swamping/multiple anomal*/overshadow/dominat*/co-occur 檢索，無一把「強異常壓縮弱異常」當機制。VLM4TS 只提到把整條序列直接餵 VLM 在稠密異常（Yahoo）上 F1 崩潰，用以支持兩階段設計，是另一現象。
- 最近：Park 2024（GAF，單句動機＋局部/全域正規化）；MMPAD 的單/多異常分層與「自連接鄰居可能是另一異常」（機制不同）。
- 術語警示：DROD（2603.12847）的 masking 指群聚離群值的密度遮蔽；統計文獻的 masking/swamping 指多離群值互相掩蓋估計。本專案的是**尺度壓縮式**遮蔽，論文需明確定義並引經典文獻。

## 4. 可防守的差異點（依強度排序）

1. **受控配對介入量測**：W/S/WS 的強弱事件、NORM_ATTRIBUTED 歸因、自參考記憶下是「遮蔽」而非「抬升」；vision-TSAD 無人做。
2. **尺度主權消融**：query／reference／oracle 決定尺度三臂（Anlu 只有 query 臂且需訓練）。
3. **像素預算視角**：以 ViTime 式解析推導，把「數學單調≠有限像素可分」量化（例：若強事件占滿 240 px 的垂直範圍、r=16，則弱事件僅約 15 px；此為概算，需實驗核實）。
4. **zero-shot／few-shot 契約分離**：自參考（無標籤）與歷史 normal-only 支援不可偷換，這在現有 vision-TSAD 文獻中亦無明確區分。
5. 誠實的適用範圍與退步情境（本身即論文品質要素，非新穎性）。

## 5. 必須比較的 baseline 清單

1. 原始 ViT4TS ORIG/FIXED、OEWK（M0 與 all-pairs，與 MuSc 結構同，不另稱創新）。
2. 值域映射：全域 min–max（上游）、D1 robust quantile（含零分位距安全處理）、D2 每視窗 min–max、ViTST 的 IQR/SD/Modified-Z（3.5）截斷、MAD 標準化後 asinh／bi-symlog（Burbidge 1988／Webber 2012）、硬截斷 ± MS（ViTime 式）。
3. 尺度來源：query 統計（Anlu 式）、前綴統計（TimesFM/Toto 式）、reference 統計（RCTR）、oracle（FULLFIX）。
4. 數值端：numeric subsequence kNN／Matrix Profile（MMPAD 2604.02445；已知常勝合成短 spike）、一階差分、PAI 式幅度旁路計分、CLIP 換成原始像素/原始值的控制。
5. 雙範圍：LGAF+GGAF 類（局部＋全域）渲染融合。
6. 特徵端：雙線性/最近鄰上採樣、AnyUp（推論期通用，無需自訓）、FeatUp-JBU、E-CAUSE 的 token 時間跨度縮減（水平重疊 patch）。
7. 外部參照：VETime（訓練式，需註明訓練資料不同）、ITF-TAD（training-free CWT）。
8. 參考純度對照：IForest/MAD 修剪的偽乾淨參考（CHARM_ZS 式）、乾淨種子庫+剔除 20%（2608.22082 式）。

## 6. 對第二階段的具體建議

- **RCTR**：保留，但改定位為「尺度主權」研究，不是新正規化。先做 query／reference／oracle 三臂；超界值處理須明訂（截斷會抹除強異常，違反強事件守衛）；reference 先用數值選擇（MAD 修剪），CLIP 選參考只作加分對照；在 zero-shot（自參考）下 reference 即同序列其他視窗，與「正常參考」差異要誠實揭露。
- **尾端保留映射**：不要當創新，當「最小有效修復」；用像素預算解析挑 1–2 個映射（如 MAD 尺度的 asinh、分段連續），與 D1/ViTST 截斷對比；強事件 guard 必須非飽和。
- **raw guide／跨層**：降優先。若要做，只做 training-free 的 1-D raw guide 時間上採樣並以 AnyUp/E-CAUSE 為對照；跨層已閉（PR #81）。
- **小波**：除非有證據顯示頻域資訊補回振幅，否則不做；FE-CLIP/ITF-TAD 已占類別。
- 若簡單 baseline（D1 + 數值 kNN）已解決問題，依 Issue 規則記為 novelty insufficient，並把貢獻收斂為「診斷＋歸因＋適用範圍」。

## 7. 待讀／待核

1. ViCO（CIKM 2026，10.1145/3799682.3840877）與 OpenAlex citers 的 2606.05404、2606.22126、CGAD、battery trend-reversal spectrogram：未讀。
2. FE-CLIP、S2SWCLIP 全文；Davies & Gather 等經典全文（僅書目）。
3. 以上「無人做過」若要寫進論文，需再做 Semantic Scholar 前向引用掃描（前輪記錄 S2 有 18 筆 VLM4TS citers，OpenAlex 僅 2 筆；本輪 OpenAlex 已增至 32 筆含 VETime）。
4. VisionTS 的 ICML 年份、ViTST 的 NeurIPS 年份、ACR 的發表場域未逐一核對，矩陣中已以保守方式標示。
