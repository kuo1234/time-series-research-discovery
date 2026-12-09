# S6_LIT｜Stage 6 文獻定位核實報告

核查日期：2026-12-09（網路搜尋、arXiv API、會議／出版社頁面、官方程式碼頁；**未執行任何模型，未使用任何本專案資料**）
範圍：審查 R7／R8／R9 點名的工作，加上 twin-freak、反事實／選擇性一致性、contextual anomaly 定義與合成、視覺骨幹比較。
讀取方式標記：【全文】讀了主文；【摘要+】讀了摘要與搜尋引擎／頁面節錄；【頁面】只核對了出版頁與中繼資料。凡標【摘要+】或【頁面】的，下面「方法核心」只寫摘要層級的內容，不代表我核對過實驗細節。
證據標記：【事實】一手來源直接支持；【推論】我的跨來源判斷；【未核實】本輪沒有核實到。

---

## 0. 核實結果總表

| 項目 | 存在？ | 出處（核實到的） | 讀取深度 |
|---|---|---|---|
| VLM4TS／ViT4TS | 是 | AAAI-26（arXiv 註記 Oral），arXiv:2506.06836 | 全文（主文；附錄只讀到目錄） |
| VETime | 是 | NeurIPS 2026 poster（Dec 10, #S2611），arXiv:2602.16681（v4, 2026-11-09） | 全文（主文＋附錄 D.1） |
| BoundarySupport | 是，**但是影像異常偵測論文，不是時間序列** | arXiv:2608.23299（v2, 2026-09-18），**未見會議收錄資訊** | 摘要+ |
| HYDRA（SIGMOD 2026） | 是 | PACMMOD 4(3), Art. 197, DOI 10.1145/3802074 | 摘要+（PDF 與 README 節錄） |
| GDFlex（KDD 2025） | 是 | KDD '25 V.2, pp.1013–1024, DOI 10.1145/3711896.3736977 | 摘要+（ACM PDF 回 403，未讀全文） |
| SoftPatch（NeurIPS 2022） | 是 | NeurIPS 2022（arXiv:2403.14233 的 journal_ref 註記）；擴充版 SoftPatch+（Pattern Recognition） | 摘要+ |
| InCTRL（CVPR 2024） | 是 | arXiv:2403.06495；官方程式碼 mala-lab/InCTRL | 全文 |
| InCTRLv2 | 是，**預印本，未見正式收錄** | arXiv:2604.04632 | 摘要+ |
| SCLIP | 是 | ECCV 2024，arXiv:2312.01597 | 摘要+ |
| ClearCLIP | 是 | ECCV 2024，arXiv:2407.12442 | 摘要+ |
| VisualAD（CVPR 2026） | 是 | CVPR 2026 pp.21346–21356，arXiv:2603.07952 | 摘要+（CVPR 頁面；細節沿用 S5_LIT） |
| RAMSAD（NeurIPS 2026） | 是 | NeurIPS 2026 poster #S2704，arXiv:2610.20243 | 摘要+ |

**沒有任何點名的工作無法核實。** 但有三點需要註記：
- BoundarySupport 與 VisualAD、SoftPatch、InCTRL／v2、SCLIP／ClearCLIP 都是**影像領域**，沒有一篇在時間序列上驗證。
- HYDRA 的作者個人頁列的 DOI（10.1145/3788853.3801594）與論文 PDF／官方 README 的 DOI（10.1145/3802074）不同；引用請用後者。
- 下面「§3」發現的 CAPS／Anlu 不在審查點名清單內，但與本計畫的重疊程度比清單中大部分工作都高，**建議列入必引**。

---

## 1. 審查點名的工作（逐篇）

### 1.1 VLM4TS／ViT4TS（基礎工作）
- **出處**：Zelin He, Sarah Alnegheimish, Matthew Reimherr. *Harnessing Vision-Language Models for Time Series Anomaly Detection.* AAAI-26 (Vol.40 No.26), DOI 10.1609/aaai.v40i26.39319；arXiv:2506.06836；程式碼 github.com/ZLHe0/VLM4TS。
- **方法核心**【全文】：把長度 L_w 的視窗（stride = ⌊L_w/4⌋）畫成 L_w×L_w 的折線圖，每個時間點對應一欄像素；以 OpenCLIP ViT-B/16（LAION-400M）取倒數第二層的 patch 特徵，另用 k×k 平均池化形成多尺度；每個 patch 對其他視窗的所有 patch 取最小餘弦相異度，再對視窗取中位數；主實驗採「中位數參考」的省記憶體變體，全對全版本放在附錄。多尺度圖以調和平均融合，再依列取 0.25 分位數得逐點分數，高斯閾值取出候選區間，交給 GPT-4o（VLM4TS）驗證。
- **與本計畫最接近**：整個 Stage 1–6 的基底。論文自己寫「沒有任何真實正常參照，所以利用異常的稀有性」——**自參照與其稀有性假設是原文明講的**。
- **不能主張的首創**：視覺 patch 的跨視窗比對、凍結 CLIP 的時間序列異常篩選、多尺度池化、「ViT4TS 當候選篩選階段」；也不能說「自參照需要異常稀有」是新發現。
- **仍可主張**：原文的消融只有元件移除與骨幹縮放（CLIP 家族內的 B/32、B/16、H/14）；主文**沒有**對「共窗強事件抬高正常位置」與「相似副本遮蔽」做控制介入，也沒有比較不同預訓練目標。原文對密集異常（A3／A4）的保守行為是歸因於 VLM 驗證階段，不是 ViT4TS 的參考機制。→ 這些缺口正是 W1a／W1b／W3 要填的；**需要的實驗**：W1a（Q×R 因子設計）、W3（同讀出下換骨幹）。
- 注意：本專案用 ViT-B-16-plus-240、240/60 的視窗，與原文預設（B/16、L_w 通常 224）不同；第三方（VETime）重現時用 224／56。寫作時要明講這是「ViT4TS 式管線」，不要說「原版 ViT4TS」。

### 1.2 VETime
- **出處**：Yingyuan Yang, Tian Lan, Yifei Gao, Yimeng Lu, Xuming An, Wenjun He, Meng Wang, Chenghao Liu, Chen Zhang. *VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection.* NeurIPS 2026；arXiv:2602.16681；程式碼 github.com/yyyangcoder/VETime；權重 HF yyyang0/VETime-checkpoints。
- **方法核心**【全文】：可逆影像轉換（趨勢／殘差／原始三通道，週期折疊，縮放到 224×224），凍結 MAE-Base 視覺編碼器；把視覺特徵沿折疊反向映射回一維 patch 時間軸（PTA）；與時間序列編碼器做雙向交叉注意力；「異常脈絡視窗」對比學習（短異常用窗內對比、長異常用窗間對比）；動態權重路由融合；在 0.5B 點的合成資料上預訓練，零樣本評估 TSB-AD。
- **與本計畫最接近**：視覺 TSAD＋patch 級時間對齊；附錄 D.1 的骨幹消融。審查所述「時間與視覺表示的 patch-level 對齊與融合」正確。
- **不能主張**：視覺 patch 與時間軸對齊、把點標籤轉成 patch 標籤並以對比學習訓練、視覺／時序專家的動態融合；「MAE 比 CLIP 好」的證據也已經有（見 §5）。
- **仍可主張**：VETime 的「context anomaly」指**長程結構性異常**，不是 Chandola 意義的「相同局部輸入、不同情境」；它沒有測**無關 context 是否抬高正常位置**，也沒有測**自參照遮蔽**；它是監督預訓練的融合模型，不是凍結特徵＋近鄰。→ **建議實驗**：用 VETime 公開權重在 W1a／W1b 探針上做推論（不訓練），看 SOTA 是否也有 Q／R 失效；這比任何文字論證更能擋「只在 ViT4TS 上成立」的質疑。若無 GPU 名額，至少在 §7 明講為限制。
- 命名衝突【推論】：VETime 與 VLM4TS 的「contextual／context anomaly」是「長程脈絡」，Lai et al.（NeurIPS D&B 2021）的 contextual 是「鄰域內的局部偏離」，Chandola（2009）的是「情境條件」。本計畫 W1b 應命名為 **context-conditional（phase-mismatch）anomaly**，並明寫採 Chandola 定義，避免與前兩者混淆。

### 1.3 BoundarySupport
- **出處**：Joongwon Chae, Runming Wang, Peiwu Qin. *What Remains Normal? Clean Images Miss Useful Near-Defect Normal Patches for Anomaly Detection.* arXiv:2608.23299 (v2, 2026-09-18)；程式碼 github.com/jw-chae/boundary_support（Apache-2.0）。**未核實到會議／期刊收錄。**
- **方法核心**【摘要+】：在 MVTec AD 上，把真實缺陷影像中「標註為正常」的 patch 加進 DINOv2 記憶庫候選池，在固定編碼器、分數、記憶庫大小下，pixel-AP 由 73.34 升到 76.95；距缺陷兩格內的 patch 回收 94.70% 的增益。BoundarySupport 用程序式合成缺陷改變周圍 context，**排除所有被插入區或 RGB 有變動的 token**，只從「像素不變、但 context 改變」的鄰近 patch 取額外正常參照（記憶庫分支）或重建目標（重建分支）。三個資料集、三個配對 seed 上六個設定皆改善；配對控制顯示「context 改變後的特徵」比「乾淨視圖的同位置特徵」更有用；記憶庫版最終分數的變化對「缺陷旁的正常 patch」較大（15/15 類別 near − far 為負）。
- **與本計畫最接近**：**像素不變 token 在 context 改變後表徵改變**（Stage 2 的 key-block 介入、W0 的「像素逐位元相同」檢查）；以及「缺陷旁正常 patch 的分數與遠處不同」（halo 剖面）。R7 說它與「context-matched memory 極接近」——**方向是對的**。
- **不能主張的首創**：在 ViT 特徵上，像素不變的 patch 其表徵隨周圍 context 改變；用配對的乾淨／改變 context 視圖作控制；異常附近的正常 patch 與遠處正常 patch 的分數有系統性差異。
- **仍可主張**：(a) 時間序列特有的版本（折線圖、時間欄、視窗重疊、跨視窗自參照）；(b) BoundarySupport 把 context 改變當成**增加正常參照**的資料來源，沒有檢驗「共窗強事件會抬高正常位置分數」的因果分解（Stage 2／PR #103 的 +5.03 IQR 分解與 key-block 介入屬於這一類）；(c) 它不處理自參照被副本污染。→ **需要的實驗**：W1a Q 路徑的 Δ_Q（固定尺度）、Stage 2 key-block 介入的重現與延伸到真實序列。
- **必做**：在相關工作中把它列為「影像領域最接近的先例」，並把本計畫的 halo 主張限縮為「時間序列／折線圖」。

### 1.4 HYDRA（SIGMOD 2026）
- **出處**：Mingyi Huang, Qinghua Liu, Paul Boniol, John Paparrizos. *HYDRA: A Multi-Level Hierarchy-Driven Approach for Robust Anomaly Detection in Time Series.* Proc. ACM Manag. Data 4(3), Art. 197, June 2026, DOI 10.1145/3802074；程式碼 github.com/thedatumorg/HYDRA。
- **方法核心**【摘要+】：無監督、近鄰式。用輕量近似近鄰＋圖式選擇挑出代表性子序列，逐層建立越來越粗的「代表窗」參考集；每層計算視窗對該層參考集的距離分數，最後以階層式集成融合各層分數。假設是異常稀有（比例 ≤ η）且多數一致，逐層「保守地」濾掉異常代表，藉此在**重複異常**與**參考集被污染**時仍穩健；同時降低對 z-score 正規化的依賴。報告在 TSB-AD 的 40 個資料集上於 40 個方法中排名第一；依異常類型分組中包含「重複／近重複」。
- **與本計畫最接近**：**R 路徑**（副本遮蔽、自參照污染）。這篇是「重複異常導致近鄰式方法失效，用階層式參考集修復」的直接先例。
- **不能主張**：近鄰式 TSAD 在重複異常下失效（twin-freak，見 §2）；以「過濾／代表性選取參考集」緩解污染；多尺度（多層）聚合。
- **仍可主張**：HYDRA 在原始數值子序列上運作、無視覺表徵、無學習式 head、無「副本 vs 正常重複」的受控介入。本計畫可以主張的是：**在凍結視覺 token 上量化遮蔽**，以及**學習式的配對特徵能否區分正常重複與異常副本**。→ **需要的實驗**：W1a T-normal（正常重複對照）與 T-weak，加上「HYDRA 式代表窗過濾」作為零樣本對照臂（可直接在探針素材上跑官方程式碼，作為非視覺的外部基準）。
- 【推論】審稿人會問：為什麼不直接用 HYDRA？回答必須基於實驗（HYDRA 在 W1a 的 T-weak 上是否同樣被副本遮蔽），不是基於「它沒有視覺」。

### 1.5 GDFlex（KDD 2025）
- **出處**：Makoto Imamura. *Generalized Discords for Time Series Anomaly Detection with Flexible Subsequence Lengths.* KDD '25 V.2, pp.1013–1024, DOI 10.1145/3711896.3736977。
- **方法核心**【摘要+，ACM PDF 403，未讀全文】：以「長度正規化的歐氏距離」在多個時間尺度上做 discord 偵測，並加入針對歐氏距離與 z-normalization 限制的偏差校正機制；強調在高品質資料集上簡單的距離法勝過深度學習。
- **與本計畫最接近**：多尺度（可變長度）近鄰距離與正規化偏差——對應 ViT4TS 的多尺度池化與本計畫的 PCW／白化議題。
- **不能主張**：多尺度近鄰式異常偵測；距離式方法在高品質基準上勝過深度模型。
- **仍可主張**：GDFlex 是一維數值子序列距離，無視覺 token。**我沒有核實它是否明確處理 twin-freak 或重複異常**（摘要未提）；寫作時不要把它歸為 twin-freak 的修復方法。
- **註**：Imamura 也是 MERLIN（ICDM 2020）的作者之一（MERLIN 的原文有 twin-freak 的討論，見 §2）。

### 1.6 SoftPatch（NeurIPS 2022）
- **出處**：Xi Jiang et al. *SoftPatch: Unsupervised Anomaly Detection with Noisy Data.* NeurIPS 2022（arXiv:2403.14233）；擴充版 *SoftPatch+*，Pattern Recognition（DOI 10.1016/j.patcog.2024.111295）。
- **方法核心**【摘要+】：影像 patch 記憶庫式異常偵測，首度處理**訓練資料含雜訊（異常混入）**。在建 coreset 之前，用雜訊判別器給 patch 離群分數做 patch 級去噪，並把分數存進記憶庫以「軟化」偵測邊界。
- **與本計畫最接近**：**自參照被污染**的影像版本——記憶庫裡有異常 patch 就會「解釋掉」測試異常。
- **不能主張**：記憶庫被異常污染會傷害近鄰式偵測；patch 級去噪／軟化記憶庫分數可緩解。
- **仍可主張**：SoftPatch 假設污染來自**訓練集**（有標準的測試時獨立性），本計畫的污染來自**測試序列自己**，且污染物是**目標異常的時間鄰近副本**；沒有時間位置結構。→ 實驗上可加「SoftPatch 式參考 patch 離群分數去噪」作零樣本臂（成本低，不需訓練）。

### 1.7 InCTRL（CVPR 2024）與 InCTRLv2
- **出處**：Jiawen Zhu, Guansong Pang. *Toward Generalist Anomaly Detection via In-context Residual Learning with Few-shot Sample Prompts.* CVPR 2024，arXiv:2403.06495，程式碼 mala-lab/InCTRL。InCTRLv2：Jiawen Zhu, Mengjia Niu, Guansong Pang，arXiv:2604.04632（**預印本，本輪未見正式收錄**）。
- **方法核心（InCTRL）**【全文】：OpenCLIP ViT-B/16+（凍結），用 few-shot 正常影像當「in-context 樣本提示」。(1) **多層 patch 殘差圖**：每層取查詢 patch 與所有提示 patch 中最相近者的餘弦距離，跨層平均；(2) **影像級殘差**：查詢的 CLS 特徵與提示原型特徵逐元素相減，經 adapter 後分類；(3) 文字提示先驗；整合成總分數，以輔助資料集（MVTec）上的**真實異常標籤**訓練少量投影層。消融：殘差運算優於「拼接」與「平均」；patch 級、影像級、文字三項互補。
- **方法核心（v2）**【摘要+】：加上判別式異常分數學習（DASL）與僅用正常資料的單類分數學習（OASL）雙分支。
- **與本計畫最接近**：**W2-R 的 A／B／C 三臂**——patch 距離摘要（等同臂 B 的距離摘要）與 q − r 殘差特徵（等同臂 C 的 q − r_j）都已出現，並且**有「殘差 vs 拼接」的消融**。
- **不能主張**：以 query 與參考的殘差特徵訓練異常分數頭；多層 patch 近鄰殘差；殘差特徵優於單純拼接的一般性觀察。
- **仍可主張**：InCTRL 的參考是外部提供的**少量乾淨正常樣本**，沒有時間位置、沒有污染、沒有 Δt；它的消融沒有 **C-shuffle** 式的配對打亂對照（只比較運算形式）。本計畫能主張的是：**(i) 時間條件式配對（含帶正負號的 Δt）、(ii) 配對正確性本身的對照（C vs C-shuffle）、(iii) 在被污染的自參照下的行為**。→ 實驗：W2-R 的 C − C-shuffle、C − B。
- 【推論】審稿人若來自影像 AD，會把 W2-R 當作「InCTRL 搬到折線圖」。C − B 的判準（R9 §8）是正確的防線：若 C 不勝 B，就連這個差異都不能主張。

### 1.8 SCLIP、ClearCLIP
- **出處**：SCLIP：Feng Wang, Jieru Mei, Alan Yuille，ECCV 2024，arXiv:2312.01597。ClearCLIP：Mengcheng Lan et al.，ECCV 2024，arXiv:2407.12442。
- **方法核心**【摘要+】：兩者都是**免訓練**修改 CLIP 視覺編碼器**最後一層**以改善密集預測。SCLIP 以 Correlative Self-Attention（CSA）取代自注意力；ClearCLIP 指出**殘差連接**是雜訊的主要來源，並做三項修改：移除殘差連接、改用 self-self attention、捨棄 FFN；其論點是 CLIP 的圖文對比訓練「以局部可辨識性為代價強調全域特徵」。
- **與本計畫最接近**：Stage 2 的「像素不變 token 被全域注意力拉動」與 key-block 介入，以及 W2-Q 的「從第 4／8／12 層取 token」。
- **不能主張**：CLIP 末層的全域注意力／殘差路徑會損害局部 token 的辨識性；用注意力修改作免訓練補救。（延伸：MaskCLIP arXiv:2112.01071、*Vision Transformers Need Registers* arXiv:2309.16588 也已描述 ViT 特徵圖的全域污染與高範數偽影 token——我核實了兩者存在與摘要，未讀全文。）
- **仍可主張**：這些工作都在自然影像語意分割；**折線圖上的 token 位移、其對異常分數與 halo 的下游後果**、以及 key-block 介入的 71.8%／86.0% 縮減，是時間序列特有的量化。→ 實驗：Stage 2 的介入在 W1a 探針上以固定 renderer 重現；並建議加一個「ClearCLIP 式末層修改」作為免訓練對照臂（只要重新前向，不需訓練）。
- 若審稿人問「為何不直接用 ClearCLIP」，答案必須是實驗：它在 W1a 的 Δ_Q 上是否同樣縮小。

### 1.9 VisualAD（CVPR 2026）
- **出處**：Yanning Hou et al. *VisualAD: Language-Free Zero-Shot Anomaly Detection via Vision Transformer.* CVPR 2026, pp.21346–21356，arXiv:2603.07952，程式碼 github.com/7HHHHH/VisualAD。
- **方法核心**【摘要+；細節沿用 S5_LIT】：在凍結 ViT 中插入可學習的 normal／anomaly 兩個 token，與 patch token 跨層互動；以空間感知交叉注意力（SCA）與自對齊函式（SAF）重校準 patch 特徵；每個 patch 以對兩個 token 的相對相似度計分；摘要明說可套用 CLIP 影像編碼器與 DINOv2。需輔助資料集的影像與像素標籤訓練（S5_LIT 記載）。
- **與本計畫最接近**：W2-Q「凍結 ViT 多層 token＋小型可訓練 head」；以及「CLIP 與 DINOv2 皆可套用」可作 W3 的背景。
- **不能主張**：凍結多層 ViT token 上的輕量可訓練異常證據 head；視覺 normal／anomaly prototype。
- **仍可主張**：nuisance／context／preserve 三項配對約束（見 §3）、時間欄的逐點監督、以及與同容量 Q1／Q3 的對照；VisualAD 沒有任何「對無關 context 不變」的約束。

### 1.10 RAMSAD（NeurIPS 2026）
- **出處**：Christos Panourgias, Roberto Stanzione, Adrien Petralia, Themis Palpanas, Paul Boniol. *Retrieval Over Training: Similarity search-based Model Selection for Time Series Anomaly Detection.* NeurIPS 2026 poster #S2704，arXiv:2610.20243（v2），程式碼 github.com/Hendrix8/RAMSAD。
- **方法核心**【摘要+】：模型選擇。對新序列在歷史序列知識庫中做相似度檢索，取 top-k 相似序列，移轉它們的偵測器成績檔案；可用標準距離或嵌入表示。
- **與本計畫最接近**：關聯很弱。檢索的對象是「序列」而非「視窗內 token」；目標是選偵測器，不是計分。
- **不能主張**：不適用。
- **仍可主張**：不相關；僅在 Stage 4 的「依序列選 k3 vs x30」路由議題上有關（S4_NIPS_A 已處理）。**不建議把它列為新穎性威脅**。

### 1.11 VLM4TS／ViT4TS 之外的視覺 TSAD 近鄰（本輪新增，審查未點名）
- **TRACE**（Shashank Mishra et al.，arXiv:2612.10987，2026-12-07，預印本）【全文】：多變量；「相依性感知軌跡渲染」（每個時間步是一條跨變量折線）＋**凍結 CLIP ViT-L/14 patch 記憶庫（只含正常參照）**＋逐 patch 最近鄰餘弦距離；TSB-AD-M 上 VUS-PR 0.436。骨幹消融見 §5。與本計畫的關係：同樣是「凍結 CLIP patch kNN」，但參照是外部乾淨正常資料，且不處理自參照污染。
- **PRISM**（arXiv:2608.03926）、**VAN-AD**（arXiv:2603.26842）：【摘要+】分別研究多通道影像化的多變量 TSAD、以 MAE 加 normalizing flow 的 TSAD；骨幹資訊見 §5。

---

## 2. Twin-freak（Matrix Profile／discord 文獻）

**術語與出處**【事實】
- discord 定義：與其「最近的非平凡匹配」距離最大的子序列。若異常發生兩次，兩者互為最近鄰，距離小，discord 定義失效——稱為 twin-freak 問題。
- 一手來源：DAMP 長版（Lu, Wu, Mueen, Zuluaga, Keogh，*Matrix Profile XXIV*，KDD 2022；長版 cs.ucr.edu/~eamonn/DAMP_long_version.pdf）明確寫「informally called the twin-freak problem」，並指出**左矩陣輪廓（left-MP）只和過去比，因此只標記第一次出現**；MERLIN（Nakamura, Imamura, Mercer, Keogh，ICDM 2020）也提到，修法是第一近鄰改第 k 近鄰，並說實務上少見，且指出有論文為了展示「對 twin-freak 不變」而複製貼上資料來製造情境；Keogh 的 Matrix Profile 教學投影片也有同樣的處理。
- 修法的家族【事實／二手】：(1) k 近鄰／第 m 近鄰 discord（J-distance discord：Huang et al. 2015；K-distance discord：Thuy et al. 2016——此兩篇我只從 Zymbler & Kraeva，arXiv:2304.01660，與另一篇綜述節錄讀到，**未讀原文**）；(2) 左／因果輪廓（DAMP）；(3) 聚類式「全域分布」方法（NormA、SAND；VLDB 2025 的 Glance-and-Focus 論文把它們歸為 pattern-based 並指出局部視角不足）；(4) HYDRA（§1.4）。
- 多維 Matrix Profile 論文（arXiv:2409.09298，v2 2026-04）【摘要+】：在無監督設定下 k > 1 較好（測試序列內可能有重複異常），在半監督（訓練資料不含異常）下 k = 1 較好——這與本專案已有的 k3／x30 觀察方向一致。
- Keogh 的態度也值得引用【事實】：「如果一個『異常』發生很多次，它很可能不是異常，而且我們多半已經知道它」——**重複出現的是異常還是正常，本身就是語意模糊**。這正是 W1a「T-weak 副本 vs T-normal 正常重複對照」的理論位置。

**對本計畫的影響**
- **不能主張**：發現「自參照近鄰法會被異常副本遮蔽」；「第 k 近鄰能緩解」；「左／因果參照能避免」。這些在 discord 文獻裡是 15 年以上的常識。
- **仍可主張**：(a) 在**視覺 patch token 的跨視窗、帶 stride 的高度重疊視窗**上量化這個遮蔽，並分離**時間鄰近副本**與**遠處副本**（P-REF 的相鄰 vs 分散槽）；(b) 學習式 head 能否區分「正常重複」與「異常副本」（W2-R）。
- **建議補一個零樣本臂**【推論】：**左／因果參照臂**（查詢只和起點更早的視窗比）。它成本極低，是 DAMP 的直接視覺對應；W2-R 的帶正負號 Δt 特徵若有增益，審稿人會問它是否只是重新學出 left-profile。這個對照能把增益歸因於「配對特徵」而非「方向性」。

---

## 3. 時間序列／影像異常偵測中的反事實與選擇性一致性訓練

### 3.1 **Anlu**（高重疊，審查未點名，建議必引）
- **出處**：Tian Lan, Yifei Gao, Yimeng Lu, Xuming An, Meng Wang, Yue Pan, Wenjun He, Chen Zhang. *Anlu: Enabling In-Context Time Series Anomaly Detection in Foundation Models via Counterfactual Supervision.* arXiv:2610.06180（2026-10-05，預印本；未見收錄資訊）。與 VETime 同實驗室。
- **方法核心**【摘要+；主文 HTML 抓取失敗，只讀到摘要與搜尋節錄】：研究「參考條件式」TSAD：參考記錄提供預期行為的證據，推論時模型參數固定。論點是**只提供參考不夠**——當訓練異常光看查詢就能辨識，偵測器會擬合目標卻忽略參考。因此提出**反事實監督**：一個查詢配兩個支持不同正常規則的參考，並在各參考下分別標註；在兩個標籤不一致的位置，忽略參考的偵測器不可能同時擬合兩個目標。以參考記憶體＋零初始化閘控 adapter 加到凍結的 TSFM 上；TSB-AD-U 350 條序列上 VUS-PR 0.542 → 0.607；**把參考換成零則降到 0.499**。
- **與本計畫最接近**：**W1b（相同局部、不同情境）與 W2-R（C vs C-shuffle）的設計原則**——「用配對使忽略參考的模型無法同時擬合」「零參考／打亂參考的介入檢驗」。
- **不能主張**：以配對反事實監督強迫模型使用參考／情境；以替換參考檢驗模型是否真的在用參考；時間序列異常取決於運作 regime。
- **仍可主張**：Anlu 是 TSFM 數值 backbone＋adapter，不是視覺 token；它處理的是「規則不同的兩個**乾淨**參考」，不是**被污染的自參照**，也沒有「無關 context 不應傳遞」的約束（Q 路徑）。本計畫的 C-shuffle（打亂配對、容量相同）比 Anlu 的零參考更嚴格，這可以寫成方法學上的小改進，但**不能寫成概念首創**。
- **風險**【推論】：Anlu 與 CAPS 同屬 NeurIPS 2026 同組作品；TSAD 審稿人很可能把它們當作「counterfactual pairing in TSAD」的標準引用。

### 3.2 **CAPS**（Gao et al.，NeurIPS 2026）
- **出處**：Yifei Gao, Tian Lan, Yimeng Lu, Xuming An, Meng Wang, Wenjun He, Yijie Li, Chen Zhang. NeurIPS 2026 poster #151678（Dec 10）。**標題在兩處不同**：NeurIPS 頁面為 *…via Counterfactual Pairing*，arXiv:2609.33610 為 *…via Context-Anchored Pairing*（以 arXiv 版為準，兩者是同一組作者、同一摘要主題）。程式碼 github.com/gyf-0623/caps。
- **方法核心**【摘要+，另讀了作者簡報節錄】：視理想的異常監督為「**相同時間情境下**正常與異常結果的配對比較」。用模擬的正常—異常配對學習結構表示與異常語意（重建、背景一致性、**配對內反事實重組**），再把語意以殘差形式實例化到目標領域的參考軌跡，產生「情境錨定」的正常—異常對應物，供判別式偵測器學習；九個資料集上聚合表現最強。簡報明講「同一個局部上升下降，在穩定背景是異常、在週期背景是正常」。
- **與本計畫最接近**：**W1b 的核心直覺**（identical local pattern、不同情境）與「配對介入」的語彙。
- **不能主張**：「同一局部型態在不同時間情境下可正常或異常」這個動機；「配對反事實／情境錨定」作為 TSAD 訓練訊號；「背景一致性」。
- **仍可主張**：CAPS 的目標是**合成異常以回復監督**，被約束的是偵測器的決策邊界；不處理**視窗內 context 擴散（halo）**、**跨視窗自參照副本**，也沒有視覺 token。W1b 的新意只能放在：**平衡 2×2＋像素層級局部輸入完全相同＋偽影品質契約**，用於**診斷**既有模型（不是訓練資料生成）。
- 【推論】CAPS 的簡報例子與 W1b 設計幾乎同構；**不要把 W1b 寫成新的 contextual anomaly 概念**。

### 3.3 Co-TSFA（預測領域的選擇性不變）
- **出處**：Joel Ekstrand, Zahra Taghiyarrenani, Slawomir Nowaczyk. *Contrastive Time-Series Forecasting with Anomalies.* arXiv:2512.11526（v2 2026-10-03；頁面註記 Reviewed on OpenReview，**期刊／會議名未核實**）。
- **方法核心**【摘要+】：預測模型要「學會何時忽略異常、何時回應」。以「與預測相關／不相關」兩類擴增產生配對，並以潛在—輸出對齊損失綁定表徵變化與預測目標變化，達成**對無關擾動不變、對有意義擾動敏感**。
- **與本計畫最接近**：「對無關 context 穩定、對有意義 context 敏感」的**表述與訓練目標形式**幾乎一致，只是任務是預測。
- **不能主張**：時間序列中「無關擾動不變、有意義擾動敏感」的選擇性正則化概念。
- **仍可主張**：異常偵測（逐點標籤、事件覆蓋）、視覺 token、hinge 形式的 nuisance／context／preserve 三項、sham 對照（Q3）。

### 3.4 一般機器學習的理論與資料基礎
- **Veitch et al.**，*Counterfactual Invariance to Spurious Correlations: Why and How to Pass Stress Tests*，NeurIPS 2021（spotlight），arXiv:2106.00545【摘要+】：把「改變無關部分不應改變預測」形式化為反事實不變性，並指出因果結構決定需要何種正則化。
- **Kaushik, Hovy, Lipton**，*Learning the Difference that Makes a Difference with Counterfactually-Augmented Data*，ICLR 2020，arXiv:1909.12434【摘要+】：人工修訂文件使標籤翻轉但盡量少改，訓練後對偽特徵較不敏感（NLP）。
- **不能主張**：選擇性不變／反事實擴增的概念與其對偽相關的好處。
- **仍可主張**：這些工作沒有涉及異常偵測的逐位置標籤約束、視覺 token 或自參照。

### 3.5 其他相鄰工作（只做定位）
- **NCAD**（Carmona et al., arXiv:2107.07702，2021）【摘要+】：名字含 "Contextual"，但「context」指視窗之前的**上下文視窗**，並以注入合成異常學邊界；是「contextual」命名衝突的例子，不是 Chandola 意義的 contextual。
- **PCRTA**（IJCAI 2024）【搜尋節錄】：擴增函數中以「最後一個觀測值對前 k 個平均的偏移」產生 contextual anomaly（見 §4）。**RedLamp**（KDD 2025）【摘要+】：多類別偽異常與軟標籤。兩者都是擴增式合成，沒有選擇性不變約束。
- **BoundarySupport**（§1.3）：同一影像擴增＋token 排除（保留像素不變的 token）的**配對控制設計**。
- **One-to-Normal**（NeurIPS 2024，S5_LIT 已處理）：影像上以個人化擴散模型產生查詢的正常反事實。
- JoCE（Pattern Recognition 2026）等是**反事實解釋**（事後生成），不是訓練約束。

### 3.6 本節的整體判斷
【推論】**我沒有找到**在時間序列或影像 AD 中，對「標籤不變位置」施加 nuisance 不變、對「相同局部不同情境」施加排序、對「事件內部」施加保留，並以**非特異性 sham 約束**對照的三項訓練契約。但這不是系統性回顧，只能說**本輪搜尋未發現**，不能寫成「首創」。**概念層面**（反事實不變＋有意義敏感）已有 Veitch、Kaushik、Co-TSFA、Anlu、CAPS；**可爭取的只剩具體的契約設計與其受控驗證**。

---

## 4. Contextual anomaly：標準定義與合成方式（核對 W1b 的平衡 2×2）

**標準定義**
- **Chandola, Banerjee, Kumar** (2009), *Anomaly detection: A survey*, ACM Computing Surveys 41(3), Art.15, DOI 10.1145/1541880.1541882【事實，讀了技術報告版與 CSUR 節錄】：若一個資料實例**只在特定 context 下**才是異常，則稱 contextual anomaly（亦稱 conditional anomaly，引 Song et al. 2007）。每個實例有**情境屬性**（決定鄰域；時間序列中是時間／位置）與**行為屬性**（非情境特徵）；異常由行為屬性在特定情境內的值決定；「**一個在行為屬性上完全相同的實例，在另一個 context 下可能是正常**」是關鍵性質（原文以月均溫為例）。
- **Song, Wu, Jermaine, Ranka** (2007), *Conditional Anomaly Detection*, IEEE TKDE【搜尋節錄】：環境屬性 vs 指示屬性。
- **Lai et al.** (2021), *Revisiting Time Series Outlier Detection: Definitions and Benchmarks*, NeurIPS Datasets & Benchmarks【摘要+】：行為導向分類：點級（global、contextual）與模式級（shapelet、seasonal、trend）；contextual outlier 是**偏離其鄰近時間範圍（context）的點**，以 δ = λ·σ(X_{t−k,t+k}) 的形式界定；提出統一的合成準則並生成 35 個合成資料集。
- **Boniol, Paparrizos, Palpanas**（EDBT 2023 教學）：contextual anomaly 是「在整體分布範圍內，但在特定 context（如一個視窗）下偏離」。**Blázquez-García et al.**（ACM CSUR 2021）：異常取決於 context；全域與區域異常的定義取決於使用多少序列當作 context。
- **VETime／VLM4TS**：「context anomaly」＝長程結構性違反（§1.2）。

**常見合成方式**【事實／二手】
- Lai et al.：依上述類型的合成準則（含 seasonal／trend 等模式型）。
- PCRTA（IJCAI 2024）：把最後觀測值偏移到「前 k 個平均 ± 偏移量」以模擬 contextual anomaly。
- TSB-UAD（Paparrizos et al.，VLDB 2022；經 *Dive into Time-Series Anomaly Detection: A Decade Review* 的描述）：提供 11 種轉換以模擬不同異常類型。
- CAPS／Anlu（§3）：用模擬機制或規則不同的參考做配對。

**核對 W1b**【推論】
- **符合**：W1b 把「行為屬性（局部波形 u）固定、情境屬性（c0 vs c1）改變」操作化，並用平衡 2×2 把局部差異抵銷，正是 Chandola 定義的受控版本。這是好的、有文獻根基的設計。
- **不同於**：Lai／PCRTA 的 contextual 是「**點相對鄰近 k 點的偏移**」；W1b 是「**半週期相位失配**」，接近 Lai 的 seasonal／shapelet 類，而不是其 contextual outlier。**請不要寫成「依標準 contextual anomaly 合成」**——文獻中**沒有**單一標準的合成程序。
- **建議措辭**：「依 Chandola et al. (2009) 的定義，以平衡的情境交換 2×2 操作化 context-conditional（相位失配）異常」，並聲明與 Lai (2021) 的 point-contextual 不同。
- **文獻中未見**：「同一局部片段在兩種正常情境間做複製＋crossfade、並以像素逐位元相同檢查與短支援偵測器偽影檢查」的組合——但這是**本輪未搜到**，不是已證明不存在。拼接偽影的顧慮（R8 §2.2）在 CAPS 的「背景一致性」與 BoundarySupport 的「排除被改動 token」中有類似的處理動機，可引為旁證。
- **未核實**：影像領域的 MVTec LOCO（邏輯異常：零件正確但排列錯誤）與 W1b 在概念上類似，但我本輪沒有核實，建議另查後再引。

---

## 5. 視覺預訓練骨幹用於時間序列影像化異常偵測的比較研究

**結論先寫**：**沒有找到**在同一凍結 patch-kNN 折線圖 AD 協定下，同時比較 CLIP、DINO、監督式 ImageNet ViT、隨機 ViT 的研究。最接近的是 TRACE（CLIP vs DINOv2）與 VETime（CNN／CLIP／MAE）。結論並不一致，這對 W3 有利，也有風險。

| 工作 | 比較內容 | 協定 | 結果（作者報告） | 備註 |
|---|---|---|---|---|
| **TRACE**（arXiv:2612.10987，預印本）【全文】 | 凍結 CLIP ViT-L/14、OpenCLIP ViT-B/16、DINOv2（尺寸附錄才有，本輪未讀） | 多變量軌跡渲染＋正常參照 patch 記憶庫＋最近鄰；TSB-AD-M VUS-PR | 0.436／0.424／0.380；三者皆超過最佳基線 0.354；作者結論「語言—影像預訓練有幫助」 | 單次執行；設定於 tuning split 選；**不是折線圖，參照是外部乾淨資料** |
| **VETime** App. D.1 Table 13【全文】 | ResNet、ConvNeXt-Base、CLIP-Base、MAE-Base、MAE-Large | 視覺特徵凍結，其餘融合模組訓練；NAB／WSD／YAHOO | CLIP-Base 與 MAE-Base 的 VUS-PR：32.72 vs 32.98（NAB）、30.90 vs 33.85（WSD）、86.12 vs 88.61（YAHOO）；CNN 明顯較差；MAE-Large 無穩定增益 | 作者把 MAE 較好**推測**為重建式預訓練保留細部結構（無對照實驗證實）；非免訓練；無 DINO、無監督式 ViT |
| **VLM4TS** Fig.4【全文】 | ViT-B/32、B/16、H/14（CLIP 家族） | ViT4TS，F1-max，CPU 時間 | B/32 在 NAB −14.89%、YAHOO −8.99%；H/14 在 YAHOO 較好但 >50 s/序列 | 只在 CLIP 家族內縮放 |
| **TiViT**（arXiv:2506.08641）【摘要+】 | OpenCLIP、SigLIP 2、DINOv3 凍結 ViT | **分類**（158 個資料集）；附錄另有 UCR Anomaly 上以 6 層 OpenCLIP ViT-B 加線性重建 head | 以 OpenCLIP 表示為主；發現**中間層**（內在維度高）最有效 | 不是免訓練的 AD 骨幹比較；但**中間層**發現支持 W2-Q 取第 4／8／12 層 |
| **From Images to Signals**（Zhao, Shen et al.，arXiv:2505.24030／TMLR 2026）【摘要+】 | 監督式 ViT、Swin vs 自監督 MAE、SimMIM；另評 DINOv2、MLCD、Qwen2-VL 視覺塔 | 分類與長期預測 | 分類上監督與自監督相當；預測上自監督較好 | **不含異常偵測**（作者自述把 AD 留給未來） |
| **PRISM**（arXiv:2608.03926）【摘要+】 | ImageNet 預訓練 ResNet18 編碼器（凍結）vs 從頭訓練的 CNN-AE | 多變量影像化＋AE | 凍結編碼器保有約 92% 的微調表現 | 比較「有無預訓練」，不比較預訓練目標 |
| **VAN-AD**（arXiv:2603.26842）【摘要+】 | MAE 三種規模（112M／330M／657M） | MAE＋normalizing flow | 規模變大不一定更好 | 作者把 CLIP 列為未來工作 |
| **BoundarySupport**（影像） | 以 DINOv2 為特徵 | MVTec／VisA／Real-IAD | — | 影像領域慣用 DINOv2；**PatchCore**（CVPR 2022，arXiv:2106.08265）為監督式 ImageNet 特徵的 patch 記憶庫起點 |

**對 W3-mini 的影響**【推論】
- **不能主張**：「首度證明視覺預訓練對時間序列 AD 有用」「CLIP 優於 DINO」或反之——TRACE 與 VETime 已各給出方向相反的單點證據（CLIP > DINOv2；MAE > CLIP）。
- **仍可主張**：在**同一固定協定**（同渲染、同參考池、同讀出）下，**同時**含隨機 ViT、DINO、CLIP、raw／形態頻譜特徵，並在**受控介入探針（W1a／W1b）**上比較「halo 與遮蔽是否為視覺 Transformer 或 CLIP 特有」。這個組合在本輪文獻中沒有出現。需要 W3-mini 的 30 組主對比（CLIP−DINO、CLIP−Random、CLIP−Raw）。
- **風險**：計畫選 **DINO v1 ViT-B/16**（為對齊 15×15 patch）；TRACE 與 BoundarySupport 用的是 **DINOv2**。審稿人很可能問「為什麼不是 DINOv2」。→ **建議**在預算許可下加一個 DINOv2（輸入縮放使 patch 網格大致對齊，或明講網格不同）作**敏感度臂**，其結果即使不是主對比，也能擋住這個質疑。
- **用詞**：R8 已提醒「只選一個非 CLIP 骨幹，不能把差異全歸因於預訓練目標」；再加上 MAE（VETime 的發現）更完整，但這是第三個骨幹，請在 W2 之後再決定。

---

## 6. 對 Stage 6 計畫的具體修改建議（只列與文獻有關的）

1. **§7「新穎性」相鄰工作清單**補上：**Anlu、CAPS、Co-TSFA**（§3）、**DAMP／MERLIN／twin-freak 系列與 HYDRA**（§2）、**TRACE／VETime D.1**（§5）、**ClearCLIP／SCLIP**（§1.8）、**Veitch 2021、Kaushik 2020**。
2. **新增零樣本對照臂**（低成本，不需訓練）：左／因果參照臂（DAMP 式）；HYDRA 式代表窗過濾（官方程式碼）；SoftPatch 式參考 patch 離群去噪；ClearCLIP 式末層修改。這四個各自對應一個「審稿人會問」的問題。
3. **W1b 命名**：改「context-conditional（phase-mismatch）anomaly」，並引 Chandola (2009)；不要說 standard contextual synthesis。
4. **VETime 公開權重**在 W1a／W1b 探針上做推論，作為「SOTA 是否也有同樣失效」的外部檢驗。
5. **W3**加 DINOv2 敏感度臂；並在 limitations 中寫明 TRACE 與 VETime 的方向相反結果。
6. **措辭**：全文避免「first／novel framework／we introduce a new loss」；改用「controlled intervention study」「measurement protocol」「pilot of a training contract」。

---

## 7. 整體定位建議

【推論】

**可站得住的論文型態**：*診斷＋受控介入協定＋小型訓練契約 pilot*，而不是新方法論文。
- **主張 1（最穩）**：一套對凍結視覺 TSAD 的**受控介入協定**，把「無關 context 的擴散（Q）」「有意義 context 的辨識（W1b，Chandola 定義的受控版）」「相似副本遮蔽（R）與正常重複」分開量測，附像素逐位元不變檢查與拼接偽影品質契約。文獻中未見這個組合，但每個**概念**都已有先例（§1–§4），因此只能主張「協定與量測」。
- **主張 2（依 W1 結果）**：在 ViT4TS 式管線上，Q／R 的**效應大小與適用條件**（週期性來源 vs 其他、近距 vs 遠距副本）；若在 VETime 權重上也成立，則升級為「視覺 TSAD 的普遍現象」。
- **主張 3（最弱，需 W2 通過全部判準）**：nuisance／context／preserve 三項配對約束相對同容量 Q1 與非特異性 Q3 的增量；R 端的配對特徵相對 C-shuffle 與距離摘要 B 的增量。**即使成立，也只能寫為「pilot 證據」，不能寫概念首創**。

**需要避免的敘述**
- 「首次指出自參照被副本遮蔽」（twin-freak，15 年）。
- 「首次指出 context 使正常位置分數上升／token 被全域注意力污染」（ClearCLIP、SCLIP、BoundarySupport 已在影像領域描述）。
- 「首次用反事實配對訓練 TSAD」（CAPS、Anlu）。
- 「首次用 query–reference 殘差特徵」（InCTRL）。
- 「首次比較視覺骨幹」（TRACE、VETime）。

**可以放大的差異**
- 時間序列特有的**證據歸屬問題**（視窗重疊、stride、跨視窗自參照、帶正負號的時間偏移）。
- 以**受控配對、固定尺度、含負對照與品質契約**的方式量測，且**如實報告 CI 寬或效應小**（Stage 6 的分流規則本來就是這個精神）。
- 對 SOTA（VETime）與數個免訓練補救（ClearCLIP 式、左參照、HYDRA 式）**一併檢驗**，讓結論不依賴單一管線。

---

## 8. 最可能被審稿人引用來質疑新穎性的 3 個工作

1. **Anlu**（Lan et al.，arXiv:2610.06180）——連同同組的 **CAPS**（NeurIPS 2026）。
   理由：TSAD、反事實配對、context 依賴、參考條件式、「替換參考檢驗模型是否在用參考」。直接涵蓋 W1b 動機與 W2-R 的 C-shuffle 概念，且同屆 NeurIPS。
   回應：對象不同（乾淨參考 vs 被污染自參照；視覺 token vs TSFM adapter；診斷 vs 合成監督）；需要 W1a（R 路徑）與 W2-R 的 C − C-shuffle／C − B 證據。
2. **BoundarySupport**（Chae et al.，arXiv:2608.23299）。
   理由：「像素不變 patch＋改變 context」的配對控制、近缺陷正常 patch 與遠處正常 patch 的選擇性分數差；與 Stage 2 的像素不變 token 位移幾乎同構，且該文已用於 R7 審查。
   回應：影像 AD；它把 context 當**增加正常參照**的來源，沒有檢驗 halo 的因果分解與自參照污染；需要 W1a Q 路徑的固定尺度 Δ_Q。
3. **HYDRA**（SIGMOD 2026）——連同 **DAMP／MERLIN** 的 twin-freak 譜系。
   理由：重複異常與污染參考集的專用解法，已在 TSB-AD 上排名第一；直接涵蓋 R 路徑。
   回應：必須以實驗回答（HYDRA／左參照在 W1a T-weak 上是否同樣被遮蔽；視覺 token 與數值子序列的差異）。

**次要但可能被引用**：InCTRL／InCTRLv2（q − r 殘差特徵，針對 W2-R）、Co-TSFA（選擇性不變的表述，針對方法部分）、ClearCLIP／SCLIP（針對 token 污染機制）。

---

## 9. 核實限制（誠實聲明）

- **未讀全文**（只讀摘要／節錄）：BoundarySupport、HYDRA、GDFlex（ACM 403）、SoftPatch、InCTRLv2、SCLIP、ClearCLIP、VisualAD（細節沿用 S5_LIT）、RAMSAD、CAPS、Anlu（HTML 抓取失敗，只有摘要與搜尋節錄）、Co-TSFA、Lai 2021、Chandola 2009（讀了技術報告版段落）。
- **未讀**：VLM4TS 附錄；TRACE 附錄（DINOv2 尺寸）；VETime 附錄除 D.1 外。
- **二手**：J-distance／K-distance discord 與 NormA／SAND 的細節，來自 Zymbler & Kraeva（arXiv:2304.01660）、DAMP 長版、GraphTS（PLOS ONE 2023）、VLDB 2025 論文的節錄。
- **未核實**：MVTec LOCO；twin-freak 這個詞**最早**出於哪一篇（只確定 Keogh 團隊的 DAMP／MERLIN 與教學投影片使用，GraphTS 引為 [19]，未追到原文）。
- **時效**：今天是 2026-12-09；TRACE（2026-12-07）、Anlu、VETime、CAPS 都是近兩個月內的工作，文獻流動快，**投稿前應再掃一次**。
- 本報告是一次性、非系統性的文獻回顧；「本輪未搜到」不代表不存在。
- 所有搜尋查詢**未包含**專案名稱、repo 名稱或任何個人資訊。

---

## 附錄：主要來源連結

- VLM4TS／ViT4TS：https://arxiv.org/abs/2506.06836 ； https://ojs.aaai.org/index.php/AAAI/article/view/39319 ； https://github.com/ZLHe0/VLM4TS
- VETime：https://arxiv.org/abs/2602.16681 ； https://neurips.cc/virtual/2026/loc/sydney/poster/149823 ； https://github.com/yyyangcoder/VETime
- BoundarySupport：https://arxiv.org/abs/2608.23299 ； https://github.com/jw-chae/boundary_support
- HYDRA：https://dl.acm.org/doi/10.1145/3802074 ； https://paparrizos.org/papers/HuangSIGMOD26a.pdf ； https://github.com/thedatumorg/HYDRA
- GDFlex：https://dl.acm.org/doi/10.1145/3711896.3736977
- SoftPatch：https://arxiv.org/abs/2403.14233 ； SoftPatch+：https://arxiv.org/abs/2412.20870
- InCTRL：https://arxiv.org/abs/2403.06495 ； https://github.com/mala-lab/InCTRL ； InCTRLv2：https://arxiv.org/abs/2604.04632
- SCLIP：https://arxiv.org/abs/2312.01597 ； ClearCLIP：https://arxiv.org/abs/2407.12442 ； MaskCLIP：https://arxiv.org/abs/2112.01071 ； Registers：https://arxiv.org/abs/2309.16588
- VisualAD：https://arxiv.org/abs/2603.07952 ； https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VisualAD_Language-Free_Zero-Shot_Anomaly_Detection_via_Vision_Transformer_CVPR_2026_paper.html
- RAMSAD：https://arxiv.org/abs/2610.20243 ； https://neurips.cc/virtual/2026/loc/sydney/poster/151927
- Anlu：https://arxiv.org/abs/2610.06180 ； CAPS：https://arxiv.org/abs/2609.33610 ； https://neurips.cc/virtual/2026/loc/sydney/poster/151678
- Co-TSFA：https://arxiv.org/abs/2512.11526 ； Veitch：https://arxiv.org/abs/2106.00545 ； Kaushik：https://arxiv.org/abs/1909.12434 ； NCAD：https://arxiv.org/abs/2107.07702
- DAMP 長版：https://www.cs.ucr.edu/~eamonn/DAMP_long_version.pdf ； MERLIN 長版：https://www.cs.ucr.edu/~eamonn/MERLIN_Long_version_for_website.pdf ； 多維 Matrix Profile：https://arxiv.org/abs/2409.09298 ； GraphTS：https://pmc.ncbi.nlm.nih.gov/articles/PMC10431630
- Chandola 2009：https://doi.org/10.1145/1541880.1541882 ； Lai 2021：https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/ec5decca5ed3d6b8079e2e7e7bacc9f2-Abstract-round1.html ； Blázquez-García 2021：https://dl.acm.org/doi/10.1145/3444690 ； Boniol 2023（EDBT 教學）：https://openproceedings.org/2023/conf/edbt/3-paper-200.pdf
- TRACE：https://arxiv.org/abs/2612.10987 ； TiViT：https://arxiv.org/abs/2506.08641 ； From Images to Signals：https://arxiv.org/abs/2505.24030 ； PRISM：https://arxiv.org/abs/2608.03926 ； VAN-AD：https://arxiv.org/abs/2603.26842 ； PatchCore：https://arxiv.org/abs/2106.08265 ； DINOv2：https://arxiv.org/abs/2304.07193
