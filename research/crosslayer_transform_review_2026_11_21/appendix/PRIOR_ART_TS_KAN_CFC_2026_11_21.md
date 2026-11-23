# 2024–2026 TSAD／KAN／CfC-LNN 先例核實與候選 A–D 重疊審查

審查日：2026-11-21。語言：繁體中文。候選底座：ViT4TS（240 點窗→折線圖→凍結 CLIP ViT-B/16→15×15 patch tokens→OEWK kNN，normal-only）。

## 0. 先讀：範圍、偏離與可信度

- **取得全文的方式**：`fetch_article_fulltext` 對 `10.48550/arXiv.*` 全部回傳「DOI not found in CrossRef」，改為直接下載 arxiv.org 的 PDF（以 pypdf 抽字；表格會走樣，數字皆回原文再核）。DOI 型（CfC、TFMAE、medRxiv、MDPI）仍用 fetch。
- **沙盒限制**：proceedings.iclr.cc、neurips.cc 被擋，未申請開通；AAAI 與 OpenReview 頁面回 520／瀏覽器驗證。因此 ICLR／NeurIPS／AAAI 場域依 arXiv 評註、PDF 頁尾或搜尋結果判定；ICML 2026（TimeRCD, PMLR v306 lan26b）與 ICML 2025（KAN-AD, PMLR v267 zhou25u）的 PMLR 頁面為第一手讀取。
- **僅摘要**：TFMAE、DKD-KAN、KANGT、S4D-CfC（medRxiv）、KAN-biosignal（medRxiv）、FourierKAN-GCF；**僅搜尋摘要（未能第一手核實，不得推斷細節）**：KambaAD、Liquid NN 影片 AD、MAET、MFRM。這些欄位已填「未明示」。
- **非精讀**：KAN 基準比較論文（2607.13413、2611.02856、2412.13571、2504.13593、2507.04690）、TimeRadar、LEARN-TS、TimeRep、DisenMamba 為摘要＋關鍵段 grep；CfC 期刊版只核對摘要，實驗數字取自 arXiv v2（期刊版可能不同）。程式碼只讀了 KAN-AD（kanad.py 全檔）、ViT4TS（clip_vision.py）與兩個 KAN 實作的 README；CrossAD、PaAno、VETime、TFMAE repo 只確認存在。
- **合併表格**：為避免 12 欄表格膨脹，三組相近論文（KAN 2026 基準、KAN 效率類、KAN 蒸餾/重構類、兩篇 medRxiv 生理訊號）各合併為一張表，成員差異在欄內以 (a)(b)… 標註。
- **未做**：沒有跑任何實驗；沒有使用 OpenAlex 或引用圖追蹤；所有「未找到」皆為有界搜尋結果，不是不存在的證明。KAN ICLR 版的 MNIST 過擬合數字僅見搜尋摘要，視為暫定。
- **日期**：arXiv 編號 26xx 的論文為當前環境時間（2026-11-21）下可取得之預印本。

## 1. 名稱線索核實總表

| 線索 | 結果 | 備註 |
|---|---|---|
| CrossAD（NeurIPS 2025） | 存在 | arXiv 2510.12489；跨尺度為輸入時間尺度，非網路層（見 §3） |
| KAN-AD | 存在 | ICML 2025；**使用 Fourier 基底；訓練非嚴格 normal-only（TODS 訓練集含異常）；釋出碼並非 KAN 層** |
| Fourier KAN / Efficient KAN | 存在（GitHub 社群實作） | 皆非論文；FourierKAN README 自稱「untested」；efficient-kan 為 pykan 的效能改寫 |
| KAN or MLP: A Fairer Comparison | 存在 | arXiv 2407.16674，技術報告 |
| CfC（Nat. Mach. Intell. 2022）／LTC（AAAI 2021） | 皆存在 | 優勢在速度與不規則取樣；等距取樣下無決定性優勢 |
| CfC/LNN 用於 TSAD 2024–2026 | 僅找到薄弱例 | GNSS 欺騙偵測（監督式，2608.11790）；其餘為生理訊號/影片分類，無 normal-only TSAD |
| Masked temporal feature modeling TSAD（≥2 篇） | 找到 ≥4 篇第一手 | DADA（ICLR 2025）、TimeRCD（ICML 2026）、TimeRadar、LEARN-TS；TFMAE 僅摘要 |
| TimeRCD（ICML 2026, PMLR v306 lan26b） | 存在 | PMLR 頁 pp.62494–62529 已讀 |
| PaAno（ICLR 2026） | 存在 | arXiv 2602.01359 |
| Anlu arXiv 2610.06180 | 存在 | PDF 標 Preprint；ICML 2026 之說僅見 arXiv 列表頁，不採用 |
| VETime arXiv 2602.16681 | 存在 | 場域未能確認 |
| ITF-TAD arXiv 2408.14756 | 存在 | 實為 Training-Free Time-Series Anomaly Detection；CWT＋PatchCore，不是折線圖 |
| ViT4TS/VLM4TS | 存在 | AAAI 2026 Oral（arXiv 評註） |

## 2. 結論摘要

- **沒有單一論文完全涵蓋 A–D 任一候選的完整設定**，但 **A 與 B-線性在機制層已被 L2BT（IEEE Access 2025）與 FATE／Fault-Guided（arXiv 2026-11-05）涵蓋**：它們以凍結 ViT、僅正常資料、深→淺逐 patch MLP 映射、預測殘差作分數。A 剩下的空缺只有「殘差 memory kNN」「渲染折線圖＋CLIP」「TS 域」。
- **C**：沒有 KAN 作跨層映射的先例，但公平比較證據不利於 KAN，且 KAN-AD 的釋出碼並不是 KAN 層。
- **D**：沒有「凍結影像 token 列序列＋normal-only masked/predictive 時序模型」的先例；最近為 VETime（有標籤）與 PaAno（原始值）。CfC/LNN 的優勢條件（不規則取樣）在等距 15 列序列上不適用。

## 3. 各論文 12 欄表（含核實來源與深度）

### P1. CrossAD（NeurIPS 2025）

**核實狀態**：已核實存在（arXiv 評註與 PDF 頁尾皆標 NeurIPS 2025）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Li, Shentu, Shu, Zhang, Li, Jin, Yang, Guo. CrossAD: Time Series Anomaly Detection with Cross-scale Associations and Cross-window Modeling. NeurIPS 2025；arXiv 2025-10-14 |
| — 核實 URL | https://arxiv.org/abs/2510.12489 ；程式 https://github.com/decisionintelligence/CrossAD |
| — 核實深度 | 全文（§3.1–3.3、Eq.1、Table 3 ablation）＋ GitHub repo 存在確認（未讀程式碼）。NeurIPS proceedings 網域被沙盒擋下，場域僅憑 arXiv 評註與 PDF 頁尾 |
| 2 Backbone | Transformer encoder（scale-independent mask）＋ decoder（cross-scale mask）；patch embedding 為 MLP；從頭訓練 |
| 3 Frozen / Fine-tuned | 否，全模型可訓練 |
| 4 異常標籤／輔助異常資料 | 訓練目標僅 Eq.(1) 的重構 MSE；是否用異常標籤：論文未明示（Related work 把方法歸為 unsupervised） |
| 5 Normal-only 訓練 | §3.2 稱「從正常時序學習跨尺度關聯」；訓練資料是否經過異常過濾：未明示 |
| 6 使用的 layer | 不涉及凸顯的層選擇；「尺度」是對輸入序列做 average pooling 得到的 m 個時間解析度，不是網路深度 |
| 7 跨層轉換（一層→另一層） | 無（粗尺度→細尺度的映射發生在輸入時間尺度，不是網路層之間） |
| 8 學習正常層間關係 | 否；學的是正常資料的跨「時間尺度」關聯（用粗序列重構細序列） |
| 9 直接建模 layer residual | 否；分數為各尺度重構誤差經內插聚合（Eq.1 的 ‖X_i−X̂_i‖²） |
| 10 應用於時序異常偵測 | 是（多變量、channel-independent） |
| 11 短時／局部異常改善 | 無專屬證據。動機段稱細尺度利於點異常；Table 3 ablation（PSM/MSL/GECCO）顯示加入 cross-scale reconstruction 使 VUS-ROC +2.47%、VUS-PR +9.18%（相對只做各尺度自重構），未按異常長度分層 |
| 12 與候選 A/B/C/D 最實質差異 | A/B：映射在輸入空間而非 CLIP 特徵層；C：無 KAN；D：cross-window 為「可學習 query library＋全域 prototype 跨窗共享」，與單窗內 15 個 patch-column 的序列模型無關；非凍結視覺編碼器 |

### P2. KAN-AD（KAN 用於 TSAD）

**核實狀態**：已核實存在（ICML 2025，PMLR v267 zhou25u 頁面可讀；arXiv 2411.00278）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Zhou, Pei, Sun, Han, Gao, Zhang, Xie, Pei, Li. KAN-AD: Time Series Anomaly Detection with Kolmogorov–Arnold Networks. ICML 2025, PMLR 267:79136–79149；arXiv 2024-11-01 |
| — 核實 URL | https://proceedings.mlr.press/v267/zhou25u.html ；https://arxiv.org/abs/2411.00278 ；https://github.com/CSTCloudOps/KAN-AD |
| — 核實深度 | 全文（摘要、§1–4、RQ4）＋官方程式碼 kanad/kanad.py 全檔讀取 |
| 2 Backbone | 論文：以 KAN 為骨幹，B-spline 改為截斷 Fourier 級數，再接 1D 卷積估計係數、差分去趨勢；程式碼實作（我讀到的 kanad.py）：固定的 cos(order·x) 特徵＋Conv1d/BatchNorm/GELU，MSE 預測下一點；並未呼叫 pykan 或 efficient-kan 層 |
| 3 Frozen / Fine-tuned | 否，從頭訓練；Fourier 基底函數本身固定、只學係數（論文/摘要頁敘述，程式碼亦為固定 cos 特徵） |
| 4 異常標籤／輔助異常資料 | 訓練為預測式 MSE，程式碼訓練階段未使用標籤；標籤僅用於評估。論文問題設定（§2.1）有定義標籤 C 但說明目標是用 x_0..x_i 預測 c_i |
| 5 Normal-only 訓練 | 否（嚴格而言）：TODS 訓練資料「含大量異常」，論文以此強調抗噪；UCR 訓練集無異常；RQ4 以漸增異常比例測試污染魯棒性 |
| 6 使用的 layer | 無（直接作用於原始值窗口） |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否；分數為預測殘差（時間點層級） |
| 10 應用於時序異常偵測 | 是（單變量為主，另有 channel-independent 多變量延伸） |
| 11 短時／局部異常改善 | 論文主張的是「對局部 peak/drop 干擾的魯棒性」（平滑 Fourier 擬合不被局部異常帶偏），不是短異常偵測增益。獨立第三方（PaAno ICLR 2026 Table 2，TSB-AD-U）KAN-AD VUS-PR 0.40，低於 PaAno 0.53 |
| 12 與候選 A/B/C/D 最實質差異 | C：KAN-AD 的「KAN」是時間點預測用的 Fourier 基底＋卷積，不是特徵層間映射；輸入為 1-D 數值窗，非 ViT token。對 C 無實質先例價值，僅證明「KAN 風格基底在 TSAD 可行」且釋出程式碼並未使用標準 KAN 層 |

### P3. KAN 原論文（定位對照）

**核實狀態**：已核實存在（arXiv 2404.19756；arXiv 評註標 ICLR 2025）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Liu, Wang, Vaidya, Ruehle, Halverson, Soljačić, Hou, Tegmark. KAN: Kolmogorov–Arnold Networks. ICLR 2025；arXiv 2024-04-30 |
| — 核實 URL | https://arxiv.org/abs/2404.19756 ；https://github.com/KindXiaoming/pykan |
| — 核實深度 | 摘要與主要主張段全文讀取；訓練速度/限制：ICLR 版 proceedings 片段僅見搜尋摘要（MNIST 表、2^k 慢速）→ 該部分標「僅搜尋摘要」 |
| 2 Backbone | spline 邊上可學習一元函數的 KAN |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否 |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | 論文自述優勢在「小規模 AI+Science 任務」的準確度與可解釋性；承認訓練較慢（ICLR 版片段：wall time 約 2^k 倍、高維輸入下 grid 更新昂貴）。這是 C 的前提風險：未有證據顯示 KAN 對 768 維 ViT 特徵回歸有利 |

### P4. Efficient KAN（實作來源）

**核實狀態**：已核實存在（GitHub API 200，MIT，最後 push 2024-08-01）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Blealtan. efficient-kan（社群 PyTorch 重實作，非論文） |
| — 核實 URL | https://github.com/Blealtan/efficient-kan |
| — 核實深度 | README 全文（無論文、無同儕審查） |
| 2 Backbone | 純 PyTorch 的 KAN 層；把 B-spline 激活改寫成「基底展開後線性組合」以降低記憶體 |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否 |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | 定位：原版 pykan（KindXiaoming）的效能改寫；README 自述把稀疏化的 L1 正則改為權重 L1，且「需要更多實驗驗證」。若 C 使用它，需註明這是社群實作與其與原版的差異（含 standalone scale 選項） |

### P5. Fourier KAN（實作來源）

**核實狀態**：已核實存在（GitHub API 200，MIT，最後 push 2024-05-24）；FourierKAN-GCF 以 arXiv 摘要核實

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | GistNoesis. FourierKAN（PyTorch layer，README）；Xu et al. Enhancing Graph Collaborative Filtering with FourierKAN Feature Transformation（arXiv 2406.01034，評註 CIKM 2025 Short；初版標題為 FourierKAN-GCF） |
| — 核實 URL | https://github.com/GistNoesis/FourierKAN ；https://arxiv.org/abs/2406.01034 |
| — 核實深度 | README 全文；2406.01034 僅摘要（arXiv API） |
| 2 Backbone | 用 1-D Fourier 係數取代 spline 係數的 KAN 層（README）；FourierKAN-GCF：把 Fourier KAN 當 GCN 傳播層的特徵轉換模組 |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A（GCF 為推薦系統監督任務） |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否 |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | README 自述「Code runs … but is untested」、高頻項可能使訓練困難，並建議頻率正則；定位為 Linear+activation 的替代層。可作為 C 的 g 候選實作，但非 TSAD 先例；KAN-AD 的 Fourier 與此 repo 無引用關係（KAN-AD 全文未引用 FourierKAN/efficient-kan） |

### P6. KAN or MLP: A Fairer Comparison（2024）

**核實狀態**：已核實存在（arXiv 2407.16674 v2，Technical Report）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Yu, Yu, Wang. KAN or MLP: A Fairer Comparison. arXiv 2024-07-23（技術報告，未見同儕審查標記） |
| — 核實 URL | https://arxiv.org/abs/2407.16674 ；https://github.com/yu-rp/KANbeFair |
| — 核實深度 | 全文（摘要、Fig.1、ablation 與 continual learning 段） |
| 2 Backbone | KAN vs MLP，控制參數量或 FLOPs |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否 |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | 結論：同參數/FLOPs 下，除符號公式擬合外 MLP 通常優於 KAN（Fig.1 的 CV：KAN 77.88 vs MLP 85.88；ML：85.96 vs 86.16）；KAN 的優勢主要來自 B-spline 激活，把 B-spline 套到 MLP 同樣有效；class-incremental 設定下 KAN 遺忘更嚴重。對 C：預設應假設 KAN≤MLP，除非自行做等參數量對照 |

### P7. KAN vs MLP 2025–2026 實測（表格/臨床資料）

**核實狀態**：已核實存在（arXiv 2607.13413、2611.02856）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | (a) Toledo et al. Is the Statistical Advantage Worth the Cost? KANs vs MLPs for Structured Data Classification，MLMI 2026（評註），arXiv 2026-07-15；(b) Wodziński & Szczerbiak. KAN vs MLP: A Rigorous Statistical Benchmark on Clinical Tabular Data，arXiv 2026-11-02（預印本） |
| — 核實 URL | https://arxiv.org/abs/2607.13413 ；https://arxiv.org/abs/2611.02856 |
| — 核實深度 | arXiv 摘要＋關鍵段 grep（參數/時間/統計結論）；非全文逐段精讀 |
| 2 Backbone | KAN 變體（含 TabKAN、ReLUKAN）vs StandardMLP；表格分類（非高維視覺特徵） |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A（監督分類） |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否 |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | (a) 12 個資料集上 KAN 準確率統計上較佳，但 d=−0.46（中等效果量），參數約為 MLP 的 16 倍、訓練時間 >30 s；(b) 合併資料集上 KAN「無系統性優勢」（ROPE ±0.01），推論延遲 1.20–1.48×、參數 2.8–12.5×。兩者都不是高維嵌入回歸、也非 TSAD，僅提供「成本顯著較高、準確度優勢不穩定」的旁證（結果為各論文自述，未重現） |

### P8. KAN 效率/高維限制（PowerMLP、PointKAN、MJKAN）

**核實狀態**：已核實存在（arXiv 2412.13571［AAAI 2025］、2504.13593、2507.04690）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Qiu et al. PowerMLP: An Efficient Version of KAN. AAAI 2025（arXiv 評註）；Shi et al. KAN or MLP? Point Cloud Shows the Way Forward（arXiv 2025-04-18）；Joo et al. Bridging KAN and MLP: MJKAN（arXiv 2025-07-07） |
| — 核實 URL | https://arxiv.org/abs/2412.13571 ；https://arxiv.org/abs/2504.13593 ；https://arxiv.org/abs/2507.04690 |
| — 核實深度 | 摘要＋關鍵段 grep；非全文精讀 |
| 2 Backbone | KAN 與其高效變體 |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否 |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | PowerMLP 引用 KAN 作者語「通常比 MLP 慢約 10 倍」，其 non-iterative 變體訓練快約 40 倍；PointKAN 稱 KAN 在點雲上勝過 PointMLP（正面結果）但自述 KAN 參數量較大、grid/階數過大會過擬合，改用 Efficient-KAN 縮小；MJKAN 在 MNIST/CIFAR 上不優於 MLP（97.9→96.6；CIFAR-100 22.7→19.2）。結論：KAN 在視覺/高維任務上結果混雜，對 C 屬「需自證」而非「已知優勢」 |

### P9. KAN 用於 distillation / feature alignment / reconstruction（任何領域）

**核實狀態**：已核實存在（arXiv 2509.00560、2507.19524；2603.03486 僅摘要；KANGT 僅摘要）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | (a) Cui et al. Efficient Graph Knowledge Distillation from GNNs to KANs via Self-Attention Dynamic Sampling（SA-DSD），arXiv 2025-08-30；(b) Lomoio, Veltri, Guzzi. KAN Autoencoder in Medicine，arXiv 2025-07-19；(c) Alikhani. DKD-KAN，arXiv 2026-03-03；(d) KANGT: Synergistic KAN and Fidelity-Gated Transformer for Hyperspectral Anomaly Detection，Remote Sensing 2025，doi 10.3390/rs17243981 |
| — 核實 URL | https://arxiv.org/abs/2509.00560 ；https://arxiv.org/abs/2507.19524 ；https://arxiv.org/abs/2603.03486 ；https://doi.org/10.3390/rs17243981 |
| — 核實深度 | (a)(b) 摘要＋關鍵段；(c) 僅 arXiv 摘要（PDF 文字抽取失敗）；(d) 僅 CrossRef 摘要（全文無法取得） |
| 2 Backbone | (a) Fourier KAN（FR-KAN+）當 GNN→學生蒸餾的 student；(b) KAN 版線性/卷積/變分 AE，含重構與異常偵測任務；(c) KAN 當 teacher、MLP 當 student，入侵偵測；(d) KAN-MLP 取代 Transformer FFN 的重構式高光譜異常偵測 |
| 3 Frozen / Fine-tuned | (a) teacher GNN 為預訓練；其餘未明示 |
| 4 異常標籤／輔助異常資料 | (a) 節點分類監督；(c) 監督偵測攻擊；(b)(d) 未明示 |
| 5 Normal-only 訓練 | (b)(d) 重構式，是否僅正常資料訓練：未明示；(a)(c) 否 |
| 6 使用的 layer | (a) 以輸出/預測一致性蒸餾；層間特徵映射：未明示 |
| 7 跨層轉換（一層→另一層） | (a) teacher→student 蒸餾含特徵/預測對齊（跨模型，非同一 backbone 的層間）；其餘無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | (d) 以重構殘差為分數（輸入空間，非層殘差） |
| 10 應用於時序異常偵測 | (b) 心音訊號 AE 異常偵測（AbnormalHeartbeat）；(c) WADI/SWaT 入侵偵測（監督）；(a)(d) 否 |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 未找到「以 KAN 做同一凍結 backbone 的跨層特徵映射 / 殘差異常偵測」的論文。(b) 結論：MLP 類 AE（含 KAN 版）在醫療訊號上表現差，卷積 AE 較佳，作者並稱 KAN 層前向最多比 MLP 層慢約 10 倍；(a) 是 KAN 作為特徵對齊「學生」的唯一直接例，但是監督式圖蒸餾 |

### P10. Closed-form Continuous-time Neural Networks（CfC，Nature MI 2022）

**核實狀態**：已核實存在（Nature MI 4:992–1003，DOI 10.1038/s42256-022-00556-7；arXiv 2106.13898）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Hasani, Lechner, Amini, Liebenwein, Ray, Tschaikowski, Teschl, Rus. Closed-form continuous-time neural networks. Nature Machine Intelligence 4, 992–1003 (2022)；arXiv v2 2022-03-02 |
| — 核實 URL | https://doi.org/10.1038/s42256-022-00556-7 ；https://arxiv.org/abs/2106.13898 ；https://github.com/raminmh/CfC ；https://github.com/mlech26l/ncps |
| — 核實深度 | 期刊版：fetch 取得 PDF 並核對摘要（正文未逐段讀）；實驗細節（Table 4–6、結論段）取自 arXiv v2 全文——期刊版數字可能與 v2 不同，未逐表比對 |
| 2 Backbone | 由 LTC 的封閉形式近似導出的 RNN cell（顯式時間項 t 的 time-gate） |
| 3 Frozen / Fine-tuned | N/A（通用序列模型） |
| 4 異常標籤／輔助異常資料 | N/A |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否（分類/預測；無 TSAD 實驗） |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | 主張的優勢條件：(1) 比 ODE-based 網路快 1–5 個數量級（免數值解算器）；(2) 不規則取樣與長依賴、物理動態。固定（等距）取樣下：Bit-stream XOR 等距編碼多種 RNN（Augmented LSTM、CT-GRU、GRU-D、Bi-RNN…）與所有 CfC 變體皆 100%，無差異；事件式（不規則）編碼 CfC 99.42% vs GRU-D 97.90%。IMDB（規則序列，Table 6）純 CfC 85.9 低於 LSTM 87.3、GRU 86.2；CfC-noGate 87.5、CfC-mmRNN 88.3 才略高，LTC 僅 61.8。對 D：沒有證據顯示 CfC 在 15 步等距 patch 序列上優於 GRU/1D-CNN；其理由主要是速度與不規則取樣，而 patch-column 序列為等距 |

### P11. Liquid Time-Constant Networks（LTC，AAAI 2021）

**核實狀態**：已核實存在（arXiv 2006.04439，評註 AAAI-21）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Hasani, Lechner, Amini, Rus, Grosu. Liquid Time-constant Networks. AAAI 2021；arXiv 2020-06-08 |
| — 核實 URL | https://arxiv.org/abs/2006.04439 |
| — 核實深度 | 全文：摘要、§1、Table 1–2（複雜度/計算深度）；§6 實驗表僅 grep，未逐表核對 |
| 2 Backbone | 以非線性互連門調制的一階線性動態系統（需 ODE solver） |
| 3 Frozen / Fine-tuned | N/A |
| 4 異常標籤／輔助異常資料 | N/A |
| 5 Normal-only 訓練 | N/A |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | N/A |
| 8 學習正常層間關係 | N/A |
| 9 直接建模 layer residual | N/A |
| 10 應用於時序異常偵測 | 否（11 個時序預測實驗） |
| 11 短時／局部異常改善 | N/A |
| 12 與候選 A/B/C/D 最實質差異 | 主張：穩定有界動態、較高表達力（trajectory length）、「十一個時序預測實驗中多數情形表現較佳」；需數值解算器（後續 CfC 才去除）。對 D：LTC 的實證主張針對預測任務，且需 ODE solver；無 TSAD、無固定取樣下對 GRU/LSTM 的決定性證據（§6 逐表未核） |

### P12. CfC/LNN 用於 TSAD（2024–2026）：GNSS 欺騙偵測的 liquid encoder

**核實狀態**：已核實存在（arXiv 2608.11790）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Sabir, Pang, Ashraf. High-Order Liquid Evidence Encoding for Gradual GNSS Spoofing Detection in Autonomous Driving. arXiv 2026-08-12（預印本） |
| — 核實 URL | https://arxiv.org/abs/2608.11790 |
| — 核實深度 | 全文：摘要、方法概述、Table II/IV/V 與結果段；液態 cell 的具體型號（LTC/CfC）未能從文字確認→未明示 |
| 2 Backbone | 三條證據流（殘差水準、一階、二階差分）各接「adaptive liquid encoder」，階層耦合；固定長度因果視窗 |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 是：監督式（視窗端點 spoofing 標籤） |
| 5 Normal-only 訓練 | 否 |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 輸入為物理引導的 GNSS–運動不一致殘差，非網路層殘差 |
| 10 應用於時序異常偵測 | 是（GNSS spoofing 的二元偵測，監督） |
| 11 短時／局部異常改善 | Dataset 3 有兩段 normal→attack 轉換，偵測延遲 3–4 步（作者自述僅為案例） |
| 12 與候選 A/B/C/D 最實質差異 | 固定取樣的對照：Dataset 1 F1 0.9535 vs LSTM 0.9415、GRU 0.9401、TCN 0.9478、Transformer 0.9437；Dataset 3 0.9777 vs 0.9692/0.9727/0.9731/0.9391；encoder 替換實驗 LSTM 0.9390、GRU 0.9372 vs liquid 0.9535。差距約 0.5–1.5 F1 點，種子數/變異未明示。這是「視窗內時間演化」用 liquid encoder 的 TSAD 例，但是監督式、物理殘差輸入，與 D（凍結 ViT token、正常-only）不同。這是本次唯一找到的 2024–2026 TSAD 中 LNN 對 GRU/LSTM 的固定取樣對照，證據薄 |

### P13. CfC/LNN 於生理訊號異常偵測（2023–2024 medRxiv）

**核實狀態**：已核實存在（medRxiv 2023.12.15.23299990；2024.06.04.24308428）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | (a) S4D-CfC：Cardiac abnormality detection with a tiny diagonal state space model based on sequential liquid neural processing units，medRxiv 2023-12；(b) Abnormality Detection in Time-Series Bio-Signals using KAN-Based Models for Resource-Constrained Devices，medRxiv 2024-06-04 |
| — 核實 URL | https://doi.org/10.1101/2023.12.15.23299990 ；https://doi.org/10.1101/2024.06.04.24308428 |
| — 核實深度 | 僅摘要（fetch 取回 PDF 但只核對摘要） |
| 2 Backbone | (a) S4D 與 CfC 結合；(b) KAN / CKAN（Conv2dLSTM+KAN）對比 MLP 與 Neural Circuit Policies |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 是：監督式 ECG 異常分類 |
| 5 Normal-only 訓練 | 否 |
| 6 使用的 layer | N/A |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否 |
| 10 應用於時序異常偵測 | 分類式（有標籤）的心電異常偵測，非 unsupervised TSAD |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 僅證明 CfC/KAN 可用於小型生理訊號監督分類（tinyML）。與 D/C 的設定（無異常標籤、凍結視覺特徵）無對應 |

### P14. Conditional normality / contextual：TimeRCD（ICML 2026）

**核實狀態**：已核實存在（PMLR v306 lan26b：頁面可讀，pp.62494–62529；arXiv 2509.21190）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Lan, Le, Li, He, Wang, Liu, Zhang. Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy. ICML 2026, PMLR 306；arXiv 2025-09-25 |
| — 核實 URL | https://proceedings.mlr.press/v306/lan26b.html ；https://arxiv.org/abs/2509.21190 |
| — 核實深度 | 全文（摘要、聯合損失、合成資料、Fig.5–7、附錄 G） |
| 2 Backbone | 標準 Transformer encoder，patch size 16，從頭預訓練於合成資料；推論時丟棄 reconstruction head |
| 3 Frozen / Fine-tuned | 否（預訓練後 zero-shot 使用） |
| 4 異常標籤／輔助異常資料 | 是：合成語料帶 token-level、context-dependent 異常標籤；損失 L=λ‖M⊙(X_rec−X)‖²+BCE(σ(X_ano),y) |
| 5 Normal-only 訓練 | 否 |
| 6 使用的 layer | 未涉及層間映射 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否（學的是 query patch 與周圍 context 的差異） |
| 9 直接建模 layer residual | 否 |
| 10 應用於時序異常偵測 | 是（zero-shot，單/多變量） |
| 11 短時／局部異常改善 | Fig.6：點異常上「與頂尖 zero-shot 模型相當」，改善集中在 contextual 異常（Standard-F1 0.827）→ 非短異常增益 |
| 12 與候選 A/B/C/D 最實質差異 | D：同屬「patch 與其 context 的關係」建模，但在原始數值 patch、有標籤合成預訓練、Transformer；使用 masked reconstruction 當輔助 loss（鷹架），推論不用重構。不是凍結視覺特徵上的 normal-only 預測。A/B/C：無關 |

### P15. Conditional normality：PaAno（ICLR 2026）

**核實狀態**：已核實存在（arXiv 2602.01359，評註 ICLR 2026；ICLR 海報頁與 proceedings PDF 由搜尋結果確認，proceedings 網域被擋未直接開）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Park, Kang. PaAno: Patch-Based Representation Learning for Time-Series Anomaly Detection. ICLR 2026；arXiv 2026-02-01 |
| — 核實 URL | https://arxiv.org/abs/2602.01359 ；https://github.com/jinnnju/PaAno |
| — 核實深度 | 全文（§1–3、Table 2/3）；官方 repo 僅 README 級確認 |
| 2 Backbone | 輕量 1D-CNN patch encoder＋projection head＋classification head；從頭訓練（0.3M 參數） |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 否（semi-supervised：訓練集假設全為正常；標籤僅評估） |
| 5 Normal-only 訓練 | 是 |
| 6 使用的 layer | 無層間設計；以 triplet loss＋「兩 patch 是否連續」的 pretext loss 學 patch embedding |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否；pretext 學的是相鄰 patch 的時間連續性（時間關係，非層間） |
| 9 直接建模 layer residual | 否；分數為測試 patch embedding 對訓練正常 memory bank（core patches）的最近距離 |
| 10 應用於時序異常偵測 | 是（TSB-AD-U/M） |
| 11 短時／局部異常改善 | 論文動機為局部性 inductive bias 利於點/情境異常；Table 2（TSB-AD-U）VUS-PR 0.53 對 KAN-AD 0.40、DADA 0.31；未按異常長度分層 |
| 12 與候選 A/B/C/D 最實質差異 | D：最接近的「正常-only＋patch 級時間關係＋memory 最近距離」例，但在原始值 patch、1D-CNN 且自訓 encoder；與 OEWK 的 memory-kNN 評分同族。對 D 的「1D-CNN 版」構成實質先例（時間連續性 pretext），但不在凍結 ViT token 上 |

### P16. Conditional normality：Anlu（arXiv 2610.06180）

**核實狀態**：已核實存在（arXiv 2610.06180，2026-10-05；PDF 標示 Preprint；cs.LG 列表曾見 ICML 2026 字樣但屬列表頁混雜，不採用）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Lan, Gao, Lu, An, Wang, Pan, He, Zhang. Anlu: Enabling In-Context Time Series Anomaly Detection in Foundation Models via Counterfactual Supervision. arXiv 2026-10-05（預印本；正式場域未明示） |
| — 核實 URL | https://arxiv.org/abs/2610.06180 |
| — 核實深度 | 全文（摘要、§1、§2 片段）；方法細節與消融僅 grep |
| 2 Backbone | 凍結的 TSFM（為異常偵測預訓練）＋reference memory resampler＋零初始化 gated adapters（在 query encoder 四個深度讀取記憶） |
| 3 Frozen / Fine-tuned | 主體凍結；resampler 與 adapters 可訓練 |
| 4 異常標籤／輔助異常資料 | 是：counterfactual supervision（同一 query 配兩個 reference、各自標註） |
| 5 Normal-only 訓練 | 否（reference 是正常紀錄，但訓練需標籤） |
| 6 使用的 layer | adapters 位於四個深度，讀「參考記憶」，非層到層映射 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否 |
| 10 應用於時序異常偵測 | 是（TSB-AD-U 350 序列：VUS-PR 0.542→0.607；零參考降為 0.499） |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 提供「條件於參考的正常性」定義（reference-conditioned detection），與 A 的「以 Final 條件化 B6」只在概念上同屬 conditional normality；實作為有標籤的 TSFM adapter，非 normal-only 的特徵殘差 |

### P17. Masked temporal feature modeling：DADA（ICLR 2025）

**核實狀態**：已核實存在（arXiv 2405.15273，評註 ICLR 2025；ICLR proceedings 搜尋結果出現，未直接開）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Shentu, Li, Zhao, Shu, Rao, Pan, Yang, Guo. Towards a General Time Series Anomaly Detector with Adaptive Bottlenecks and Dual Adversarial Decoders. ICLR 2025；arXiv 2024-05-24 |
| — 核實 URL | https://arxiv.org/abs/2405.15273 |
| — 核實深度 | 全文（§3.2 complementary mask modeling、訓練資料、分數定義） |
| 2 Backbone | Transformer encoder＋自適應 bottleneck＋雙對抗 decoder；從頭預訓練於多領域資料 |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 預訓練同時用「正常序列」與「含注入異常（有標籤）的序列」；論文稱不必然需要人工標籤，但訓練用到注入異常 |
| 5 Normal-only 訓練 | 否 |
| 6 使用的 layer | 無層間映射 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否（學的是被遮 patch 由未遮 patch 重構的時間依賴） |
| 9 直接建模 layer residual | 否；分數為多組互補遮罩重構值的變異（variance） |
| 10 應用於時序異常偵測 | 是 |
| 11 短時／局部異常改善 | 未明示；PaAno Table 2 中 DADA VUS-PR 0.31（TSB-AD-U，第三方報告） |
| 12 與候選 A/B/C/D 最實質差異 | D：masked patch 重構是 TSAD 已知範式（互補遮罩 patch embedding），所以「單窗內 masked prediction」本身不新；差異在 DADA 於原始值 patch 並用注入異常訓練，D 為凍結 ViT 列特徵上的 normal-only 預測 |

### P18. Masked temporal feature modeling：TFMAE（ICDE 2024）

**核實狀態**：已核實存在（IEEE DOI 10.1109/ICDE60146.2024.00099；官方 GitHub LMissher/TFMAE）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Fang, Xie, Zhao, Chen, Gao, Zheng. Temporal-Frequency Masked Autoencoders for Time Series Anomaly Detection. ICDE 2024, pp.1228–1241 |
| — 核實 URL | https://doi.org/10.1109/ICDE60146.2024.00099 ；https://github.com/LMissher/TFMAE |
| — 核實深度 | 僅摘要（fetch 取得出版社摘要，全文無 OA）＋GitHub README；未讀程式碼 |
| 2 Backbone | 兩個 Transformer autoencoder（窗口式時間遮罩＋振幅式頻率遮罩），對比目標＋對抗訓練 |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 未明示（摘要稱針對「缺乏標註」的重構式方法） |
| 5 Normal-only 訓練 | 未明示 |
| 6 使用的 layer | 未明示 |
| 7 跨層轉換（一層→另一層） | 未明示 |
| 8 學習正常層間關係 | 未明示 |
| 9 直接建模 layer residual | 未明示（摘要稱以對比準則放大異常） |
| 10 應用於時序異常偵測 | 是（七資料集） |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | D：另一個 masked TSAD 例（2024），僅摘要層級；不可據此推斷方法細節 |

### P19. Masked temporal feature modeling：TimeRadar（arXiv 2602.19068）

**核實狀態**：已核實存在（arXiv 2602.19068，2026-02-22；場域未明示）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | He, Qiao, Chen, Yi, Pang. TimeRadar: A Domain-Rotatable Foundation Model for Time Series Anomaly Detection. arXiv 2026-02-22 |
| — 核實 URL | https://arxiv.org/abs/2602.19068 |
| — 核實深度 | 摘要＋§3 方法概述與資料段；損失細節僅 grep |
| 2 Backbone | 分數階時頻域上 patch＋互補遮罩 → fractionally modulated encoder → reconstruction head；CDL 模組建模 patch 相對其 context patch 的偏離 |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 預訓練用 DADA 釋出的「注入異常」版 Monash 資料（含標籤） |
| 5 Normal-only 訓練 | 否 |
| 6 使用的 layer | 無 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否（重構損失＋margin 型 deviation loss） |
| 10 應用於時序異常偵測 | 是（八個基準） |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | D：互補遮罩 patch 重構＋「patch 對 context 的偏離」，但在分數階域、有標籤預訓練；不是 normal-only，也非凍結視覺 token |

### P20. Masked temporal modeling＋frozen encoder：LEARN-TS（arXiv 2609.38789）

**核實狀態**：已核實存在（arXiv 2609.38789，2026-09-30；場域未明示）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Koo, Yun, Koo, Baek. LEARN-TS: LLM-Enhanced Alignment and Reconstruction with Normality Guidance for Multivariate Time-Series Anomaly Detection. arXiv 2026-09-30 |
| — 核實 URL | https://arxiv.org/abs/2609.38789 |
| — 核實深度 | 摘要＋§1–2、§3.4 片段（損失與評分） |
| 2 Backbone | 凍結語言模型產生兩組語意表示；channel-shared patch-masked reconstruction；固定「正常性提示」作 shared normality reference |
| 3 Frozen / Fine-tuned | 語言模型凍結；重構網路可訓練 |
| 4 異常標籤／輔助異常資料 | 未見使用（驗證用「正常驗證分數分布」做校準） |
| 5 Normal-only 訓練 | 是（§3.4：訓練視窗代表正常運作） |
| 6 使用的 layer | 無層間映射 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否；分數＝校準後重構證據 ×（正常性差異作條件調制） |
| 10 應用於時序異常偵測 | 是（多變量） |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | D：normal-only masked patch 重構＋凍結預訓練編碼器的特徵（語言模型，非視覺 ViT）；與 D 相近但輸入為數值＋文字語意。顯示「凍結預訓練模型＋masked 時間重構」在 TSAD 已有實作 |

### P21. ViT4TS / VLM4TS（AAAI 2026）

**核實狀態**：已核實存在（arXiv 2506.06836，評註 AAAI 2026 Oral；AAAI proceedings 頁未能直接開）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | He, Alnegheimish, Reimherr. Harnessing Vision-Language Models for Time Series Anomaly Detection. AAAI 2026；arXiv 2025-06-07 |
| — 核實 URL | https://arxiv.org/abs/2506.06836 ；https://github.com/ZLHe0/VLM4TS |
| — 核實深度 | 全文（§3.1 ViT4TS、Table 3/Fig.4 消融）；官方 clip_vision.py（HEAD）讀取 |
| 2 Backbone | 預訓練 CLIP 視覺編碼器（預設 ViT-B/16，open_clip openai 權重），折線圖 L_w×L_w 畫布，每時間點一像素欄 |
| 3 Frozen / Fine-tuned | 是（無訓練；VLM 階段為 API 推論） |
| 4 異常標籤／輔助異常資料 | 否 |
| 5 Normal-only 訓練 | 否：論文明言「無 ground-truth 正常參考」，以同一序列內其他視窗的 patch 做 median-reference cross-patch 比較（transductive、免訓練） |
| 6 使用的 layer | 論文寫「penultimate patch-level feature map」；官方碼呼叫 model.encode_image(image)（output_tokens=True）取 patch tokens，無 hidden-state hook（token 精確位置依 open_clip 預設路徑，前期稽核判定為最後 block 之後——本次僅確認無 hook，未重新追 open_clip 原始碼）；多尺度為 patch 池化 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否；分數為 min(1−cos) 對 median 參考 |
| 10 應用於時序異常偵測 | 是 |
| 11 短時／局部異常改善 | 有間接證據：換成較粗 patch 格（ViT-B/32）使 F1-max 在 NAB −14.89%、Yahoo −8.99%，說明細 patch 對局部化重要；非本論文的「改善」而是敏感度 |
| 12 與候選 A/B/C/D 最實質差異 | 候選共同底座。單一層、無任何跨層映射、無 patch-column 的時序模型（只做跨視窗 patch 比較）；階段二 VLM 以較大時間尺度全域圖驗證，不是在同一 CLIP 特徵上建模。A/B/C/D 皆非其內容 |

### P22. VETime（arXiv 2602.16681）

**核實狀態**：已核實存在（arXiv 2602.16681，2026-02-18；本次未能確認任何正式場域）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Yang, Lan, Gao, Lu, An, He, Wang, Liu, Zhang. VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection. arXiv 2026-02-18（預印本） |
| — 核實 URL | https://arxiv.org/abs/2602.16681 ；https://github.com/yyyangcoder/VETime |
| — 核實深度 | 全文（§3.2 PTA、§3.3 AWCL、附錄實作設定）；repo 僅由前期審查提及，本次未開 |
| 2 Backbone | 凍結 MAE ViT-Base 視覺編碼器（Traceable Image Conversion 的折疊多通道影像）＋預訓練 Transformer 時序編碼器（TimeRCD 系）＋融合模組 |
| 3 Frozen / Fine-tuned | 視覺編碼器凍結；PTA 模組（含自注意力）、融合、對比模組可訓練；附錄稱 LoRA 加在「可訓練線性層」，但文字未明確是哪個編碼器 → 未明示 |
| 4 異常標籤／輔助異常資料 | 是：於合成資料預訓練，AWCL 用 patch 級標籤建構異常 context window |
| 5 Normal-only 訓練 | 否 |
| 6 使用的 layer | 取凍結視覺編碼器輸出特徵 F_V0；未見跨層設計（具體取第幾層：未明示） |
| 7 跨層轉換（一層→另一層） | 有但非層間：把視覺 token 反折疊回時間軸（interpolate＋平均）後再接 learnable PE＋self-attention「建模 patch 內/間相依」 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否 |
| 10 應用於時序異常偵測 | 是（zero-shot） |
| 11 短時／局部異常改善 | 摘要主張「更佳的定位精度」；是否對短異常單獨量化：本次未核（未明示） |
| 12 與候選 A/B/C/D 最實質差異 | D 最接近的「凍結視覺編碼器 token 上再接時間依賴模型」：PTA 對凍結 MAE token 做 self-attention。差異：有標籤合成預訓練、融合 1D 分支、監督式；非 normal-only、非 masked feature prediction、非 CLIP 折線圖。對 D 構成「等效架構位置」的先例，但訓練目標不同 |

### P23. ITF-TAD（arXiv 2408.14756）

**核實狀態**：已核實存在（arXiv 2408.14756，2024-08-27）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Namura, Ichikawa. Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models. arXiv 2024-08-27（預印本） |
| — 核實 URL | https://arxiv.org/abs/2408.14756 |
| — 核實深度 | 全文（§3 影像化、PatchCore 設定、評分段） |
| 2 Backbone | ImageNet 預訓練 WideResNet-50-2（Anomalib 的 PatchCore）；時序經 CWT scalogram 壓縮（PCA/隨機映射）成影像，不是折線圖 |
| 3 Frozen / Fine-tuned | 是（無網路訓練；memory coreset 取自訓練資料） |
| 4 異常標籤／輔助異常資料 | 否 |
| 5 Normal-only 訓練 | 是（PatchCore 以訓練資料建 coreset；文中稱 semi-supervised） |
| 6 使用的 layer | PatchCore 聚合中間層特徵（原文：aggregating the intermediate layers）；具體層未於本次逐項核 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否；分數為到 coreset 最近點距離，頻率軸取 max，重疊影像取最大分數 |
| 10 應用於時序異常偵測 | 是（5 個基準） |
| 11 短時／局部異常改善 | 論文指出可達時間解析度受限於分類器輸入影像解析度（n≤256）；未報告短異常專項增益 |
| 12 與候選 A/B/C/D 最實質差異 | 與 OEWK 同族（凍結影像模型＋正常 memory kNN）但是 CNN＋CWT，無 ViT 層間設計、無時序模型。對 A–D 無實質重疊；前期稽核對它的描述正確但漏寫「CWT 而非折線圖」 |

### P24. 凍結模型中間層＋正常 memory：TimeRep（arXiv 2509.12650）

**核實狀態**：已核實存在（arXiv 2509.12650，2025-09-16；場域未明示）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Han, Lee. Leveraging Intermediate Representations of Time Series Foundation Models for Anomaly Detection. arXiv 2025-09-16（預印本） |
| — 核實 URL | https://arxiv.org/abs/2509.12650 |
| — 核實深度 | 摘要＋方法/實驗關鍵段（Table 1、Fig.3、memory 更新）；非逐節精讀 |
| 2 Backbone | MOMENT-Large（24 層 encoder-only TSFM） |
| 3 Frozen / Fine-tuned | 是（推論時 freeze，只更新 memory bank） |
| 4 異常標籤／輔助異常資料 | 訓練集為無標籤正常資料；層/位置選擇所依資料：論文以 UCR Top-1 accuracy 逐層比較（Fig.3 峰值 70.8%）→ 層選擇是否獨立於測試標籤：未明示 |
| 5 Normal-only 訓練 | 是（由訓練正常資料建 core-set reference） |
| 6 使用的 layer | 取單一中間層（Fig.3 標記約第 16 層最佳）＋patch-token 位置（last/center）；Table 1：last 72.8、center 77.6 Top-1 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否 |
| 9 直接建模 layer residual | 否；分數為到 memory 的距離 |
| 10 應用於時序異常偵測 | 是（UCR 等） |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | A/B：同為「凍結 TSFM＋中間層＋正常 memory 距離」的 TS 側先例，但單層、無層間映射/殘差；顯示「中間層優於最終層」在 TS 已有證據（支持而非涵蓋 A 的動機）。D：無 |

### P25. 【A 最強先例】Learning to Be a Transformer to Pinpoint Anomalies（L2BT，IEEE Access 2025）

**核實狀態**：已核實存在（arXiv 2407.04092；DOI 10.1109/ACCESS.2025.3582900）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Costanzino, Zama Ramirez, Lisanti, Di Stefano. Learning to Be a Transformer to Pinpoint Anomalies. IEEE Access 2025（received 2025-05-08）；arXiv 2024-07-04 |
| — 核實 URL | https://arxiv.org/abs/2407.04092 ；https://doi.org/10.1109/ACCESS.2025.3582900 |
| — 核實深度 | 全文（§III 方法、Eq.2 損失、預設層 j=8、k=12、Table 6/8 消融） |
| 2 Backbone | 凍結 DINOv2 ViT（特徵維 768）；兩個三層 MLP（Forward Student S_F：淺→深；Backward Student S_B：深→淺），逐 patch 獨立、跨 patch 共用 |
| 3 Frozen / Fine-tuned | backbone 凍結；MLP 學生可訓練 |
| 4 異常標籤／輔助異常資料 | 否 |
| 5 Normal-only 訓練 | 是（僅名義樣本） |
| 6 使用的 layer | 預設 j=8（淺）、k=12（深）；backbone 總層數論文未明示於我檢視的段落——k=12 是否等於最後一層屬推論（768 維對應 ViT-B，12 block） |
| 7 跨層轉換（一層→另一層） | 是：S_F: f_j→f_k；S_B: f_k→f_j（深→淺即 A 的方向） |
| 8 學習正常層間關係 | 是（在正常影像上學層間 patch 映射，視為不易泛化到異常的 pretext） |
| 9 直接建模 layer residual | 是：預測特徵與真實特徵間的 cosine（亦測 ℓ2）距離形成兩張層別異常圖後融合 |
| 10 應用於時序異常偵測 | 否（工業影像 MVTec/VisA） |
| 11 短時／局部異常改善 | 是（影像）：主打高解析度下的微小缺陷定位，並提出對缺陷尺寸穩健性的新指標；與 TS 短異常無直接對應 |
| 12 與候選 A/B/C/D 最實質差異 | A：機制近乎同構（凍結 ViT、正常-only、深→淺逐 patch 映射、以預測殘差作分數）。差異僅：(i) 映射器為 MLP 而非 Ridge/線性（A 本就含 MLP 選項）；(ii) 分數用殘差大小（cos/ℓ2）而非「殘差 memory 的 kNN」；(iii) 影像而非折線圖 TS。B：線性 g 為其特例。C：它正好是「g=MLP」的對照基線。D：無 |

### P26. 【A 最強先例】Fault-Guided Cross-Layer Prediction / FATE（arXiv 2611.08140）

**核實狀態**：已核實存在（arXiv 2611.08140，2026-11-05；abs 頁標題為 Fault-Guided Cross-Layer Prediction for Unsupervised Anomaly Detection，較新版 PDF/API 標題為 FATE: Fault-Aware Transfer Error…；預印本）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Wang, Tao. FATE: Fault-Aware Transfer Error for Unsupervised Anomaly Detection（v1 標題 Fault-Guided Cross-Layer Prediction for Unsupervised Anomaly Detection）. arXiv 2026-11-05（預印本） |
| — 核實 URL | https://arxiv.org/abs/2611.08140 |
| — 核實深度 | 全文（§3.1 管線、Eq.1–2 預測器與損失、Table 1、Fig.1） |
| 2 Backbone | 凍結 DINOv2 ViT-L/14（含 registers）；亦測 ViT-B、RADIO-B；八個三層 MLP 預測器（隱藏 512，含可學習來源捷徑 α·f_s） |
| 3 Frozen / Fine-tuned | backbone 凍結；只訓練預測器 |
| 4 異常標籤／輔助異常資料 | 否（異常遮罩僅用於評估/診斷；校準只用正常訓練影像） |
| 5 Normal-only 訓練 | 是（單類別正常影像） |
| 6 使用的 layer | 取 block {1,7,14,21,22,23}；來源：1 與 21/22/23；目標：7 與 14；層位由相鄰層 cosine 的「fault line」規則決定（無標籤） |
| 7 跨層轉換（一層→另一層） | 是：forward 1→{7,14}、backward 21/22/23→{7,14}（深→淺即 A 的方向） |
| 8 學習正常層間關係 | 是 |
| 9 直接建模 layer residual | 是：1−cos(ĝ_{s→t}(f_s), f_t)；損失 (1−cos)+0.3·‖·‖² 並只取最難 5% token；八張殘差圖平均＋前景先驗 |
| 10 應用於時序異常偵測 | 否（MVTec/VisA/Real-IAD） |
| 11 短時／局部異常改善 | 是（影像）：深層丟失局部細節，故 deep→sensitive 預測殘差突顯局部缺陷（pixel AUROC/AUPRO 於三資料集） |
| 12 與候選 A/B/C/D 最實質差異 | A：同構度最高（deep→shallow、凍結 ViT、正常-only、殘差圖）。差異：預測器為 MLP（含 shortcut）、分數為殘差大小而非殘差 memory kNN、層選依 fault-line 規則而非固定 Final→B6、影像域。B：其 shortcut α·f_s 近似 B 的「shared 部分」。C/D：無。前期審查對它的描述（八個有向預測器、hardest-5%）經核對屬實 |

### P27. B 的 shared/private 先例（弱）：DisenMamba（KDD 2026）

**核實狀態**：已核實存在（arXiv 2607.22829，評註 Accepted by KDD 2026）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Lian, Cao, Zhong, Zhou. Disentangling Multi-View Scanning in Mamba for Network Traffic Anomaly Detection. KDD 2026；arXiv 2026-07-24 |
| — 核實 URL | https://arxiv.org/abs/2607.22829 |
| — 核實深度 | 摘要＋§3.3 訓練與評分段；非全文逐節精讀 |
| 2 Backbone | 多視角（scanning branch）Mamba；分離 view-invariant（shared）與 view-specific（private）分支，加 cross-covariance 去相關正則；從頭訓練 |
| 3 Frozen / Fine-tuned | 否 |
| 4 異常標籤／輔助異常資料 | 否（zero-positive 訓練） |
| 5 Normal-only 訓練 | 是 |
| 6 使用的 layer | 分支為「掃描視角」，非網路深度 |
| 7 跨層轉換（一層→另一層） | 無 |
| 8 學習正常層間關係 | 否（視角間 shared/private 分離） |
| 9 直接建模 layer residual | 否；分數為輸入與重構的 cosine 相異度 |
| 10 應用於時序異常偵測 | 網路流量異常偵測（序列） |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | B：證明「shared/private＋去相關正則＋normal-only 重構」在序列異常偵測已有先例，但分離對象是多視角分支，不是同一 backbone 的淺/深層；private = U − W·V（線性回歸殘差）在代數上就是 A 的線性情形 |

### P28. KambaAD（KAN+Mamba 的 TSAD，OpenReview）

**核實狀態**：僅搜尋摘要，未能第一手核實（不得據此推斷方法細節）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Chen, Guo, Yu, Cao, Zhang. KambaAD: Enhancing State Space Models with Kolmogorov–Arnold for time series Anomaly Detection（OpenReview XmnTfSX5Az；場域未明示） |
| — 核實 URL | https://openreview.net/forum?id=XmnTfSX5Az |
| — 核實深度 | 僅搜尋摘要 |
| 2 Backbone | 未明示 |
| 3 Frozen / Fine-tuned | 未明示 |
| 4 異常標籤／輔助異常資料 | 未明示 |
| 5 Normal-only 訓練 | 未明示 |
| 6 使用的 layer | 未明示 |
| 7 跨層轉換（一層→另一層） | 未明示 |
| 8 學習正常層間關係 | 未明示 |
| 9 直接建模 layer residual | 未明示 |
| 10 應用於時序異常偵測 | 未明示 |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 頁面被瀏覽器驗證擋下，僅有搜尋摘要：encoder 結合 KAN、attention 與 Mamba，patch 式 reconstructor。不能引用其細節 |

### P29. Liquid NN 影片異常偵測（Amrita）

**核實狀態**：僅搜尋摘要，未能第一手核實（不得據此推斷方法細節）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | Video Anomaly Detection Using Liquid Neural Networks（Amrita Vishwa Vidyapeetham 出版頁） |
| — 核實 URL | https://www.amrita.edu/publication/video-anomaly-detection-using-liquid-neural-networks/ |
| — 核實深度 | 僅搜尋摘要 |
| 2 Backbone | 未明示 |
| 3 Frozen / Fine-tuned | 未明示 |
| 4 異常標籤／輔助異常資料 | 未明示 |
| 5 Normal-only 訓練 | 未明示 |
| 6 使用的 layer | 未明示 |
| 7 跨層轉換（一層→另一層） | 未明示 |
| 8 學習正常層間關係 | 未明示 |
| 9 直接建模 layer residual | 未明示 |
| 10 應用於時序異常偵測 | 未明示 |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 僅搜尋摘要：CfC＋MIL 於 I3D 特徵，弱監督分類；未第一手開啟 |

### P30. MAET（masked AE，LSTM，J Sign Process Syst 2025）

**核實狀態**：僅搜尋摘要，未能第一手核實（不得據此推斷方法細節）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | MAET: A Generalizable Masked Autoencoding Framework for Anomaly Detection in Time-Series Data，J Sign Process Syst 97, 281–291 (2025) |
| — 核實 URL | https://link.springer.com/article/10.1007/s11265-025-01968-5 |
| — 核實深度 | 僅搜尋摘要 |
| 2 Backbone | 未明示 |
| 3 Frozen / Fine-tuned | 未明示 |
| 4 異常標籤／輔助異常資料 | 未明示 |
| 5 Normal-only 訓練 | 未明示 |
| 6 使用的 layer | 未明示 |
| 7 跨層轉換（一層→另一層） | 未明示 |
| 8 學習正常層間關係 | 未明示 |
| 9 直接建模 layer residual | 未明示 |
| 10 應用於時序異常偵測 | 未明示 |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 僅搜尋摘要：LSTM 為基礎的隨機遮罩 AE；未第一手開啟 |

### P31. MFRM（masked frequency-refined，ICLR 2026 投稿）

**核實狀態**：僅搜尋摘要，未能第一手核實（不得據此推斷方法細節）

| 欄位 | 內容 |
|---|---|
| 1 正式標題／作者／年份／來源／ID | MFRM: Masked Frequency-Refined Modeling for Multivariate Time Series Anomaly Detection（OpenReview WT1a0RLhwd，投稿頁） |
| — 核實 URL | https://openreview.net/forum?id=WT1a0RLhwd |
| — 核實深度 | 僅搜尋摘要 |
| 2 Backbone | 未明示 |
| 3 Frozen / Fine-tuned | 未明示 |
| 4 異常標籤／輔助異常資料 | 未明示 |
| 5 Normal-only 訓練 | 未明示 |
| 6 使用的 layer | 未明示 |
| 7 跨層轉換（一層→另一層） | 未明示 |
| 8 學習正常層間關係 | 未明示 |
| 9 直接建模 layer residual | 未明示 |
| 10 應用於時序異常偵測 | 未明示 |
| 11 短時／局部異常改善 | 未明示 |
| 12 與候選 A/B/C/D 最實質差異 | 僅搜尋摘要；為投稿頁，錄取與否未核實，不計入遮罩先例 |

## 4. 各候選最近的三篇先例

### 候選 A

| # | 先例 | 具體重疊 | 具體差異 |
|---|---|---|---|
| 1 | L2BT（2407.04092） | 凍結 DINOv2 ViT、僅正常樣本；Backward Student S_B 為「深層 k=12 → 淺層 j=8」逐 patch 三層 MLP，餘差（cos/ℓ2）即異常分數；與 A 的 Final→B6、g=MLP、殘差評分同構 | 分數是殘差大小，非殘差 memory 的 kNN；影像域；層對為基準預設而非 B6 |
| 2 | FATE / Fault-Guided Cross-Layer Prediction（2611.08140） | 凍結 ViT、正常-only；backward 21/22/23→{7,14} 的 MLP 預測器＋shortcut；1−cos 殘差；hardest-5% 損失；層位由 fault-line 無標籤規則決定 | 八通道殘差圖平均＋前景先驗，非殘差 kNN；影像域；2026-11-05 才出現（預印本） |
| 3 | TimeRep（2509.12650） | TS 側：凍結 TSFM 中間層表示＋正常訓練資料 core-set memory 距離，證明「中間層優於最終層」 | 單層，無跨層映射/殘差；非渲染折線圖；層選擇可能依測試標籤（未明示） |

### 候選 B

| # | 先例 | 具體重疊 | 具體差異 |
|---|---|---|---|
| 1 | FATE（2611.08140） | 來源捷徑 α·f_s＋MLP 預測：f_t ≈ MLP(f_s)+α f_s，其預測殘差即「無法由來源解釋」的 private 部分 | 以預測器殘差評分，不做 shared/private 的表示學習或獨立 memory |
| 2 | L2BT（2407.04092） | 線性/MLP 層間映射的殘差；若 B 的 W 為線性且 P6/PF 為恆等，U_private = U−WV 即 A 的線性回歸殘差 | 無投影頭 P6、PF，無 shared 分量的單獨使用 |
| 3 | DisenMamba（2607.22829） | shared（view-invariant）／private（view-specific）分離＋cross-covariance 去相關＋normal-only 重構，TS 異常偵測（KDD 2026） | 分離對象為多視角掃描分支，非同一 backbone 的淺/深層；以重構分數而非 private 的 memory kNN |

### 候選 C

| # | 先例 | 具體重疊 | 具體差異 |
|---|---|---|---|
| 1 | KAN or MLP: A Fairer Comparison（2407.16674） | 直接評估「KAN 取代 MLP」：等參數/FLOPs 下除符號公式外 MLP 通常較佳；是 C 的先驗風險 | 非異常偵測、非層間映射 |
| 2 | SA-DSD（2509.00560） | Fourier KAN 作蒸餾「學生」對齊 teacher 表示/預測，是「KAN 做特徵對齊」的最近例 | 監督式圖節點分類；teacher 為 GNN；非 normal-only，非異常偵測 |
| 3 | KAN-AD（2411.00278） | TSAD 中使用 KAN 風格（Fourier 基底）並以預測殘差作分數 | 輸入為原始值窗口、預測下一點；釋出程式碼用固定 cos 特徵＋Conv1d，並非 KAN 層；與跨層映射無關 |

### 候選 D

| # | 先例 | 具體重疊 | 具體差異 |
|---|---|---|---|
| 1 | VETime（2602.16681） | 凍結 MAE ViT-B 視覺 token 反折疊到時間軸後接 learnable PE＋self-attention 建模 patch 間依賴（凍結影像編碼器之上的時間模型） | 有標籤合成預訓練＋對比學習＋融合 1D 分支；非 normal-only、非 masked feature prediction、非 CLIP 折線圖 |
| 2 | PaAno（2602.01359） | normal-only、patch 級時間關係（連續 patch pretext）、memory bank 最近距離評分，ICLR 2026 | 原始值 patch＋自訓 1D-CNN；無凍結視覺編碼器；pretext 為二元「是否相鄰」非 masked feature prediction |
| 3 | DADA（2405.15273）／TimeRCD（2509.21190）／LEARN-TS（2609.38789） | 互補遮罩/掩蔽 patch 重構與「patch 對 context 的關係」（TimeRCD 的 RCD）；LEARN-TS 為 normal-only 且用凍結預訓練語言模型特徵 | 皆在原始值 patch 上，或用有標籤/注入異常的預訓練；沒有一篇是凍結 CLIP 折線圖 token 的單窗內 15 列序列。另：CfC/LNN 在固定取樣下無對 GRU/LSTM 的決定性證據（CfC Table 4、GNSS 論文） |

## 5. PRIOR_ART_SUBSUMED 判定（逐條理由）

- 總判定：在「凍結 CLIP ViT-B/16＋折線圖渲染＋OEWK」的完整設定下，沒有任何單一已核實論文完全涵蓋 A、B、C、D 任一候選（因此沒有候選達到字面意義的『完全 PRIOR_ART_SUBSUMED』）。但 A 與 B-線性在『機制層』已被影像異常偵測的 L2BT 與 FATE 涵蓋，建議標為 PRIOR_ART_SUBSUMED_AT_MECHANISM_LEVEL（機制被涵蓋；殘餘空缺僅為域遷移與讀出方式）。以下為逐條理由。
- A（Final→B6 條件殘差，殘差 memory kNN）— 機制層被涵蓋。理由：(1) 凍結 ViT：L2BT、FATE 皆是；(2) 僅正常資料訓練：皆是；(3) 深層→淺層逐 patch 映射：L2BT 的 Backward Student S_B（預設 k=12→j=8）、FATE 的 backward 21/22/23→{7,14}；(4) g 為 MLP：兩者皆是（A 的 Ridge/線性為其特例，FATE 另含線性 shortcut α·f_s）；(5) 以預測殘差作異常訊號：兩者皆是（cos / cos+0.3·MSE，hardest-5% token）。未被涵蓋的僅有：(6) 對殘差向量建立正常 memory 並以 kNN/OEWK 評分（兩篇皆用殘差大小，未找到殘差 memory kNN 的先例）；(7) 渲染折線圖＋CLIP；(8) 時序異常偵測域。TS 側最近的 TimeRep（凍結 TSFM 中間層＋正常 memory 距離）僅單層、無跨層映射，不能涵蓋 A。因此：A 不能宣稱『跨層條件殘差偵測』為新機制；只能宣稱 (6)–(8) 的遷移與讀出組合，且須對照 L2BT/FATE 風格（殘差大小）作為必要基線。
- B（Shared/Private，U_private=U−W·V）— 機制層被涵蓋。理由：W 為線性且 P6、PF 為恆等或固定投影時，U_private 就是『以 V 線性預測 U 的殘差』，與 A 的線性回歸殘差代數上相同（無新的資訊量），故被 A 的先例（L2BT/FATE，含 FATE 的線性 shortcut）涵蓋；若 P6、PF 為學得投影並加去相關/cross-covariance 正則，則 DisenMamba（KDD 2026，shared/private＋cross-covariance＋normal-only 重構）涵蓋其『分解』部分，但其分離對象是多視角分支而非淺/深層。沒有找到『以 private 分量做 memory-kNN』的論文。前期審查指出的 PaDiM Schur 補分解（高斯情形的條件殘差）與此一致，此處未重新核對 PaDiM 全文。
- C（KAN 作 g）— 未被涵蓋，但屬增量替換。理由：沒有找到任何已核實論文以 KAN 做同一凍結 backbone 的跨層特徵映射或殘差異常偵測。KAN-AD 的『KAN』實為 Fourier 基底＋卷積做時間點預測，且釋出程式碼並未使用 KAN 層；SA-DSD 以 Fourier KAN 當蒸餾學生是『KAN 做特徵對齊』的最近例，但為監督式圖任務；KAN-AE（醫療）報告 MLP 類 AE（含 KAN 版）表現差、KAN 層前向最多慢約 10 倍。公平比較證據對 C 不利（KAN or MLP: A Fairer Comparison：除符號公式外 MLP 通常較佳；2026 年表格資料研究：參數 2.8–16×、延遲 1.2–1.5×，準確度優勢不穩定）。C 等於 L2BT/FATE 的 MLP 換成 KAN；若 A 本身已是 prior art，C 的新穎性主張極薄，只能當作對照消融（等參數量 KAN vs MLP vs Ridge）。
- D（單窗內 15 個 patch-column 序列的 CfC/LNN/GRU/1D-CNN，正常 temporal 關係或 masked feature prediction）— 未被涵蓋，但鄰近先例密集。理由：沒有找到『凍結影像編碼器 token 列序列＋normal-only masked/predictive 序列模型』的論文。最近：VETime（凍結 MAE token 後接 PTA self-attention，但有標籤合成預訓練、監督式）、PaAno（normal-only、patch 時間連續性 pretext＋memory 距離，但原始值＋自訓 1D-CNN）、DADA/TimeRCD/TimeRadar（互補遮罩 patch 重構、patch 對 context 差異，但原始值且用標籤/注入異常預訓練）、LEARN-TS（normal-only masked 重構＋凍結語言模型）。『masked temporal modeling』與『patch 對 context 偏離』本身不新；『CfC/LNN』的特定理由（不規則取樣、連續時間）在等距的 15 列序列上不成立：CfC 論文 Table 4 等距編碼下多種 RNN 與 CfC 全為 100%，GNSS 論文的固定取樣對照僅有約 0.5–1.5 F1 點差距且為監督式。建議把 GRU/1D-CNN 當主要實作，CfC 僅作消融。
- 對『短時/局部異常』的提醒：本次核實的文獻中沒有任何一篇顯示跨層殘差或時序關係模型對短異常有已驗證的增益——CrossAD 的 ablation 未分層、TimeRCD 自述點異常僅持平（增益在 contextual）、ViT4TS 只顯示粗 patch 格會傷定位。D 的 15 列每列覆蓋 240/15=16 個時間步（依任務設定推算），點異常落在單一列，列間序列模型能否放大它並無文獻支持。

### A 的逐條覆蓋對照

| A 的要素 | L2BT | FATE | TimeRep | 其餘 |
|---|---|---|---|---|
| 凍結 ViT/基礎模型 | ✓ DINOv2 | ✓ DINOv2/RADIO | ✓ MOMENT-L |  |
| 僅正常資料 | ✓ | ✓ | ✓ |  |
| 深層→淺層逐 patch 映射 g | ✓（S_B，k=12→j=8） | ✓（21/22/23→7/14） | ✗ |  |
| g=MLP／線性 | MLP | MLP＋線性 shortcut | — | Ridge 為特例 |
| 預測殘差作異常訊號 | ✓ cos/ℓ2 | ✓ 1−cos，hardest-5% | ✗（直接距離） |  |
| 殘差 memory＋kNN/OEWK | ✗ | ✗ | ✗（原表示 memory，非殘差） | 未找到 |
| 渲染折線圖＋CLIP | ✗ | ✗ | ✗ | ViT4TS 僅單層 |
| 時序異常偵測 | ✗ | ✗ | ✓ |  |

## 6. 對前期三份審查的更正與補充

1. arXiv:2611.08140 的標題：前期 LITERATURE_REVIEW 以『Fault-Guided Cross-Layer Prediction』稱之，這是 arXiv abs 頁（v1）的標題；較新版 PDF 與 arXiv API 標題為『FATE: Fault-Aware Transfer Error for Unsupervised Anomaly Detection』（作者 Tao Wang）。同一預印本兩個名稱並存，引用時兩者都應標出。其內容描述（八個有向預測器、1−cos 殘差、hardest-5% token、來源 1/21–23→目標 7/14、無標籤的 fault-line 選層）經我核對屬實；補充：損失為 (1−cos)+0.3·‖·‖²，預測器含可學習來源捷徑 α·f_s，且 FATE 為預印本。
2. L2BT：前期審查正確列為直接先例，但未指出最重要的一點——其 Backward Student S_B 正是『深層→淺層』的逐 patch 映射，預設 j=8、k=12（k 是否為最後一層屬推論：特徵維 768、我未在檢視段落找到 backbone 深度），與候選 A 的 Final→B6 幾乎同構。前期『layer pair 為 benchmark-selected』一語我只確認預設值為 8/12，未重核其消融。
3. CrossAD：Issue #79 TS 側報告的矩陣把它標為 SNIPPET 層級；本次已讀全文。更正與補充：『跨尺度』是對輸入序列做 average pooling 的時間尺度（粗→細重構，Eq.1），不是網路層；『cross-window』是可學習 query library＋訓練時更新的全域 prototype，不是測試期的跨視窗 memory；分數為重構誤差而非『分歧』。NeurIPS 2025 場域依 arXiv 評註與 PDF 頁尾確認（NeurIPS proceedings 網域被沙盒擋下，未直接開）。
4. TimeRCD：前期審查寫『2025/26』且『搜尋未確立官方程式碼連結』。本次確認 PMLR v306 lan26b（ICML 2026，pp.62494–62529）；並補充它在 RCD 之外還使用 masked reconstruction 當輔助損失 L=λ‖M⊙(X_rec−X)‖²+BCE，推論丟棄重構頭——對 D 的『masked feature prediction』評估重要。官方程式碼連結本次未查。
5. ITF-TAD：Audit D 說它『把 TS 轉成影像後直接跑 PatchCore（WideResNet-50）』——正確，但漏寫影像是 CWT scalogram（沿頻率軸以 PCA/隨機映射壓縮），不是折線圖；重疊影像取最大分數、頻率軸取 max（本次核對屬實）。
6. VETime：Issue #79 報告『視覺編碼器凍結、AWCL 以合成資料訓練』屬實（凍結 MAE ViT-B）。補充：PTA 在凍結視覺 token 上加 learnable PE 與 self-attention，即『凍結視覺編碼器＋時間依賴模型』的位置，對 D 比前期描述更相關；NeurIPS 2026 場域與『約 100× 更快』兩項，我仍無法在論文本文或 arXiv 元資料中證實，維持未明示。
7. TimeRep：Issue #79 報告引用『第 16 層最佳、Top-1 70.8%』屬 Fig.3；Table 1 另列 last 72.8、center 77.6（patch-token 位置變體）。兩組數字並存，引用時需說明設定。層選擇是否獨立於測試標籤，論文文字仍未明示。
8. ViT4TS：前期稽核已記錄『論文寫 penultimate，程式碼取 encode_image 的 tokens』。本次僅重新確認官方 clip_vision.py（HEAD）以 open_clip openai 權重、output_tokens=True 呼叫 encode_image，無 hidden-state hook；『ln_post 之後』一點未重新追 open_clip 原始碼，沿用前期結論。
9. 未重核項目：LITERATURE_REVIEW 中 CSCAD『KAN 風格激活』之說我沒有重新開啟；前期的 CANDI、AA-CLIP、PaDiM、RD4AD、SimpleNet 等本次未在範圍內重核。

## 7. 搜尋與失敗紀錄

- web_search 查詢：PaAno ICLR 2026；arXiv 2610.06180；KAN-AD；KAN anomaly detection feature reconstruction frozen backbone；KAN distillation feature alignment；CfC TSAD；masked temporal TSAD；KAN vs MLP 實測；TFMAE；LTC/CfC anomaly；CfC vs GRU/LSTM；frozen image encoder＋temporal model TSAD；shared/private＋cross-layer；disentangled shared private TSAD。
- 直接讀取：arXiv 以 PDF／export API 取得 2510.12489、2509.21190、2602.16681、2408.14756、2506.06836、2407.16674、2411.00278、2602.01359、2610.06180、2407.04092、2611.08140、2509.12650、2404.19756、2106.13898、2006.04439、2408.10205、2608.11790、2607.13413、2611.02856、2504.13593、2412.13571、2507.04690、2509.00560、2507.19524、2405.15273、2602.19068、2607.22829、2609.38789；PMLR 頁面（v306/lan26b、v267/zhou25u）；GitHub API：efficient-kan、FourierKAN、pykan、KAN-AD、CrossAD、ncps、raminmh/CfC、TFMAE、VLM4TS。
- 失敗：fetch_article_fulltext 對 arXiv DOI 全部失敗；DKD-KAN PDF 文字抽取失敗（只用摘要）；KANGT、TFMAE 全文無開放取得；OpenReview 驗證頁；AAAI 520；proceedings.iclr.cc、neurips.cc 被沙盒擋下。