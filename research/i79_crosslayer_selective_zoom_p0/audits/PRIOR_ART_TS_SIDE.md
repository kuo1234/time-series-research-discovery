# Issue #79「Cross-Layer Disagreement Guided Selective Zoom」時間序列側先前技術盤點

日期：2026-11-15。範圍：任務指定之時間序列（TS）側五個家族。影像／影片／語言側屬其他分工，僅在「零星觀察」附帶列出，不作為判定依據。

## 0. 結論摘要（先讀這裡）

- **整體候選方法在本次搜尋範圍內未見被單一作品涵蓋。** 但這主要因為「各零件」各自已被充分佔據，只有「組合」及一個具體元件是空的。
- **已被佔據的零件（有全文證據）**：兩階段、候選篩選再精修（VLM4TS 的 ViT4TS→VLM 階段二、Lu & Zhang 的 coarse→fine、TriAD 的視窗→discord 搜尋、CARE 的 cascade）；以「從原始數值重新渲染候選區間」做第二次檢視（VLM4TS 階段二，僅是「較大時間尺度」而非 zoom；TSAD-Agents 的 checking agent 重新繪圖）；凍結視覺編碼器 + 正常 memory bank + 中間層（TimeRep，2509.12650，但對象是 TS foundation model 而非渲染圖）；跨尺度不一致作為異常分數（CrossAD、CAAD）。
- **本次搜尋內未找到的元件**：「以凍結視覺編碼器之中間層 vs. 最終層的『分歧』作為 router，選出時間子區間，從原始值以更高 px/point 重新渲染並以同一編碼器重新編碼」。**none found within this search**（不代表不存在）。
- **最強的被吞併論點**：在同預算下，數值式簡單基線（|一階差分|、MP/DAMP 式 left-discord、MADRID 的多長度精修）本來就是「找候選再細化」，且 repo 事實 (d) 已顯示數值基線在 Yahoo 點異常上勝過所有 ViT 臂；因此候選的實用性主張很可能被數值 cascade 吞併，而非被另一篇 ViT 論文吞併。
- **新穎性的上限**：即使上述元件空缺，它是「router 訊號的選擇」這一單點，且 repo 事實 (e) 已報告過 label-free gating 找不到可用 routing 訊號；空缺可能反映「沒人試或試了沒用」，兩者本次無法區分。

## 1. 搜尋紀錄（日期皆為 2026-11-15）

| # | 來源 | 查詢（摘要） | 用途／結果 |
|---|---|---|---|
| 1 | web_search | Hierarchical coarse-to-fine anomaly detection high-dimensional time series Scientific Reports 2026 | 找到 CTF (IEEE 2021) 等；Lu & Zhang 直接以 DOI 取得 |
| 2 | web_search | VisAnomReasoner arXiv 2605.30344 | 確認 arXiv 摘要／html／pdf |
| 3 | web_search | VETime arXiv 2602.16681 | 確認 arXiv v4（2026-11-09 標記）、官方 GitHub |
| 4 | web_search | TS anomaly detection MLLM zoom in plot crop re-render | 找到 2502.17812（TSAD-Agents）、TS-Agent 2510.07432、Time-RA 等 |
| 5 | web_search | TriAD tri-domain discord search suspicious window | TriAD arXiv 2311.11235、GitHub |
| 6 | web_search | time series reasoning agent zoom-in tool plot sub-interval | 未找到 TS 圖表 zoom 工作；TS-Agent 只有數值切片 |
| 7 | web_search | MADRID multi-length discord | MADRID ICDM 2023、非官方 python、aeon PR |
| 8 | web_search | cascade cheap detector → foundation model, compute budget | CARE arXiv 2608.01885、TimeRCD、TSB-AutoAD（selective ensembling） |
| 9 | web_search | frozen vision encoder intermediate layer TSAD | TimeRep 2509.12650、VETime、VAN-AD、PRISM、2506.08641（分類） |
| 10 | web_search | VLM time-series chart zoom-in crop re-plot | 僅得非 TS 之 zoom 工作（見 §6） |
| 11 | web_search | multi-scale discrepancy selects segments for refinement | CrossAD 2510.12489、CAAD 2607.08555、TSA-Net（Sensors 2026）、T-DAD 2202.05093 |
| 12 | 直接下載 | arXiv PDF：2605.30344、2602.16681、2502.17812、2311.11235、2506.06836、2608.01885、2509.12650；DAMP PDF（UCR 網站） | 全文 grep 驗證 |
| 13 | fetch_article_fulltext | 10.1038/s41598-026-66814-5（Lu & Zhang，gold OA，取得 PDF）；10.1109/TBDATA.2026.3725866（CGAD，**只取得摘要**） | |

被擋／失敗：OpenAlex 未使用（未嘗試）；MADRID 官方 PDF 連結 404（改以搜尋摘要為據）；CGAD 無開放全文。本次**沒有**查詢 Semantic Scholar 引用圖，也沒有檢視各作品官方程式碼檔案（僅確認 repo 存在者見矩陣）。

## 2. Novelty / Collision Matrix

縮寫：ACCESS = FULLTEXT（已開全文並 grep 驗證）/ ABSTRACT_ONLY / SNIPPET（僅搜尋摘要片段）/ UNKNOWN。「—」＝未驗證，不猜。

| # | 作品＋已驗證識別碼 | 年／場域 | 領域 | 訓練／監督 | ROUTE SIGNAL | 路由用標籤／GT／乾淨參考？ | 粒度 | 參考 vs. 測試設定 | 預算／成本 | 因果 online / 回溯 | 官方碼 | ACCESS | 與候選的具體重疊（位置） | 具體差異 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Lu & Zhang, Hierarchical coarse-to-fine AD for high-dimensional TS, doi 10.1038/s41598-026-66814-5 | 2026 Sci Rep（Accepted 2026-08-10, Article in Press） | TS（多變量） | 兩階段模型皆需訓練（訓練段） | 粗階段異常分數；保留比例 ρ 的 top-ρ，或驗證段校準的固定閾值 | 閾值由 train/validation 段決定，主分析 top-ρ 為回溯排序；是否用驗證標籤：—（未逐項核對） | 時間點 | 單序列時序切分，訓練上下文→驗證→測試 | **固定保留比例 ρ（如 0.5）；量測 fine-stage workload 減半** | 主分析回溯 batch；另有 causal 閾值版（Sec 4.3） | — | FULLTEXT（摘要、Intro、方法描述） | 「粗篩留 ρ 比例、僅細階段重評」＝候選的固定預算 ZOOM 結構；明述被粗階段丟棄的異常無法復原 | 無 fallback（候選保留 coarse 作為其他位置的分數）；粗階段為低容量重建模型，非多深度凍結 ViT；不是重渲染；路由是單一分數而非分歧 |
| 2 | CGAD, doi 10.1109/TBDATA.2026.3725866 | 2026 IEEE TBD | TS | 需訓練（對比＋重建） | 無路由；視窗級對比與點級重建在同一網路耦合 | — | 視窗＋點 | 全域 reference center（訓練） | 報告相對效率；未核對細節 | — | — | **ABSTRACT_ONLY** | 跨粒度（粗/細）協同，但作為聯合模型 | 摘要所述為端到端融合，未見「選區再算」；全文未讀，不能排除 |
| 3 | TriAD, Sun et al., arXiv 2311.11235 | 2024 ICDE | TS | 自監督訓練（三域對比） | 三域各取最偏離視窗（top-Z）→ 在可疑視窗內跑 MERLIN | 無標籤；但評估集每測試集僅一個異常（Z=1） | 視窗→子序列 | 訓練集 vs. 測試集 | 報告搜尋視窗約縮小 20×、推論時間約 1/10 | 回溯 | 有（pseudo-Skye/TriAD） | FULLTEXT（Sec III-D） | 「深度模型選視窗→在視窗內做更細的搜尋」＝窗級篩選＋細化 | 細化是 MERLIN 數值 discord，不是重渲染；路由是對比偏離，不是跨層分歧；需訓練 |
| 4 | MADRID, Lu et al., ICDM 2023（搜尋摘要；官方 PDF 404） | 2023 ICDM | TS 數值 | 無訓練（有 train/test split 的 DAMP warm-up） | 沿長度範圍計算 left-discord 表；hyper-anytime 計算排序 | 無標籤 | 子序列（多長度） | train 前綴作參考；DAMP left-discord | anytime：可隨時中止 | 因果（left discord） | 未確認官方；有非官方 python 與 aeon PR | SNIPPET | 「多長度精修」＝簡單基線先例 | 無神經特徵；細化軸是長度而非解析度 |
| 5 | DAMP, Matrix Profile XXIV, KDD 2022 | 2022 KDD | TS 數值 | 無需深度訓練 | 前向／後向 pruning 以 best-so-far 排除不可能為 discord 的位置 | 無標籤 | 子序列 | left-MP，因果 | 論文強調以 pruning 降成本 | **因果 online** | — | FULLTEXT（Sec 5.1 pruning 描述已 grep） | 「先以便宜上界剪枝，再只對剩餘位置精算」是 cheap→expensive 先例，可作等預算簡單基線 | 精算是同一距離，不是更高解析度重渲染 |
| 6 | VLM4TS / ViT4TS, arXiv 2506.06836 | 2026 AAAI（vol 40, issue 26 頁面可見） | TS（渲染圖） | 無訓練 | ViT4TS 的 cross-patch 異常分數（final 層）→ 候選區間 → VLM 依全域圖驗證 | 無 | 視窗→區間 | transductive（與他窗比較） | Intro 以約 20 張圖／2 萬 token 論證 naive VLM 成本過高；VLM4TS 自身成本與 ROI 預算旋鈕未核對（—） | 回溯 | — | FULLTEXT | **候選的底座**；階段二把每個候選提案「以較大時間尺度渲染」再驗證＝選擇性從原始資料重新渲染候選 | 階段二是更大時間脈絡且由 VLM 判斷，不是更高 px/point；router 為最終層分數；無多層分歧；階段二不重新送進同一凍結 CLIP 計分；無 coarse 融合 fallback（過濾與補增並行） |
| 7 | VisAnomReasoner, arXiv 2605.30344 | 2026（arXiv 2026-05-28） | TS（圖） | **SFT**（VisAnomBench） | 無路由；單次 VLM 輸出區間＋解釋 | 訓練用標籤 | 區間 | 訓練集 vs. 保留測試集 | 以小模型降成本 | 回溯 | — | FULLTEXT（grep） | Table 6：渲染變體消融含「Zoom context (20%)」，F1 +7.93 pt | 這是固定的輸入渲染選擇，不是依訊號選區；有監督；無多層 |
| 8 | VETime, arXiv 2602.16681 | 2026（arXiv，v4 標 2026-11-09）；場域未驗證 | TS（圖＋數值） | 需訓練（AWCL，以合成資料；視覺編碼器凍結） | 無路由；任務自適應融合權重 | 訓練用 | 點／patch | zero-shot 轉移 | 稱比 VLM 路線便宜約 100×（alphaXiv 摘要，未自行核對） | 回溯 | 有（yyyangcoder/VETime） | FULLTEXT（grep；方法段已核對關鍵詞） | 凍結視覺編碼器＋patch 對齊；對照 ViT4TS | 融合為學得權重而非 router；無重渲染；無多層分歧 |
| 9 | Can MLLMs perform TSAD? / TSAD-Agents, arXiv 2502.17812 | 2026 WWW'26 | TS（文字／圖） | 無訓練（LLM agent） | LLM 規劃；checking agent 依預測重畫 TSI | 無 | 區間 | zero-shot | 無預算會計（—） | 回溯 | 內文提供程式碼連結 | FULLTEXT（Sec 6、Fig 8） | **重新繪圖**一張帶預測的新 TSI 以精修區間 | 用預測區間標示，**全文 grep 未見 zoom/crop/提高解析度**；router 是 LLM 推理 |
| 10 | CARE, arXiv 2608.01885 | 2026 | TS | 需訓練（LPM + gating 網路，用 CDM 分數作監督訊號） | 正常性信心（重建偏差＋結構特徵）→ 將不確定樣本送 CDM | 以 CDM 在訓練集的分數當監督；非 GT 標籤 | 視窗 | 訓練集 | 報告 2.7×–4.8× 加速 | 逐視窗，可線上（未核對） | — | FULLTEXT（摘要＋方法 grep） | cheap→expensive cascade、信心路由、模型無關 | router 是學得的 gating；無重渲染；不是跨層分歧；多變量 |
| 11 | TimeRep, Leveraging Intermediate Representations of TSFM for AD, arXiv 2509.12650 | 2025 | TS foundation model（encoder-only，Time Series Pile 預訓練） | 凍結 TSFM＋train-normal core-set memory | 無路由；選**單一**中間層（第 16 層最佳，Top-1 70.8%） | 層選擇依標籤式 Top-1 準確度（以 Fig 3 報告） | 時間點 | train-normal memory bank | core-set 縮減 memory | 回溯 | — | FULLTEXT（grep） | 凍結模型＋中間層＋memory 評分＋分層比較 | 非渲染圖；各層是被比較／挑選而非用分歧路由；無重渲染 |
| 12 | CrossAD, arXiv 2510.12489 | 2025 | TS | 需訓練 | 跨尺度關聯重建誤差＝**異常分數** | 無 | 子序列 | 訓練集 | — | — | — | SNIPPET | 跨尺度不一致 | 分歧＝score 本身，非 router |
| 13 | CAAD, arXiv 2607.08555 | 2026 | TS 多變量 | 需訓練 | 細↔粗尺度因果一致性＝score | 無 | 窗 | 訓練集 | — | — | — | SNIPPET | 跨尺度一致 | 同上，score 而非 router |
| 14 | TSA-Net, doi 10.3390/s26031062 | 2026 Sensors | TS 多變量 | 需訓練 | 第一階段預測作為第二階段輸入引導（cascading feedback） | 無 | 序列 | 訓練 | — | — | — | SNIPPET | 粗到細反饋精修 | 不是選區、不是重渲染 |
| 15 | T-DAD, arXiv 2202.05093 | 2022 | TS 多變量 | 無標籤訓練兩模型 | Stage I 分數超過閾值 τ1 之候選，再與 Stage II 交叉 | 無 | 時間點 | 訓練 | — | 回溯 | — | SNIPPET | 候選再過濾 | 兩種訊號各一模型，非 router |
| 16 | TS-Agent, arXiv 2510.07432 | 2025 | TS（數值 agent） | LLM agent | LLM 呼叫「切片區間／重採樣」工具 | 無 | 區間 | zero-shot | — | — | — | SNIPPET | agent 對任意解析度取子區間（數值，不經影像） | 非異常偵測專用；非渲染；無 router 訊號 |
| 17 | TSB-AutoAD（selective ensembling），VLDB 18, p4364 | 2025 | TS | 元學習／選模 | 模型選擇 | 歷史資料集 | 序列 | — | 稱兼顧精度／成本 | — | — | SNIPPET | 預算化選擇性計算（模型層級） | 路由單位是模型，不是區間 |

未逐項開啟：CTF（IEEE 2021，僅標題層級）、MERLIN 原文、SCRIMP++、TAMA（未被搜尋命中，故未列）。

## 3. 元件逐項覆蓋表

| 候選元件 | 被哪些作品覆蓋（證據等級） | 在本次搜尋中仍未被覆蓋的部分 |
|---|---|---|
| 多深度凍結 ViT 分數 | TimeRep #11（凍結 TSFM 逐層比較，FULLTEXT；非渲染圖、非 ViT）；PRISM／2506.08641 僅 SNIPPET（分類或重建，frozen 中間層） | 對**渲染 TS 圖**的凍結 ViT 逐層並行分數；ViT4TS 只用最終層 |
| 跨層分歧「作為 routing 訊號」（非 anomaly score） | 無。分歧作為 score：CrossAD #12、CAAD #13（SNIPPET）。路由用訊號：CARE（學得 gating 的重建信心）、Lu & Zhang（單一粗分數）、TriAD（對比偏離） | 以**深度間**分歧作 router＝none found within this search |
| 對 ROI 從原始資料選擇性重渲染／重編碼 | VLM4TS 階段二（較大尺度，FULLTEXT）；TSAD-Agents checking agent 重畫（FULLTEXT；無 zoom）；VisAnomReasoner zoom-context 固定渲染消融（FULLTEXT） | 「更高 px/point 再渲染 → 同一凍結編碼器再計分」＋依訊號選區 |
| 僅用正常資料的每層校準 | TimeRep（train-normal memory，但層選擇依標籤）；ViT4TS 本身為 transductive 同序列參考 | 逐層以各自正常參考做分數正規化再比較分歧——未見 |
| 固定預算＋fallback | Lu & Zhang 固定 ρ（無 fallback）；CARE 比例由學得閾值（非固定預算）；TriAD 單視窗；MADRID anytime | 5/10/20% 預算＋粗分數作為其他處 fallback 的組合：未見完整對應 |
| 渲染時間序列輸入 | ViT4TS／VLM4TS、VETime、VisAnomReasoner、TSAD-Agents、VAN-AD（SNIPPET） | 已飽和 |
| Transductive 記憶評分 | ViT4TS（中位數over其他視窗的 min patch 距離，FULLTEXT 描述）；DAMP／MP 先例 | 已飽和 |

## 4. 吞併論點 vs. 未被涵蓋論點

**最強的「被吞併」論點。** 候選的每個零件都有先例：(i) 兩階段與固定比例的「粗篩→僅細階段重評」由 Lu & Zhang（固定 ρ、量測工作量）與 TriAD 佔據；(ii) 對每個候選「從原始資料更大尺度重新渲染」由 VLM4TS 階段二佔據，且是同一個方法族的官方下一階段；(iii) 重畫新圖精修由 TSAD-Agents 佔據；(iv) 凍結模型中間層＋正常 memory 由 TimeRep 佔據；(v) 簡單的「找候選→精修」在數值域由 DAMP pruning 與 MADRID 佔據。更關鍵的是，在實用層面，repo 事實 (c)(d) 表示 4 px/point 的收益主要是定位而非偵測、數值基線勝過所有 ViT 臂；因此一個等預算的數值 cascade（粗掃 |Δx| 或 MP 取 top 5/10/20% 區間，再以更細數值檢查）很可能吞併候選的實用主張。再者，若跨層分歧不比單層分數更可靠地指向「漏掉的短異常」（repo 事實 (e)：先前 label-free gating 無可用訊號），則候選退化為已知兩階段的一個變體。

**最強的「某元件未被涵蓋」論點。** 本次搜尋內，沒有任何作品把「同一凍結視覺編碼器的中間層 vs. 最終層偏離」用作選擇時間子區間的 router，再以更高 px/point 重渲染並重新編碼。相近者：分歧被當 score（CrossAD、CAAD）、router 由學得 gating 或粗分數決定（CARE、Lu & Zhang）、重渲染由 VLM 或 LLM 決定且無 zoom（VLM4TS、TSAD-Agents）。因此 **「跨層分歧作 router ＋ 選擇性 zoom 重渲染」這一組合 none found within this search**。需強調：這是**單點空缺**，且空缺是否有價值取決於 repo 內部驗證（oracle 診斷≠偵測器），不取決於文獻。

## 5. 無法驗證／未做的事

1. CGAD 只有摘要；其內部是否有「選區再算」未知。
2. Lu & Zhang 因果閾值版是否使用驗證段標籤、其 Sec 4.3 細節未逐段核對；官方碼未查。
3. MADRID 官方 PDF 404，僅以搜尋摘要與非官方實作為據；SCRIMP++、MERLIN 原文未取得；DAMP 僅 grep 全文片段，未逐式核對。
4. VETime 的 NeurIPS 2026 場域、「約 100× 更快」說法皆未自行驗證（記憶中的 NeurIPS 資訊未在本次搜尋中被證實）。
5. VLM4TS 階段二是否有任何 ROI 預算旋鈕、官方碼是否存在，未驗證。
6. CrossAD、CAAD、TSA-Net、T-DAD、TS-Agent、TSB-AutoAD、PRISM、VAN-AD 僅為 SNIPPET 層級，不能作為「無碰撞」或「碰撞」的證據。
7. 未使用 OpenAlex／Semantic Scholar 引用圖追蹤 VLM4TS 的後續工作；因此「無人做 zoom」是搜尋引擎級結論，召回有限。
8. 未找到 TAMA 的可驗證紀錄，故未列入矩陣。
9. 未涵蓋影像／影片／語言側；§6 僅為零星觀察。
10. 關於 TriAD、CARE 的「粒度、因果性」欄位部分來自方法段摘要，標示 — 者未驗證。

## 6. 零星觀察（非 TS，僅 SNIPPET，不作判定）

搜尋中遇到：VisReason（alphaXiv 2511.17731）以模型提出 RoI 框、裁切放大、重新審視；Iterative Zoom-In（arXiv 2507.02946，長影片）；Sieve（arXiv 2603.14117）反過來主張不要裁切／重新編碼，改為重用原編碼的區域嵌入。這些顯示「router→裁切放大→重新編碼」在影像／影片域是通用模式；TS 側的空缺因此更可能是「尚未被移植」而非「概念本身新」。

## 7. Answer：是否有已發表工作用凍結視覺編碼器的中間層 vs. 最終層分歧來選 TS 子區間重渲染？

**none found within this search**。
