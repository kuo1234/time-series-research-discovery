# S5 審查 R7：PR #104 全研究路線回溯審查

> 來源：Owner 以網頁版 GPT 對 HEAD `ab51497`（P5 v1.2 定稿、E1 正式之前）所做的回溯審查，2026-12-09 貼入對話。以下為條目摘錄：保留嚴重度、證據等級、數字與來源；原文圖示與文獻 favicon 省略。審查者表示並未逐行稽核全部 1,808 個檔案，也未重跑模型。

## 0. 整體判斷
研究需要重新聚焦，但不必推倒重來。問題從 Stage 1 的「視窗內 context 為何同時幫助與傷害」逐步轉成 Stage 5 的「學習選擇或混合異常證據」；最初較有辨識度的問題——**視覺 Transformer 如何把異常證據錯誤歸屬到時間位置**——逐漸退居次要。建議的統一主軸：**視覺 TSAD 中的證據歸屬失效**：視窗內 context 使異常向外擴散（誤報、弱異常定位），以及跨視窗自參照使異常被自身副本解釋掉（漏報）。兩者不必是同一因果機制，但可放在同一框架下分別做控制介入；需要橋接實驗，不能只把負結果拼成新故事。

## 1. P5 v1.2
- **1【嚴重】【事實】EDB 全長會讓 P5 的時間冗餘特徵退化。** 依 R=400 抽樣重算：1,740 點→26 參考、間距 60；40,000 點→664 視窗、400 參考、間距 60–120；96,000 點→間距 240；**EDB 1,800,000 點→29,997 視窗、400 參考、間距 4,500–4,560 點**。所有合法參考互不重疊 → TD3 等於普通第三近鄰、**TDR ≡ 0**；**NR ≡ 1**；leave-block-out 退化成移除單一近鄰。E22B 的 519 條 DEV 序列 `n_query` 最大 659。
- **1【嚴重】【推論】** 直接執行時，外部失敗無法區分代理無效、參考稀疏化、超長序列分布轉移、異常語意改變。應在看到 P5 結果前固定抽樣密度／有效時間支援的契約，或把 EDB 全長明定為「含參考稀疏化的壓力測試」；不能先跑再切短。

## 2. 回頭看哪裡做錯
- **2.1【嚴重】【推論】太早把 context 問題歸結為「應該抑制 context」。** PR #103 固定 renderer 介入：halo 分解 query context +6.41、renderer 壓縮 −1.34、reference +0.08、交互作用 −0.12，淨 +5.03 IQR；Stage 2 attention key-block 介入使像素不變 token 的位移縮減 71.8%、固定 reference 的 halo 配對效應縮減 86.0%。之後的修正多為縮短 context、排除 view、遮罩、局部融合，容易同時刪掉有用的上下文。真正該問：哪一種 context 應保留、哪一種不應影響目前的時間位置。Stage 1 勘誤已指出「全面 context invariance 的反例不能否定選擇性反事實適配」，後者尚未測試。
- **2.2【中】【事實】** 早期方法選擇過度受合成資料影響（Stage 3 OAEF：半合成 +.106、真實 UCR −.131、半合成 vs 數值-only −.102），支持 Stage 4 轉向真實資料；但 Stage 4「halo／短弱事件在真實資料是次要問題」說得太強——真實 benchmark 主要評整體排序，沒有重現同時間點、共窗事件、局部證據與誤報歸因。UCR／MULTI／NONUCR 不是純粹的異常機制分類。【推論】合成資料應改作機制控制工具，再以真實資料檢驗機制的重要性。
- **2.3【嚴重】【推論】Stage 4 起主要終點與最初目標不一致。** 最初目標是短弱異常定位、強弱共存、長事件覆蓋、事件外 halo 與誤報；Stage 4–5 改用 VUS-PR／AP 與分層平均，讀出由 LMP 改為 P-only 與欄級監督（每欄 16 點標籤平均）。P5 即使在 VUS-PR 成功，也不能宣稱最初問題已解決。建議恢復機制專用終點：逐點 AP、事件邊界、異常內部覆蓋、異常附近正常區域的分數變化、合法工作點下的 false episodes。
- **2.4【中】【推論】** Stage 5 開放了 backbone 訓練，但 P1–P5 都是讀出、閘門、路由與距離統計，沒有直接處理「ViT token 如何保留時間位置證據」。S5_IDEA_A 的 CATE、TLA、PACTA 與 S5_IDEA_B 的 E-MEM、Axis-CLIP 尚未執行，沒有被 P1–P5 否定。P5 失敗也不能得出「可訓練 ViT4TS 架構沒有研究價值」。
- **2.5【嚴重】【推論】外部獨立性不能只靠重新定義訓練集。** E1-A 移除訓練資料族降低了直接重疊風險，但不能消除 Stage 1–4、P1–P4 已從相關資料取得的研究資訊。區分：(i) 與本輪訓練資料互斥；(ii) 與過往方法選擇所用資料互斥；(iii) 來源關係未閉合。若無法證明完全互斥，EDB 應降級為跨資料集轉移測試。

## 3. 值得回頭的方向
- **第一順位：選擇性的時間證據歸屬。** 不重調舊 LBCA；改為：frozen ViT 早／中／晚層 token 建立局部與上下文特徵 → 同一時間位置做 query-context 配對介入，找出不必要的分數傳遞 → 讓小型事件證據 head 或局部 attention residual 學習這種差別 → 只約束標籤確定不應改變的正常位置。優先採用 CATE 的研究問題，但不照搬其架構與 loss（需同位置、同面積、同擾動程度的 sham mask）。
- **第二順位：直接研究 query–reference 關係。** s_t = f(q_t, {r_j, q_t − r_j, Δt_j})；三臂：A query＋時間 head、B＋P5 距離與可信度摘要、C＋實際配對特徵；固定資料、容量、reference pool、監督。C 不勝 B 就不投入 cross-attention 或 LoRA。應列為獨立後續研究，不塞進 P5。
- **第三順位：視覺預訓練到底帶來什麼。** 既有正面證據：Q-B（65 條非 Yahoo）視覺特徵 − 同支援 A16_RAW +.137、ViT4TS − B240_RAW +.096、ViT4TS − 事後選出 A240_RAW +.004（CI 跨 0）；E14b UCR：CLIP＋白化 .658、隨機 ViT .122／.125、像素 .088。缺的是同時間支援、同參考規則與讀出下的公平比較：raw／形態頻譜特徵、random ViT、CLIP、一個非 CLIP 預訓練視覺骨幹、小型數值 1D encoder。

## 4. 不值得重做
Haar／Morlet／STFT 固定融合；#99 頻率 adapter（只值得在真正的頻率異常、未曝光資料上用原 checkpoint 驗證一次；Stage 4 轉移 +.006 CI 跨 0）；全域白化掃參；只靠更密 patch stride；全序列 scalar threshold router；再增加專家與序列級選模；重調 OAEF／LBCA。

## 5. 最想補的跨階段實驗：query halo × reference masking 的 2×2 介入
固定 renderer、token 幾何、參考數與評分：A（query 無額外共窗強事件、正常參考）、B（含相似異常副本）、C（query 含共窗強事件）、D（兩者皆有）；Δ_Q = C−A、Δ_R = B−A、I = D−C−B+A。正常位置看分數是否被抬高；異常位置看副本是否使分數降低；contextual anomaly 確認有用的 context 被保留。含不相似污染、正常重複、等量刪除對照；標籤只作 oracle 機制介入。
- **P-REF 的兩處問題**：F5（相鄰）− D5（分散）同時改變相似性與時間配置，需要**相鄰槽的不相似異常**對照；各臂的正常錨點集合隨污染槽改變，應另報固定 query 原始距離與共同正常錨點結果。

## 6. 新穎性
低：新的白化／kNN／比例統計組合；中低：六專家 EGR-RR；中：時間去重與參考可信度；中高：選擇性時間證據歸屬、時間條件式 query–reference 關係；**較高：query context × reference contamination 的受控研究框架**。競爭文獻：VETime（時間與視覺表示的 patch-level 對齊與融合）、BoundarySupport（正常 patch 在異常附近的上下文表徵變化，與 Stage 1 的 context-matched memory 極接近）、HYDRA（重複異常）、GDFlex（KDD 2025 多尺度 discord）。ViT4TS 在 VLM4TS 中是候選篩選階段，應評估固定候選預算下的事件召回與候選數。可爭取的創新：區分「上下文提供的有效異常證據」與「被錯誤傳遞到其他時間位置的異常證據」，再研究這種證據在受污染的自參照中是否可靠。

## 7. 論文定位
第一順位：*Temporal Evidence Attribution under Contaminated Self-Reference in Visual Time-Series Anomaly Detection*；第二：*Temporal Structure-Aware Self-Reference for TSAD*；第三（分析型備案）：*When Visual Time-Series Anomaly Detectors Fail: Context, Geometry, and Generalization*。

## 8. 建議安排
1. 完成修正後的 P5、P-REF、TD-k3 診斷；依停止規則不開 P6。2. 真實來源上的 query context × reference 共同介入；無重要交互就分別報告。3. 配對 reference token 讀出／選擇性時間證據 head 的最小 pilot（Owner 另行授權、另行登記；不勝同容量普通 head 就停止）。

必須先修正：EDB 全長造成 TDR／NR 退化；重新核實 E1-A 的歷史曝光；P-REF 相鄰槽的不相似對照；分清 Stage 1–3 與 4–5 的 LMP／P-only／欄級讀出與指標契約；不把 P5 的成功寫成 halo／定位問題已解決。
