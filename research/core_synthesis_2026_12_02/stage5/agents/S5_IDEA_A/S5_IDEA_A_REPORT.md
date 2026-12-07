# S5_IDEA_A｜以 ViT4TS 為基礎的三個可訓練方法構想

日期：2026-12-08  
範圍：只做設計與文獻核查；未訓練、未執行模型、未做 image encode。  
分級：【事實】Stage 4 文件或所列論文直接支持；【推論】由證據推導；【假說】須由後續實驗驗證。

## 摘要與共同實驗契約

【事實】Stage 4 ViT4TS 將 240 點窗渲染成 240×240 折線圖，以凍結 CLIP ViT-B-16-plus-240 的 layer-12 patch tokens（15×15、token 維度 896）作同序列參照。窗長 240、stride 60，高度重疊；同一測試序列同時提供 query、近鄰記憶及 PCW 統計量。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md` §3、§7、§8。

【事實】三個可供設計的失效線索彼此不同：

1. **長事件／自參照遮蔽：** E20 多事件層中，異常事件中位長度與 `PCW-x30 − PCW-k3` 相關 rho≈+.539；與事件數則幾乎無關（rho≈+.057）。S4_WHY 認為長異常跨多個視窗後可能自我解釋，但這是相關、不是因果。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md` §8.2b、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_WHY/S4_WHY_REPORT.md` §3.2。
2. **形態與尖峰的異質取捨：** PCW 在 DEV-A UCR-linked 為 +.226，在多事件層為 −.085；外部 INCART 主假說未達、MCM PCW-k3 −.078。Stage 4 還記錄白化可能削弱孤立尖峰（例如 `id_137`、Yahoo `id_65`），而形態型異常受益。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md` §0、§8.1、§9；`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN/MAIN_LOG.md` §8–§9。
3. **訓練訊號轉移風險：** P3 合成事件監督 adapter 在 DEV-A 整體 ΔVUS-PR +.006 [−.007,+.019]；S4_LEARN 跨序列 InfoNCE 投影的 `L2-PW − PW` 整體 −.0883、non-UCR −.1198。兩者說明「有 adapter／有對比 loss」不等於學到可轉移的異常證據。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_ADAPT/S4_ADAPT_REPORT.md` §摘要、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_LEARN/S4_LEARN_REPORT.md` §摘要、§結果。

【推論】以下三案都改變 ViT4TS 內部表徵或在 ViT 上增設可訓練模組；不是調整 kNN、白化、距離或記憶聚合。主要訓練訊號採 DEV-A 中可核實的**真實輔助序列與其原始逐點標註**，以來源 `group_id` 隔離交叉驗證；不以合成注入分數作主要訓練目標，也不採用 S4_LEARN 式「跨序列同位置 token 對比」作主目標。此處「零樣本 target」僅指外層 held-out 序列不提供標籤，不代表模型未受 DEV-A 標註監督。DEV-B、INCART、MCM 不參與訓練或選模。DEV-A/DEV-B 已曝光，所有 pilot 只屬探索性篩選；有效性確認須由 S5_DATA 準備來源互斥、未曝光資料。

| 排序候選 | 改動位置 | 主要對準的失效 | 參數量（估） | 需要目標正常 shot |
|---|---|---|---:|---|
| CATE：反事實事件證據 token | CLIP 最後兩層＋可學 query token | 局部異常證據被全域 token 混合／分數不能定位 | 約 0.09M | 否 |
| TLA：時間局部注意力 adapter | CLIP blocks 9–12 | 長窗全域上下文稀釋短時局部證據 | 約 0.12M | 否 |
| PACTA：前綴條件式 LoRA | CLIP blocks 10–12 | 目標正常情境／regime 不同，且 prefix 可能污染 | 約 0.14M | 是，8–16 個候選窗 |

參數量以 Stage 4 token 維度 D=896 估算，為新增可訓練參數量，不含凍結 CLIP。若實際 checkpoint 的 block/head 結構與預期不同，須在實作前以權重形狀核對並更新估值。

---

## 方法 1：CATE — Counterfactual Anomaly Token Evidence

### 1. 失效機制與核心假說

【事實】CLIP 的 ViT patch tokens 會經多層全域 self-attention；同一局部 patch 的表徵可能混入窗內其他時間與振幅區域。Stage 4 已觀察到異常型態取捨、尖峰在 PCW 下減弱，以及 240 點視窗最後只有 15 個時間方向 patch 欄位；但尚未直接證明 CLIP attention 是上述失效的原因。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md` §3、§7、§8.3。

【假說】加一個專責的「事件證據 token」，讓它從原始 ViT patch tokens 中學會挑出實際異常時間欄位；再以**反事實遮除**要求：移除它所選證據後，模型對已標註異常的分數應比移除同數量隨機欄位下降更多。這直接訓練「哪些 token 對異常判斷具有因果貢獻」，而非把全窗稀有度當異常性。

### 2. 架構與參數量

- 凍結 CLIP blocks 0–9；在 blocks 10、11 注入同一個共享 learnable `q_event`，由既有 self-attention 讀取 patch keys/values（另可放一個 `q_context` 作消融，不列入首輪）。
- 在最後兩個 block 的 K/V 上加 rank-4 LoRA：`ΔW = B A`，共 2 blocks × 2 matrices × 2Dr ≈ 28,672 個參數。
- `q_event` 維度 896，約 896 個參數；從 event-token 表徵接一個 896→64→1 時間欄位 head，約 57k；另加小型校準／正規化參數。**合計約 0.09M**。
- query token 對 15×15 patch tokens cross-attend；把 225 個 patch 的 attention mass 依時間欄（15 欄）加總，與各欄 patch 特徵 head 輸出結合成欄級異常分數。attention map 只作證據選擇，不直接等同異常分數。
- 反事實分支在 layer 11/12 以 stop-gradient top-attended 欄位遮掉對應 K/V，再前向一次計算 `s_cf`。不改 renderer、CLIP 前十層或 ViT4TS 時間視窗。

### 3. 訓練目標與資料

- **監督來源：** DEV-A 中來源與標註契約可稽核的真實／運維序列及其逐點 anomaly labels。以 group-wise fold 訓練；含合成、混合或來源不明組別不作主要訓練證據，若因資料量需要納入，須標成次要敏感度並分開報告。訓練標籤可以選取正／負時間窗，但不得讓同一 `group_id` 出現在訓練與 OOF 評估兩側。
- 把原始 240 點窗標籤映射至 15 個時間欄：以欄涵蓋點的異常比例作 soft target，降低短事件被硬切成全正／全負的量化誤差。
- 目標函數：欄級 soft-BCE + 來源組內正負點 pairwise ranking；反事實 hinge loss `max(0, m − (s_full − s_cf))`；再以同一時間點在重疊視窗中的預測一致性作小權重正則項。所有正例均來自資料中的實際標註事件，不生成合成異常。
- 早停與超參數只在 DEV-A 內部 group-wise validation。首輪固定一組 margin、top 欄數與 loss 權重，不做搜尋；需要搜尋時必須另設內層 group CV，不能用外層 OOF fold 選參。

### 4. 推論流程

每條 query 序列按原始 ViT4TS 窗口／stride 渲染；CLIP 輸出 patch tokens，`q_event` 產生 15 欄分數；欄分數插值回視窗時間點並按 Stage 4 相同方式 stitch。沒有測試標籤、文字 prompt 或測試序列自參照庫；可用原始時間軸映射做合法 normal-prefix 閾值校準。主要輸出是學習式局部異常分數，不再附加 kNN。

### 5. 最接近先例與差異

- **ViRe**：CLIP 全域視覺 Query cross-attend 到數值時間／通道 tokens，以診斷分類標籤訓練；CATE 則把事件 Query 放進 CLIP ViT token 路徑，輸出逐時間異常證據，並加反事實 token 刪除目標。任務、token 化與 loss 均不同。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_NIPS/S4_NIPS_A.md` §3；[ViRe, arXiv:2609.34652](https://arxiv.org/abs/2609.34652)
- **AnomalyCLIP**：學 object-agnostic normal/abnormal text prompts，目標是視覺影像 zero-shot anomaly detection；CATE 不用文字塔或語義 prompt，而用時間序列實際點標註學內部 patch evidence。[AnomalyCLIP, ICLR 2024](https://arxiv.org/abs/2310.18961)
- **SCLIP／ClearCLIP**：藉由改 CLIP self-attention／最後層分解改善 dense vision-language feature；其工作不是以真實 TSAD 點標註訓練反事實異常證據。[SCLIP, ECCV 2024](https://arxiv.org/abs/2312.01597)；[ClearCLIP, ECCV 2024](https://arxiv.org/abs/2407.12442)

以上先例未證明 CATE 新穎性；投稿前還需由 S5_LIT 做系統檢索，確認沒有已發表的「CLIP event token + temporal anomaly counterfactual deletion」近似方法。

### 6. 可否證預測、pilot 與判準

- **可否證預測：**（P1）CATE 的 OOF VUS-PR 應優於凍結 CLIP token 上同參數量的普通欄級 head；（P2）實際異常 span 內的 top-attended 欄位覆蓋率高於同樣大小的隨機欄位；（P3）刪除模型選出的欄位比刪除隨機欄位造成更大的異常 logit 降幅。若只提高分類但 P2/P3 不成立，反事實證據機制不成立。
- **最小 pilot：**DEV-A 最多 40 個來源組，按來源家族盲於分數抽樣；`T≤40,000`，每訓練組每 epoch 固定上限 128 個窗，測試 OOF 組用全部合格窗。5-fold group-wise OOF，固定一個 seed、5 epochs；anchor 為 FIXED、RAW-x30，另有「凍結 tokens＋同欄 head」消融。官方 TSB-AD VUS-PR 為主、AUC-PR 次要，組級 paired bootstrap 10,000 次；同時報 normal-prefix 校準的 point FAR／event recall。
- **成本估計（kuo 遠端 GB10，僅規劃）：**最多約 10k 個獨立 window inputs 加 OOF 全窗；每個訓練窗含標準與反事實兩條最後層路徑，約 0.1–0.2M window-forward equivalents。預估 encode/cache 5–15 分鐘、訓練與 OOF 評分約 **2–5 GPU 小時**；需實測 profiler 才可校正。每次 forward／訓練步均須依 Stage 5 ledger 記錄。
- **Go：**在固定外層 OOF 組上相對凍結-token head 的組平均 ΔVUS-PR ≥ +.02、95% group-bootstrap 下界 > 0；top-attention 異常欄覆蓋率勝過隨機對照，且反事實刪除效應符合 P3；對 RAW-x30 的點估計不低於 −.01，normal-prefix FAR 不以大幅上升換取 recall。通過只取得新資料確認資格，不等於泛化已證明。
- **Stop：**ΔVUS-PR ≤ 0、或 P2/P3 任一機制預測不成立、或收益只來自來源不明／synthetic 樣本、或訓練/測試 group 洩漏。停止後不以換 threshold、調 top-k 欄位或改 loss 再使用同一 OOF labels「救回」。
- **主要風險：**標註點與 15 欄 patch 對齊太粗；counterfactual mask 造成的 latent distribution shift 可能讓模型學到遮罩人工痕跡；DEV-A source label semantics 不一致，會促使模型學資料集而非異常機制。

---

## 方法 2：TLA — Temporal Locality-preserving Attention Adapter

### 1. 失效機制與核心假說

【事實】Stage 4 的單一異常形態與多事件序列在 PCW 效果方向相反；E20/S4_WHY 的事件長度關聯比事件數關聯明顯。故主要疑點不是「每窗距離算錯」，而是同一長異常覆蓋許多視窗時，輸入表徵與全域上下文容易讓異常副本相互變得可解釋。現有 CLIP block 的全域 self-attention 沒有明確的時間局部性先驗。

【假說】在 CLIP 末端加一條窄時間感受野 attention 支路，對每個 patch 只看自身及鄰近時間欄的所有振幅列；保留原始全域支路作 residual，讓模型在不丟掉全窗形態的前提下保住短局部證據。這不是改近鄰池，而是學習新的時間局部 token 表徵與 pointwise head。

### 2. 架構與參數量

- 凍結 CLIP blocks 0–8；blocks 9–12 的原始全域 attention 保留且凍結，另加 zero-init 的局部 attention residual。局部分支重用預訓練 Q/K/V/output projection，Q/V rank-4 LoRA 僅作用於局部分支：
  `h' = h + g · Attn_local(LN(h), mask(|Δtime-column|≤1))`。
- 每個 patch 只 attend 到同欄與相鄰兩欄（共 3×15 patch），涵蓋全振幅列；按 head 學習 3 個時間相對位置 bias。另在 blocks 9–12 的 Q/V 上使用 rank-4 LoRA（約 57,344 參數）。
- 新增 head 896→64→1，約 58k；local gate、relative bias 與 norm 合計 <1k。**總量約 0.12M**。
- 時間欄相鄰窗口感受野約 48/240 點；不得每窗重新 min-max 或改 renderer，避免把振幅正規化混入注意力實驗。

### 3. 訓練目標與資料

- 使用 DEV-A 可稽核的實際逐點異常 labels；標註映射成 15 欄 soft target。來源 `group_id` 分組，所有 encoder/adapters/head 僅用外層訓練 fold；不把生成異常、注入分數或 token similarity 當 pseudo-label。
- 主 loss 為欄級 BCE + group-balanced ranking loss；以同一時間點在相鄰重疊視窗的分數一致性作輕度 regularizer；局部 attention residual 初值為零，另用小權重約束正常 patch 的局部表徵不偏離 frozen CLIP。
- 主要監督直接回答「真實標註異常相對正常是否分得開」，與 P3 合成事件監督及 S4_LEARN 空間對齊 InfoNCE 不同；不假設不同來源的同位置 patch 是語義正樣本。

### 4. 推論流程

按原 240/60 windowing 與 renderer 產生 images；frozen blocks 0–8 後，經四個局部 residual blocks 與 pointwise head 得 15 欄分數；映射回原時間點並 stitch。對照版使用完全相同 head、訓練窗與 loss，但關閉局部 attention residual，用以識別收益是否真來自局部 attention。

### 5. 最接近先例與差異

- **SCLIP／ClearCLIP** 已指出 CLIP global attention／殘差路徑可能不利 dense local feature，並修改 attention 或最終層；TLA 的差異是假設一維時間軸上的局部鄰接、在末端保留全域與局部雙路徑，且以真實逐點 TSAD labels 訓練。[SCLIP](https://arxiv.org/abs/2312.01597)；[ClearCLIP](https://arxiv.org/abs/2407.12442)
- **TimeFT／EntroPE** 改的是時序模型 tokenizer／patch 邊界，不是 CLIP 2D patch self-attention；其 TSAD F1 不能作本提案的增益先驗。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_NIPS/S4_NIPS_B.md` §2.3–2.4。
- 與 CATE 不同：TLA 施加的是**有限時間局部 receptive field**，不學特定事件 query，也不使用 counterfactual deletion。

### 6. 可否證預測、pilot 與判準

- **可否證預測：**（P1）局部 attention 相對同頭部、同標籤資料的 frozen-global attention，在多事件／長事件 OOF 組上提高 VUS-PR；（P2）孤立短事件的 event recall 或 AUC-PR 不低於 global baseline；（P3）若 attention locality 是關鍵，移除 local branch 後增益消失。若只因新增 head 而改善、local branch 消融不變，則機制未被支持。
- **最小 pilot：**DEV-A ≤40 groups，5-fold group OOF，固定一 seed、5 epochs；與同一 pointwise head 的 global-only 對照、Stage 4 RAW-x30/FIXED anchor 比較。主要分層事前定為 MULTI（尤其事件中位長度），UCR/non-UCR 只作異質性分析；不以標註分層再調局部窗口寬度。
- **成本估計：**約 10k train cap windows、OOF 使用所有合格 windows，需為凍結 CLIP prefix 做一次影像前向並快取；訓練約 0.1M window-forward/backward examples。預估 cache/encode 5–15 分鐘、訓練＋評分 **1.5–4 GPU 小時**（GB10）。若無法快取 block-8 輸入，成本可能增加，應先做不計分的單 batch profiler。
- **Go：**MULTI OOF ΔVUS-PR 相對 RAW-x30 ≥+.02 且 group-bootstrap 下界 >0；全體不劣於 −.01；局部支路消融顯示主要增益確實由局部 attention 提供；短事件層無明顯 FAR／recall 代價。
- **Stop：**MULTI 差值 ≤0、global-only head 已解釋全部增益、或短事件損害 >.03 VUS-PR 且無可接受的操作點；不再掃局部寬度救結果。
- **主要風險：**固定 3 欄 receptive field 可能破壞較長週期／跨欄形態，局部 patch 特徵仍有 CLIP 後續層的全域混合；若解凍太多 blocks，少量 source groups 可能過擬合。

---

## 方法 3：PACTA — Prefix-Aware Context-conditioned Token Adapter

### 1. 失效機制與核心假說

【事實】ViT4TS 每序列 self-reference 假設測試窗可互相代表正常模式，但實際 reference 含異常；線上記憶 M1–M3 整體只 +.005 [−.001,+.012]，且 22/59 個多事件來源組的 train prefix 有異常標籤。E22 正在測試 prefix 作為獨立參照，但結果尚未納入本報告，也不能先假設前綴乾淨。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/STAGE5_BRIEF.md` §18、§22–24；`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_WHY/S4_WHY_REPORT.md` §3.3。

【假說】少量正常 prefix 的用途不應只是「多放幾個 patch 到記憶庫」，而是提供目標序列的 regime/context，條件化 CLIP 末端注意力的 LoRA rank gates。以跨來源真實 anomaly labels 訓練條件式 adapter；推論時用 target prefix 的 token 統計生成小型 attention modulation，讓同一局部變化依目標正常 regime 來判讀。prefix quality gate 用真實訓練標註學習降低污染窗權重；不在 query 部分更新記憶或梯度。

### 2. 架構與參數量

- 凍結 CLIP blocks 0–9；blocks 10–12 的 Q/V 使用 rank-2 LoRA。LoRA rank 因子約 21.5k 參數。
- 支援集取 8–16 個候選正常窗，每窗以 CLIP 冻結 tokens 得 pooled mean/variance context（不建 kNN bank）。quality MLP `896→32→1` 為每個 support window 預測可信度；以權重池化出 896 維 context vector。
- context hypernetwork `896→32→12` 輸出 3 blocks × Q/V × rank-2 的 gate，調制共享 LoRA rank components；quality MLP 約 29k、router 約 29k、LoRA 約 22k、pointwise head 約 58k。**總量約 0.14M**。
- 若可用正常 support 不足 8 窗，或 quality gate 後有效 support <8，回退到相同訓練的「無 context adapter」版本。回退規則在看 OOF labels 前凍結。

### 3. 訓練目標與資料

- **DEV-A episodic group training：**每一 episode 以來源序列中標註正常時間窗作 support、其餘帶真實 point labels 的窗作 query。支援窗用 labels 只限訓練時建立訓練 episode；外層 held-out group 的 query labels 完全不參與 support 選擇、gate、adapter 或 threshold。
- query loss 為真實 point-level BCE/ranking；support quality gate 以訓練序列實際 anomaly overlap 標籤監督（正常 support 高權重、污染窗低權重）；另外對正常 support 加遮罩 token reconstruction/跨重疊視窗一致性，避免 gate 只學 dataset identity。
- 不用合成 anomalous support 或 synthetic injection proxy；不做跨序列相同 patch 位置 InfoNCE。若某資料源沒有可辯護的正常 prefix/support，該源不能充當 PACTA 的正常 shot，也不以「無標籤自動選一批看起來正常」代替已知 shot。
- **target 資料契約：**需要 8–16 個無標籤、由使用者/資料流程指定為正常或 presumed-normal 的前綴窗。測試期間不讀 query 標籤、不做梯度更新。因 TSB-AD 前綴純度不足，必須另報原始 prefix（不過濾）及 quality gate 後的污染敏感度。

### 4. 推論流程

先用 frozen CLIP 編碼 target 的 support prefix，quality MLP 估每窗可信度，池化成 context；hypernetwork 一次輸出 LoRA gates。再以固定 gates 對該 target 其餘 query 窗執行 CLIP blocks 10–12 與 pointwise head，輸出並 stitch point scores。Adapter 對同一 target 固定，不隨 query 分數或歷史寫入而變；沒有 nearest-neighbor scorer。

### 5. 最接近先例與差異

- **InCTRL** 用 few-shot normal image prompts 與 CLIP 特徵差異，在多域 auxiliary data 訓練；PACTA 的 support 是時序正常前綴窗，改動 ViT 末端 LoRA attention，並以真實 pointwise TSAD labels 訓練條件式門控，而非影像 reference residual。[InCTRL, CVPR 2024](https://arxiv.org/abs/2403.06495)
- **AnomalyCLIP／AdaCLIP** 學習正常/異常 prompt 或 CLIP adapter，用視覺 anomaly data 做跨域適配；PACTA 的條件變數是每個 target 的正常 prefix、不是文字 prompt/類別，且顯式處理 prefix 污染。[AnomalyCLIP](https://arxiv.org/abs/2310.18961)；[AdaCLIP](https://arxiv.org/abs/2407.15795)
- **E22** 只測「參照來源／PCW 統計量來源」改為 prefix，不訓練條件式 ViT；PACTA 問的是 prefix 是否能讓末端 token transformation 對 regime 條件化，不應將其成功宣稱為 E22 或記憶庫改良。來源：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN/MAIN_LOG.md` §E22。

### 6. 可否證預測、pilot 與判準

- **可否證預測：**（P1）有條件 PACTA 勝過參數量相同的無 context adapter；（P2）support quality gate 對已標記污染 prefix 降權，且減少污染前後的性能落差；（P3）正常 prefix 的 context 才有增益，隨機 query support／全序列混合 support 不應同樣有效。若不同 support 對照無差，則「prefix context」機制不成立。
- **最小 pilot：**DEV-A ≤40 groups、5-fold group-wise OOF，固定一 seed。只納入依長度有至少 8 個 prefix windows 的序列；train episodes 可用訓練 fold 真實標註確認正常 support，held-out query 只能用原始 presumed-normal prefix，不可用 held-out labels 淨化。比較：Stage 4 FIXED/RAW-x30、同架構無 context adapter、PACTA raw prefix、PACTA quality-gated prefix。DEV-A labels 僅在所有分數封存後作 OOF 指標及污染診斷。
- **成本估計：**support prefix 與 query 共用 CLIP prefix cache；最多約 10k train cap windows 加 OOF 全窗，5-fold、每 fold 5 epochs，預估 **1.5–3.5 GPU 小時**（GB10，含前向、訓練及評分）。實際污染敏感度分析不增加 encode，但會增加 CPU 分層分析。
- **Go：**PACTA quality-gated 相對無 context adapter 的 OOF ΔVUS-PR ≥+.02、95% group-bootstrap 下界 >0；原始污染 prefix 下仍不劣於 −.01，且 quality gate 的污染診斷符合 P2；同時在 prefix-clean 子集方向一致。通過後仍只可申請新的來源互斥確認資料。
- **Stop：**prefix eligibility 低於 50% 的 40 組、quality gate 無法識別已標註污染、PACTA 不勝無 context adapter、或效果只在事後用標籤挑出的 clean-prefix 子集出現。停止後不得用同一 OOF labels 重設「最少 shot 數」或 gate threshold。
- **主要風險：**少數 target prefix 不一定代表測試期正常 regime；歷史標籤對污染的學習可能不跨來源；條件式 LoRA 可學到資料集來源識別而非正常情境。Stage 4 已指出 prefix 污染真實存在，quality gate 不是保證能解決它。

---

## 共同 pilot 協定與避免覆轍

1. **樣本單位與分割：**每案最多 40 個 DEV-A `group_id`，長度 `T≤40,000`；選樣僅按 split、來源家族、長度及明確 eligibility，清單／seed 先凍結。五折依 `group_id` 分割；所有同源派生序列都留在同一折。外層 OOF labels 只在每個模型 checkpoint、分數與分析腳本凍結後讀取。若同一來源組在不同 benchmark alias 出現，按 Stage 4 manifest 的連通群組合併。
2. **資料質量：**DEV-A 混合 TSB-AD-U 與 UCR-linked，不能整體稱為「真實自然異常」。主要訓練報告需列來源類別；合成、注入、混合、未知來源排除於主要 claim，或明列為次要組別。若經來源稽核後真實輔助組數不夠，先停下由 S5_DATA 找真實輔助來源，不以合成標註補足主證據。
3. **S4_ADAPT 防覆轍：**P3 的主要失敗是合成事件 supervision 沒有在實際 DEV-A 異常上證明轉移，不代表 adapter 必然失敗。三案改用 DEV-A 實際點標註跨來源訓練與 group-held-out OOF；合成資料最多作獨立消融／健全性測試，不參與主要方法選擇。
4. **S4_LEARN 防覆轍：**S4_LEARN 的 loss 對齊「跨序列、同位置、重疊 view 的 token 一致性」，不是 anomaly ranking，且 L2-PW 整體落後 PW。三案不把這種 token-pair InfoNCE 當主要目標；以真實 anomaly labels 的 pointwise / pairwise 目標直接優化異常區分。PACTA 的正常 support 遮罩重建只作輔助正則，不替代 anomaly loss。
5. **確認資料與預登記：**DEV-A 只作訓練與 group-CV 選擇；DEV-B 已曝光且部分組進過選模，INCART/MCM 已解封，皆不能作新確認。每一方案 pilot 通過後，S5_DATA 須另找來源互斥、未曝光 cohort；先凍結資料、VUS-PR 契約、正常前綴校準、模型 checkpoint、分層與成功門檻，再解封評估標籤。
6. **計算估值口徑：**估計假設最多 40 groups、訓練每組每 epoch 上限 128 windows、外層測試用所有有效 windows、固定一 seed、5-fold、5 epochs，並在 `kuo` 的 GB10 執行。這些是排程級估值，不是實測；正式執行前須以一個 group 做 profiler、遵守 Stage 5 GPU slot／記憶體／ledger 規定。此報告未執行任何 forward 或 training step。

## 排序與推薦

用 1–5 分評估「機制清楚度 × 預期增益 × 新穎性 × 成本可控度」（成本可控度愈高代表愈便宜／易做）；乘積只作排序工具，不是效能預測。

| 次序 | 方法 | 機制清楚度 | 預期增益 | 新穎性 | 成本可控度 | 乘積 | 判斷 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | **CATE** | 5 | 4 | 4 | 3 | **240** | 最直接以「被選 token 是否真是必要證據」作可否證機制；真實監督、反事實消融可辨識，不只看最終 VUS。 |
| 2 | TLA | 4 | 4 | 3 | 4 | 192 | 最貼近局部性／長事件上下文混合，成本與參數較低，但局部注意力已有 dense-feature 先例，差異主要在時序監督與結構。 |
| 3 | PACTA | 3 | 4 | 4 | 2 | 96 | context-conditioning 新意較高，但前綴污染、shot 可用性與 E22 重疊提高風險；應等 E22 結果與 S5_DATA eligibility。 |

**推薦先做 CATE 的最小 pilot**：它比直接大規模解凍 CLIP 更可控（約 0.09M 參數），且提供分數以外的機制診斷（證據覆蓋率、被選 token 反事實遮除效應）。先完成來源稽核、group list 與訓練程式的 CPU shape/label-mapping 測試，再決定是否申請遠端訓練名額。若 CATE 的反事實預測不成立，即使分數短暫變好也不應以「局部 token 證據」作解釋。

## 出處

### Stage 4 本地證據（只讀）

- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md`，特別是 §0、§3、§8.1–8.3、§9。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN/MAIN_LOG.md`，特別是 E20/E21、E22 規則與 Stage 5 方向。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_WHY/S4_WHY_REPORT.md`，特別是 §3.2–3.3。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_ADAPT/S4_ADAPT_REPORT.md`。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_LEARN/S4_LEARN_REPORT.md`。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_NIPS/S4_NIPS_A.md`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_NIPS/S4_NIPS_B.md`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_NIPS/S4_NIPS_C.md`。

### 最近先例

- Zhou et al., *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*, ICLR 2024. https://arxiv.org/abs/2310.18961
- Cao et al., *AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection*. https://arxiv.org/abs/2407.15795
- Zhu & Pang, *Toward Generalist Anomaly Detection via In-context Residual Learning with Few-shot Sample Prompts (InCTRL)*, CVPR 2024. https://arxiv.org/abs/2403.06495
- Wang et al., *SCLIP: Rethinking Self-Attention for Dense Vision-Language Inference*, ECCV 2024. https://arxiv.org/abs/2312.01597
- Lan et al., *ClearCLIP: Decomposing CLIP Representations for Dense Vision-Language Inference*, ECCV 2024. https://arxiv.org/abs/2407.12442
- Yu et al., *ViRe: Vision-Informed Retrieval for Medical Time Series Classification*, NeurIPS 2026（依 S4_NIPS_A 官方議程核驗）。https://arxiv.org/abs/2609.34652
