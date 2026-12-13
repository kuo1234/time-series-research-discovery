# S2D｜Stage 2 候選方法全文與官方程式先例查核

查核基準日：2026-12-03  
執行模型／variant：`openai/gpt-6-luna`／`xhigh`  
範圍：承接第一階段 E_literature、E2_novelty 報告，針對指定近鄰補查全文與作者／官方程式；不是窮盡性搜尋、法律優先權檢索或方法效能實驗。

## 摘要

1. 【事實】最直接的候選 1 先例是 BoundarySupport：合成背景脈絡、排除像素改動位置、將改變脈絡下的 pixel-preserved 鄰近特徵加入 normal memory／重建目標，且推論不變。[R01]
2. 【事實】MMA 已實作疑似事件定位、以重建正常值替換、再重跑與重算分數；mask-and-rescore 或鄰域誤報緩解本身不能當新穎點。[R02–R03]
3. 【事實】Anlu 已用 reference-conditioned counterfactual supervision 做 TSAD；作者權重與可見推論整合不等同公開完整訓練路徑。[R04–R05]
4. 【事實】DPAM、ClearCLIP/GEM、SCLIP、NACLIP、ProxyCLIP 及 α-entmax 均有 CLIP attention／dense-feature 改造先例；多尺度 context deviation／gated residual 亦見於 SCRA-CLIP。[R06–R12]
5. 【事實】VETime、VISTA、VAN-AD 已涵蓋視覺式 TSAD、異常 context/window 或 global/local perception；未等同本研究的逐 timestamp、逐 covering view 歸因問題。[R13–R15]
6. 【事實】tile-mismatch 已比較相同位置由重疊 tiles 得到的預測；VLM4TS/ViT4TS 本身則已有 window memory、multiscale readout 與 overlap stitch。[R16–R17]
7. 【推論】較可辯護的差異只能落在「相同時間點 × 各 covering views × 共窗事件狀態」的輸出分解與受控識別；單純跨窗離散度、移除事件重評、改 attention 或換任務域均不足。[R02–R03, R16–R18]
8. 【推論】八條候選路線的元件層新穎性風險多為高；其中第 8 條精確的事件條件化輸出歸因協議為中等風險，但目前只是有限檢索下的差異主張。[R01–R32]
9. 【方法警示】BoundarySupport 的「pixel-preserved」不代表 token embedding 不變；模型在完整 altered-context view 上編碼，保存位置的表示可以改變。[R01]
10. 【方法警示】ViT 的高範數 outlier tokens 可能儲存全域資訊並犧牲局部資訊；注意力／空間洩漏的解讀需同時檢查 token norm、位置與保留的全域／長事件訊號。[R24]
11. 本輪只做來源閱讀與程式定向檢視；未執行先例程式、未做 ViT encode／訓練、未存取 CONFIRM，亦未 commit。

## 1. 查核口徑與範圍

- **全文狀態**：`FT-targeted` 表示已讀原始論文中方法及與判斷相關的實驗／限制段落，不表示逐字通讀全文。`FT-partial` 表示只讀到相關段落或摘要，不能據此推論其他內容。
- **程式狀態**：`CODE-targeted` 表示已開啟作者／官方 repository 的 README、相關程式或函式；不等於完整 code audit 或重現。`README/tree` 僅代表 repo 與檔案結構確認。`not confirmed` 不代表不存在。
- **來源規則**：外部主張只引自本輪或第一階段紀錄中實際開啟過的論文／作者程式 URL；未核實的 artifact 會明列。論文授權不等同程式授權。
- **候選集合限定**：brief 並未凍結八個正式方法提案。下表是依 Stage 2 問題與第一階段候選家族整理的八條審查路線，不應寫成 Owner／Reviewer 已正式選定的方法清單。[`stage2/STAGE2_BRIEF.md:17–23`; `stage2/REVIEW_PR104_2026-12-03.md:23–29`]
- 完整書目、實際開啟 URL、全文／程式查核深度及不確定項見 [`sources.csv`](sources.csv)。

## 2. 八條候選路線 × 最近先例

| # | 候選路線（審查用分類，非正式凍結） | 最近先例與已核實重疊 | 新穎性風險與可守邊界 |
|---|---|---|---|
| 1 | **合成事件／背景改變後，從像素未改的鄰近位置建立 normal support 或 target** | BoundarySupport 使用 synthetic context intervention，排除 nominal insertion 與實際 RGB 改變所觸及的 token，再將完整 altered view 編碼後所得的 pixel-preserved ring features 用於固定容量 memory 或重建輔助目標；inference unchanged。[R01] | **高**。方法鏈高度直接；僅將工業影像換成時間序列圖不足以建立差異。必須區分「輸入 footprint 未改」與「embedding 未改」，並測長事件／contextual anomaly，避免把真實異常內部也收為 normal。 |
| 2 | **自動定位異常區、遮罩／替換，再重新推論或重評** | MMA Dynamic Anomaly Filtering 先按 window/patch reconstruction error 選可疑區，以模型重建值替換後再推論與重算分數；官方 `rejudge` 路徑亦可見此程序。[R02–R03] WinCLIP 另有 context-excluding masked windows 與多尺度特徵聚合，但不是事件修補後重評。[R27] | **高（算子）／中（若主張新的輸出分解）**。不能主張首次 mask-and-rescore、事件移除或鄰域誤報 mitigation。差異需是可部署的 label-free routing 加固定 renderer/query/reference/readout 的路徑識別。 |
| 3 | **Frozen backbone + hard negatives／合成負例 + ranking distillation 或小 adapter** | CFA 用 frozen pretrained features、trainable descriptor 與 normal attraction/hard-negative repulsion；SimpleNet 用 frozen extractor、feature adapter、合成 feature negatives；AnoMix 將多教師分數 pairwise preferences 蒸餾到 TSAD scorer；CAP 對 pretrained features 作受約束投影；AA-CLIP 也有 visual patch residual adapters。[R19–R22, R28] | **高（各元件）**。組合本身不自動新。可測的窄差異是以事件共窗／距離建 hard negatives、明確保留 baseline LMP 非事件 ranking，並分開 hard-negative-only、ranking-only、adapter-only。teacher errors、弱事件誤標與 FAR 變化是主要風險。 |
| 4 | **改造 CLIP attention 以減少全域混合或提升 patch locality** | AnomalyCLIP DPAM 有 V-V/self-correlation 路徑；SCLIP 用 correlative self-attention；ClearCLIP/GEM 作 self-self attention 與 residual/FFN 路徑處置；NACLIP 加 spatial-neighbour bias；ProxyCLIP 用外部 VFM correspondence 作 proxy attention；另有 inference-time α-entmax。[R06–R11] | **高（attention 算子）／中（ViT4TS 機制實證）**。可作 attention-path intervention，不可宣稱首次 CLIP attention surgery，也不能從影像 segmentation 外推 TSAD 不傷長事件、弱事件或 FAR。 |
| 5 | **局部 context/deviation、稀疏／outlier token 修復或受限 residual feature adaptation** | SCRA-CLIP 已有 3×3/5×5 context/deviation 與 gated/bounded residual；SC-CLIP 以局部特徵處理高活化離群 tokens；Vision Transformers Need Registers 指出高範數 tokens 可集中全域資訊、局部位置資訊較弱。[R12, R23–R24] | **高（局部脈絡修正／gated adapter）**。需把「representation artifact」和資料標籤中的異常分清；不得將 token norm 或 attention map 直接當 halo 成因證據。關鍵是固定 ViT4TS score contract 下的時間／事件條件效果與保留測試。 |
| 6 | **Reference-conditioned 或 counterfactual TSAD，讓同一 query 隨正常規則而變** | Anlu 將同一 query 配兩種支持不同 normal rule 的 reference，對標籤相異位置施加 counterfactual supervision，並於 frozen TSFM 加 reference memory、zero-init gated adapters。[R04–R05] | **高（泛稱 TSAD counterfactual/reference conditioning）／中（跨視窗視覺輸出歸因）**。問題單位不同可作邊界：Anlu 判斷「參照何種正常規則」，本題分解「鄰近共窗事件如何改變 ViT4TS 同一輸出」。不能稱首次將反事實用於 TSAD。 |
| 7 | **視覺式 TSAD 的 context/window、memory 或整窗事件建模** | VETime 評估 Point/Context/Mixed 類別並以單一連續事件周圍的 Anomaly Context Window 訓練；VISTA 使用 temporal-correlation image 與 normal feature memory；VAN-AD 對視覺 MAE 引入局部統計校準及 global normalizing-flow 分數，明列整窗長異常的 local-perception 風險；Time-RCD 亦以合成資料與 relative context discrepancy 研究 zero-shot TSAD。[R13–R15, R32] | **高（廣義視覺 TSAD/context/memory）／中（精確歸因）**。可守差異不是「將視覺模型用於 TSAD」或「考慮 context」，而是同一時間點跨多個重疊 ViT view 的事件條件化 score decomposition。 |
| 8 | **跨 covering-window 的同點分數分解／事件條件化歸因，並分離 renderer、memory、readout** | Buglakova tile-mismatch 對有效重疊區同位置預測作比較；Conditional Attribution 對輸入時間／特徵作條件參考替換歸因；ViT4TS 已具重疊 window、同序列 memory、multiscale score 與 stitch。[R16–R18] Coulaud et al. 比較 TSAD inference stride 及覆蓋同一時間點的重建分數平均；Cao et al. 用左右 context 分數取 min，但均未構成此處的事件條件化輸出分解。[R29–R30] | **中（本輪最可辯護，但非低風險）**。不得主張首次比較 overlap views、leave-event-out 或 counterfactual attribution。必須預先定義 \(s_{j,t}\)，以同 base、同 \(t\) 配對 placements，固定 renderer/memory/query/readout 後做 factorial intervention，並報 tile-mismatch 型 dispersion 與普通 overlap aggregation 控制。 |

### 2.1 延伸先例的適用範圍

- **頻率方向不是無先例區**：FE-CLIP 使用 DCT-based frequency features/adapters；FreqAnchorAD 使用 local frequency compensation 與 spectral anchor。它們在影像 AD 領域，不能證明 temporal frequency adapter 對弱事件安全，但足以使「加入頻率分支」本身成為高風險的新穎性主張。[R25–R26]
- **延伸近鄰**：WinCLIP 已使用 context-excluding masked windows 與多尺度視窗／patch 特徵；AA-CLIP 已使用 residual adapters 與 anomaly-aware text anchors；RareCLIP 有線上 prototype patch memory 與 rarity calibration。這些分別限制了「排除 context」「adapter」及「patch memory」的單元新穎性主張，但任務與目標不等同本題。[R27–R28, R31]
- **時間視窗／context controls**：Coulaud et al. 研究 reconstruction TSAD 的 inference stride 與 overlap score aggregation；Cao et al. 以左右 context reconstruction baseline 的較小分數降低 drift-period false positives。Time-RCD 涵蓋合成資料、relative context discrepancy 與 zero-shot TSAD；這些都應列作 related work/control，不等同事件條件化的 ViT4TS 同點輸出分解。[R29–R30, R32]
- **BoundarySupport 的新近版本與程式**：本輪直接開啟 arXiv v2 全文、官方 README、`boundarysupport/` 目錄及 `generators.py`。論文定義的保存是 pixel-footprint preservation；程式也以 nominal mask 與 measured RGB-change mask 排除 token，再建立 strict ring。[R01]
- **MMA 程式／術語**：官方 `PatchDetector.rejudge` 可見先 window threshold、再 patch threshold、遮罩與重建替換、第二次 forward/rescore。repo 內 `anomaly_mode="dynamic"` 之 score transform 不是 DAF；兩者不可混稱。[R03]
- **Anlu artifact 邊界**：原論文全文核實到 conditional labels、reference memory 與 zero-init gates；作者 HF model card 的 released inference checkpoint 不包含 optimizer/training paths，TSB-AD integration 位於公開但未合併 PR。不要把權重或 inference wrapper 當完整訓練程式。[R04–R05]
- **注意力／局部性**：ClearCLIP repo 的 README 指向 NTU S-Lab License 1.0（非「無授權」）；`gem/gem_wrapper.py` 會在指定末端 blocks 換入 self-self attention，且有 `ignore_residual` 控制。AnomalyCLIP 的先前失敗 URL 是錯路徑；正確官方目錄 `AnomalyCLIP_lib/` 與 `AnomalyCLIP.py` 可開啟，能看到 q/k/v self-attention dual path。[R06–R07]
- **視覺 TSAD**：VISTA 論文連結的 `SinChee/VISTA` URL 在先前查核回傳 404；此狀態只表示該 URL 未能取得，不表示不存在其他版本。VETime 官方 repo、VAN-AD repo 已確認；本輪未對兩者做完整逐行重現。[R13–R15]
- **register / attention sink 提醒**：Darcet et al. 在 OpenCLIP 等 ViT 中觀察到高範數 outlier tokens；其解釋是低資訊 patch token 被用於內部全域計算。這使「局部 token 改變＝事件 halo」的推論需排除全域 token artifact、register 行為、位置與 pooling/stitch 影響。[R24]

## 3. 全文與官方程式核實矩陣

| 文獻／artifact | 全文核實 | 官方程式核實 | 範圍限定 |
|---|---|---|---|
| BoundarySupport [R01] | FT-targeted：方法、控制、失敗／限制 | CODE-targeted：README、目錄、generator/mask 建構 | 非完整重現；論文 v2、repo main 目前狀態 |
| MMA [R02–R03] | FT-targeted：DAF 方法與 ablation | CODE-targeted：`PatchDetector.rejudge` | 不把同名 dynamic score mode 誤當 DAF |
| Anlu [R04–R05] | FT-targeted：counterfactual objective、方法、TSB-AD-U 結果 | META/CODE-targeted：HF model card、TSB-AD PR 與 upstream 狀態 | 推論權重／整合與完整 training paths 分開判定 |
| AnomalyCLIP / DPAM [R06] | FT-targeted：DPAM 與影像任務結果 | CODE-targeted：官方 `AnomalyCLIP_lib/AnomalyCLIP.py` | 舊失敗 blob path 不成立；正確檔案已開啟 |
| ClearCLIP [R07] | FT-targeted：方法與 segmentation 範圍 | CODE-targeted：README、segmentor、GEM wrapper | README 明示 NTU S-Lab License 1.0 |
| SCLIP [R08] | FT-targeted：correlative self-attention | CODE-targeted：官方 CLIP model path | 影像 dense segmentation |
| NACLIP [R09] | FT-targeted：local-neighbour attention | CODE-targeted：官方 `naclip.py` 與 README | 影像 segmentation；空間 bias 非 TSAD 證據 |
| ProxyCLIP [R10] | FT-targeted：proxy attention | CODE-targeted：官方 segmentor | README 指向 NTU S-Lab License 1.0 |
| Sparse Attention [R11] | FT-targeted | 未確認官方 repo | 不把相似命名 repo 誤認為該論文程式 |
| SCRA-CLIP [R12] | FT-targeted | 未確認公開官方 repo | 紙本稱 publication 後釋出；程式狀態不確定 |
| VETime [R13] | FT-targeted：ACW 與 anomaly grouping | README/repo 確認 | 未逐行 audit training implementation |
| VISTA [R14] | FT-targeted：representation、memory、score | 指定 GitHub URL 回傳 404 | 程式／授權未核實 |
| VAN-AD [R15] | FT-targeted：ADMM、NFM、整窗 anomaly 限制 | 官方 repo/README 確認 | 未重現模型或全程式 audit |
| VLM4TS/ViT4TS [R16] | FT-targeted，承接第一階段 | CODE-targeted：官方 repo 與相關 scoring/readout 路徑 | 另註 repo `main` wrapper 預設與研究 brief 240×240 設定不同，須 pin commit/config |
| Buglakova tile-mismatch [R17] | FT-targeted：metrics、方法、限制 | CODE-targeted：`quantify_tiling_mismatch` | 影像 segmentation diagnostic，不是 TSAD causal decomposition |
| Conditional Attribution [R18] | FT-targeted | 機構 publication page 列 repo；本次未 audit source | 僅能稱「程式連結列出」，不可稱已核實實作 |
| CFA [R19] | FT-targeted | README/trainer targeted | 軟體 license 未確認 |
| AnoMix [R20] | FT-targeted：ranking distillation | 未確認作者官方 training repo | 不能將程式「未找到」寫成不存在 |
| SimpleNet [R21] | FT-targeted | CODE-targeted：feature adapter／synthetic feature path | CVPR image AD |
| CAP [R22] | FT-targeted | repo existence 確認，未 audit 相關程式 | 僅用於 pretrained-feature constraint 先例 |
| SC-CLIP [R23] | FT-targeted | CODE-targeted：作者 repo | 高活化「anomaly tokens」是特徵 outlier，不是資料異常 |
| Vision Transformers Need Registers [R24] | FT-targeted：outlier tokens、registers、OpenCLIP 結果 | 未核實專屬 register implementation repo | 只用於空間／全域 token artifact 警示 |
| FE-CLIP [R25]、FreqAnchorAD [R26] | FT-targeted | 未確認官方 repo | 影像頻率方法，不代表 temporal frequency TSAD 效能 |
| WinCLIP [R27] | FT-targeted | 官方程式未確認 | context-excluding masked windows；不是 mask-and-rescore |
| AA-CLIP [R28] | FT-targeted | CODE-targeted：作者 repo | residual adapters/text anchors 是影像 AD 先例 |
| Disjoint or Overlapping? [R29] | FT-targeted | 論文列出 implementation repo；本輪未 audit source | stride／overlap score aggregation，不是逐窗事件歸因 |
| Revisiting Streaming Anomaly Detection [R30] | FT-targeted | 未確認作者官方 repo | 左右 context min-score；非事件共窗輸出分解 |
| RareCLIP [R31] | FT-targeted | README/tree 確認 | online prototype memory/rarity；license 狀態依第一階段有限查核 |
| Time-RCD [R32] | FT-targeted | CODE-targeted：官方 repo README | numeric TSAD/context prior；不等同視覺 halo attribution |

## 4. 新穎性判斷及方法警示

### 【事實】

1. BoundarySupport 的方法流程與候選「altered context → pixel-preserved neighbor → normal support/target」直接重疊；其表示來自完整 altered-context image，並非 clean-view embedding。[R01]
2. MMA 已示範異常片段替換後重建與重評，並在論文中以降低附近正常區 false alarms 為動機；程式可見二階段 `rejudge`。[R02–R03]
3. Anlu 之 counterfactual 使 reference 改變 query label，屬 TSAD 直接先例，但單位為 query/reference rule，不是 ViT4TS 的 overlapping visual windows。[R04]
4. CLIP attention/locality 元件已有多個互相獨立先例；在論文中需按功能與資料域陳述，不以「不同實作細節」淡化重疊。[R06–R12]
5. tile-mismatch 先例已覆蓋「同一輸出位置由不同重疊 view 預測不一致」這個廣義 diagnostic；因此 dispersion-only novelty 不可主張。[R17]
6. VLM4TS/ViT4TS paper/code 的視窗化、memory、multiscale pooling、overlap stitch 均是 baseline 契約的一部分；局部門檻、overlap averaging 或局部 pooling 不應重新包裝成首創。[R16]

### 【推論】

- 最有機會守住的增量，是**特定輸出量及識別設計**：對同一 timestamp 的 covering-window 原始分數，估計跨窗穩定項與依共窗事件狀態變化的項；再將 global renderer、query/context、reference memory、score pooling/stitch 分開。須比較自然 placement 關聯與受控 counterfactual 的差異，不把前者稱因果。
- 即使該設計在有限搜尋中未見完全相同，也應採「本次查核來源範圍內未找到完全相同 formulation」而非「首次」或「世界首創」。tile mismatch、overlap stride/aggregation、左右 context scoring、MMA、Anlu 與 Conditional Attribution 已各自覆蓋其部分概念。
- 如果 route 1、2 或 4 作為方法，需以 BoundarySupport、MMA 或 attention surgery 的先例作直接 baseline/related work，並證明時間序列特有的增量，而非只移植到 ViT4TS。

### 【方法警示】

1. **像素未改 ≠ 特徵未改 ≠ normal label 正確。**BoundarySupport 本身刻意利用 altered-context encoder representation 的改變；套到時間序列時，長事件內部可能是局部正常、上下文異常，不能把空間「鄰近正常 patch」直接等同時間「正常 timestamp」。[R01]
2. **mask-and-rescore 有選擇偏誤與重建誤差。**若先用 detector score 找 mask，再以同模型修補，需用 sham、固定 mask、普通 score gating、合理遮罩誤差及所有條件一致的 label-free routing 對照；不可依有無 oracle/cache 分支執行。[R02–R03; `REVIEW_PR104_2026-12-03.md:19`]
3. **Attention 改造不只改局部性。**DPAM/V-V、Q-Q/K-K、self-self、spatial bias、α-entmax 可能同時改變長事件 context、弱事件可分性及 attention sink；須固定 renderer、reference memory、pooling 與操作點。[R06–R11]
4. **outlier token／register artifact 需排除。**Vision Transformers Need Registers 證實高 norm tokens 可攜帶全域資訊、局部 patch 資訊相對較少；單憑高 norm、attention map 或同點 score 改變不能定位事件來源。[R24]
5. **視覺 TSAD 不能泛稱新方向。**VETime、VISTA、VAN-AD 已涵蓋視覺建模／context／memory／長窗局限。應明講所用資料表示、patch/window 建構與 score contract 的不同。[R13–R16]
6. **ViT4TS repo reproducibility。**本次開啟的官方 `src/models/vit4ts.py` 為 Orion-compatible wrapper，預設 window/image size 為 224；Stage 2 研究 brief 指定 240×240。比較前需固定官方論文實驗程式、repo commit、checkpoint、renderer 與輸入幾何，不可混用 wrapper defaults。[R16]
7. **範圍與保留資料。**本輪沒有執行方法、沒有 encode、沒有訓練；CONFIRM 未讀取或解封。此文獻查核只服務方法篩選，不提供方法效能或確認性證據。

## 5. 結論

【推論】八條路線中，1–7 的主要算子／方法家族已有直接或密集先例，應把它們降為機制介入、baseline 或受限延伸；最值得繼續審查的是第 8 條**事件條件化的跨 covering-window 輸出分解與路徑識別**。其新穎性風險仍為中等：同點 overlap mismatch、mask-rescore、條件反事實及輸入歸因都已有先例，差異必須落在明確的輸出單位、事件共窗條件、固定 nuisance 契約及可識別對照。

【假說】若在固定 renderer、memory、query 與 readout 下，共窗事件狀態仍能穩定解釋同一時間點的原始 window score 差異，並在多個 base 的配對干預中定位到特定路徑，才有理由考慮將歸因結果轉成修正方法；否則應先處理 memory、renderer、token artifact 或 stitch/readout，而非預設 attention halo 是唯一原因。

## 6. 來源清單

完整 CSV：[`sources.csv`](sources.csv)。`verified` 是該列列明的來源主張是否已依其 verification note 核實；官方程式未確認、連結失效或只讀 metadata 的狀態均在 `code_status`／`verification_note` 明示。
