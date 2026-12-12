# ViT4TS++ Stage 7 Phase 3：創新讀出設計與可行性

**狀態：設計提案，尚非執行授權或正式預登記。**<br>
**範圍：只設計與做靜態可行性檢查；本文件撰寫期間未讀取 589 池標籤、未計算候選指標、未訓練真實資料模型、未使用 GPU／SSH。**<br>
**寫作基準日：2026-12-11。** 任何執行前須另行凍結正式預登記、程式、輸入收據與資源計畫。

## 0. 結論摘要

Phase 3（P3）不應以機制 probe、閘門權重或合成資料上的改善作為方法論文主結果；唯一有資格支持主要方法主張的證據，是在自然任務上相對 Phase 2（P2）讀出有預登記的增益。

**建議順序**

1. **首選候選：P3-RANK（事件—難正常排序損失）**。它保留 P2 完整架構、輸入、參數量及訓練步數，只改訓練目標；直接針對自然事件在固定候選預算下被高分正常點壓過的問題。只有在自然錯誤／可修補性診斷支持這一目標後才啟動。
2. **低成本結構對照：P3-PATH（局部／上下文視覺路徑閘控）**。可在容量內精確加入，但 Mixture-of-Experts／條件式路由本身不是新意；除非有自然任務增益，不應單獨作方法主張。
3. **條件式候選：P3-PAIR（參考／對齊配對特徵）**。只有 S6 ALIGN 達到 `ALIGN_SUPPORTED`、且完成 589 池的特徵與成本 preflight，才值得另行登記；ALIGN 的 511 條結果不等同 589 池的 P3 結果，也不能直接把其 full-patch 特徵當成 P2 欄 token。

R12 §1.4 的研究順序優先：先確認自然漏檢／誤報中是否有可修補的錯誤族，再決定是否訓練 P3。若沒有支持 P3-RANK 的自然錯誤證據，**不因「需要一個新模型」而開跑**。若 P3 通過自然任務判準，仍只能支持本研究已曝光 DEV 池上的巢狀估計；獨立轉移主張須另依 EDB 規格執行。

## 1. 資訊狀態、依據與限制

### 1.1 已知條件

- P2 的凍結契約是 589 lineage-eligible IDs、同一來源組與五折、三種子、折外 Phase 1 組合分數與 B0、layer-12 欄平均 token、相同訓練預算及巢狀評估（`PREREG_S7_P2.md`）。
- P2 讀出為 P5 APP 外觀專家與兩個固定分數專家（折外 Phase 1 組合、B0）的欄級 gated mixture；不用 RR。
- P2 預登記的共同訓練配方：AdamW、lr `1e-3`、weight decay `1e-2`、10 epochs、每組每 epoch 256 個視窗、正例權重上限 50、每欄目標為 16 點標籤平均、gradient clip norm `1.0`、數值失敗同 seed 重跑一次、最後一個 epoch checkpoint、三種子 `(20261208, 20261209, 20261210)`。
- S6 W2-R 與 ALIGN 在本設計核對時尚無完整主要結果；W2-R 報告仍為 `ANALYSIS_PENDING`，ALIGN 報告仍以 W2-R 完成為啟動門檻。故本設計不把兩者寫成已支持的機制。
- 只讀盤點的 Phase 1 分數 store 有 272 個完整收據；261 個收據含 48 個視覺臂、11 個另含 H1/H2 與融合臂（338 臂），均標記未計官方指標。這是部分 store，不是完整 589 池結果，也不據此推算效能。
- P2 實作報告的最近記錄為 73/589 個 ID 有完整欄 token 收據、aggregate receipt 尚為 partial；其後狀態須於正式 preflight 重查。不得據此假設 P2 token 已全池完成。

### 1.2 當前不可主張

- 不把 P5 開發增益解讀成某一種讀出或損失的因果效應。
- 不把 path gate、RankNet 式 pairwise loss、reference matching 或 alignment 宣稱為首創。相關先例包括 Mixture-of-Experts／條件式路由、RankNet／Rank-SVM 與 anomaly-ranking、RegAD、InCTRL。
- 不以閘門權重、P-REF 遮蔽量、合成資料或預測分數變動代替自然任務增益。
- Phase 1/2 的 589 池是已曝光開發資料。五折只提供固定流程下的巢狀估計，不等於未曝光外部確認。

## 2. 與 P2 的公平比較契約

任何 P3 臂若要進正式比較，必須同時滿足：

1. **母體與切分相同**：589 IDs、S7-P1/P2 的 source-group 五折與共同有效集合；不另切 ID、不改折種子、不依結果排除組。
2. **固定專家相同**：每個外折只讀取「排除該折後選出的 Phase 1 組合」與 B0；全池最終模型使用全池選出的 Phase 1 最終組合。P2/P3 不得讀取全池最終選擇來替代外折專家。
3. **輸入相同**：同一份 P2 layer-12 `[n_views, 15, 896]` 欄 token、同一組 phase1 starts、同一組 P1/B0 欄級 rank-logit；新臂如需額外特徵，必須明確列為該臂唯一差異。
4. **訓練預算相同**：同三種子、10 epochs、每組每 epoch 256 windows、同有效 batch／optimizer steps、gradient clip norm `1.0`、同最後 epoch checkpoint與一次數值重試政策。所有臂的 seed 機率平均方法相同。只有 P3-RANK 可在同一批次上多算 pair loss，不得增抽訓練視窗或延長訓練。
5. **巢狀隔離相同**：外折 k 的 scaler、模型與訓練標籤只來自其他四折。外折標籤只交評估器；訓練介入或候選生成不得使用外折標籤。
6. **計分相同**：同 P2 point reconstruction、stitch、官方 S4 harness 與 TSB-AD v1.5 whole-series VUS-PR；分數有效性採共同 fail-closed 規則。
7. **參數上限**：P3 可訓練參數必須在 P2 的 ±10% 內。不得靠擴大 token backbone、額外 encoder 或更多訓練步數取得增益。

### P2 參數基準（由 frozen model 結構推導；正式執行須以參數計數器驗證）

P5 `APPPointModel` 為 515,201 個參數；P2 加上 128→32 context projection（4,128）及 166→64→3 gate（10,883），合計 **530,212** 個可訓練參數。允許區間為 **477,191–583,233**。

| 模組 | 參數計算 | 數量 |
|---|---:|---:|
| P5 APP | LayerNorm、896→128 projection、15×128 position、兩層 128-d Transformer、scalar head | 515,201 |
| context projection | 128→32 | 4,128 |
| P2 gate | 166→64→3 | 10,883 |
| **P2 合計** |  | **530,212** |

上述以 `APPPointModel` 的兩層、4-head、FFN 512 Transformer 結構計數。PyTorch 版本與 `count_parameters` 的實際計數須在合成測試收據中固定；若實數不同，所有 P3 臂的容量比例重新按實數計算，不能事後放寬 ±10%。

## 3. 三個候選讀出

### 3.1 P3-PATH：局部與上下文視覺證據的 path gate

**問題**：P2 把固定專家與一個上下文 APP 輸出混合，未區分「局部欄外觀」與「經欄間 Transformer 更新後的外觀」兩種視覺路徑。P3-PATH 對這兩種視覺證據分開路由，仍保留 P1/B0 分數路徑。

對每個 view 的 15 欄，使用 P2 相同輸入：

- `h = ReLU(APP.proj(APP.norm(token)))`，形狀 `[15,128]`。
- 局部外觀 logit `l_local = APP.head(h)`，不加位置／不經 Transformer。
- 上下文外觀 logit `l_ctx = APP(token)`，沿用 P2 APP 兩層 Transformer。
- 固定分數 `e = [logit_P1, logit_B0]`。
- gate 輸入仍為 `[h, context38]`，輸出維度由 3 改為 4，對 `[P1, B0, local, contextual]` 做欄級 softmax：
  `z = αP1·logit_P1 + αB0·logit_B0 + αlocal·l_local + αctx·l_ctx`。
- `APP.head` 在 local/context 路徑共用，不另加 head；其餘模型和 P2 相同。

**精確容量**：gate 最後一層從 64→3 改為 64→4，增加 `64+1=65` 個參數，總計 **530,277**（相對 P2 `+0.0123%`）。<br>
**額外輸入／encode**：零；讀取同一組 P1/B0 與欄 token，不需新 CLIP forward。<br>
**額外運算**：每 view 增加一次共享 scalar head；兩條視覺路徑共用既有參數。<br>
**診斷**：報各來源層的 local/context/P1/B0 權重分布、gate entropy 及路徑相同／退化比例；這些只作解釋，不是成功判準。

**風險／新意界線**：local 分支可能只放大噪聲或稀釋長程週期上下文；gate 可能塌縮成固定路由或以來源／序列統計作捷徑。softmax mixture／條件路由已有大量先例；可檢驗的新問題僅是「凍結視覺欄證據是否需要按局部與上下文路徑分配，且是否改善自然任務排序」。

### 3.2 P3-RANK：自然事件對難正常的 pairwise 排序目標（**建議主臂**）

**問題**：P2 的 BCE 以欄級平均標籤作 pointwise 目標；固定候選預算下，更直接的目標是使事件欄高於容易造成誤報的高分正常欄。

**模型與輸入**：完全沿用 P2，參數仍為 **530,212**；不新增特徵、token、reference bank 或 encoder pass。

**訓練折內 pair 建構（只在 train IDs 執行）**

1. 使用 P2 相同 16 點欄目標 `y_col ∈ [0,1]`。每個訓練 view 中 `y_col>0` 的欄為事件候選；`y_col=0` 的欄才是純正常候選。所有欄仍參與原 P2 BCE。
2. 事件 ID 由該訓練序列逐點標籤中連續正例區段定義。若一個 view 與多個事件相交，依各事件分開建 pair。某事件在該 view 的正欄取「與該事件重疊的正例點數最多」者；同分取較小欄索引。
3. 難正常欄只從同一訓練 view 的純正常欄選。取固定輸入分數 `max(logit_P1, logit_B0)` 最高者；同分取較小欄索引。若該 view 沒有純正常欄則不產生 pair。選擇依固定輸入分數而非 P3 當前輸出，避免動態挖掘改變訓練樣本分布。
4. 每 epoch 先依 P2 規則抽定各組 256 個 training windows。對每個有至少一個可配對 view 的事件，只從其抽中的可配對 views 選一個 pair：先對 `(ID, window_index, event_start)` 去重，再以固定 seed、epoch、ID、event start、window start 的 hash 排序，取第一個；若同一 view 被抽中多次，只把 pair 附到該 view 的第一個抽樣 occurrence。如此重疊 views 不會讓長事件重複加權。令 `G_pair` 為此 epoch 至少有一個 pair 的訓練組數，`E_g` 為組 g 的 pair 事件數；每個 pair 的權重為 `1/(G_pair × E_g)`。無有效 pair 的組仍保留 P2 BCE。
5. Pair 只來自該 epoch 既定的 256 windows/group 抽樣，不額外抽 view；pair map 可在該 epoch 的 batch 執行前由 training labels 建出。外折／測試標籤絕不參與 pair 生成、難正常選取、停止或模型選擇。

**損失（固定，不搜尋超參數）**

`L = L_P2_group_weighted_BCE + 0.25 × L_group_equal_pair`

`L_group_equal_pair` 是每個訓練組先對其 epoch 內有效事件 pair 平均、再對 `G_pair` 個有 pair 的組等權平均的
`softplus(1 − (z_event − z_hard_normal))`；margin 固定為 **1.0**，pair-loss 權重 `λ=0.25`。無有效 pair 時該項為 0。以 P2 同一 batch 的 `steps_per_epoch` 縮放方式累計 pair term。所有欄的 BCE、pos_weight、抽樣、optimizer、steps、seed 與 checkpoint 規則維持 P2。

**額外輸入／成本**：零新 encode、零參數、零額外訓練步數。每訓練 batch 額外對已輸出欄 logits 建 pair，複雜度為有效 pair 數；預期小於 P2 主體 Transformer 計算，但未有實測。正式開跑前以合成 labels/score shapes benchmark，報每 step 時間，不讀真實標籤。

**風險／新意界線**：標籤邊界或漏標會把真異常當 hard normal；高分正常未必是事件附近的因果 hard negative；事件等權可能提高短事件效用但傷害整體 VUS。RankNet、Rank-SVM、anomaly-ranking 與 event-aware loss 已有先例；方法新意最多是固定 P2 容量與輸入下，將訓練折內的自然事件—難正常排序與自然任務結果連結。不得寫成首創的排序損失。

### 3.3 P3-PAIR：條件式 reference/alignment 配對特徵

**啟動條件**：只有在 S6 ALIGN 完成、依其凍結規格通過完整 **AL1–AL4** 並判定 `ALIGN_SUPPORTED`，且 W2-R 的必要 fit/資料收據完整後，才考慮另寫具名 P3 修正案。若 ALIGN 只有 probe 增益、沒有自然任務增益，或 misalign 特異性／其他守衛不成立，不啟動。

**範圍說明**：S6 ALIGN 在 511 條的 full-patch token 上做匹配；P2 的 589 池預期輸入是 `[n_views,15,896]` 欄平均。以下 P3-PAIR 是欄 token 上的新配對特徵，不是 S6 ALIGN 的重現，也不直接重用其 511 池分數。

**候選定義（需在專屬修正案中凍結後才可實作）**

- Query 使用 P2 欄 token；reference bank 為同序列內、與 query 視窗起點相差至少 240 點的視窗。將合法 bank 依 start 排序，若多於 30 個，取 `linspace` 對應的 30 個索引（round-to-even）；合法 reference 少於 3 個時停用配對路徑。
- 對每個 query/reference 視窗對，使用 ALIGN 的原始訊號 lag estimator（不讀標籤）估位移；在該位移中心的 ±1 欄候選帶內，比較 L2-normalized 896 維欄 token cosine distance。每個 query 欄從最多 30×3 個候選中取距離最小的 **K=8** 個，以 `softmax(−distance/τ)` 平均，`τ=0.05`；只保留 lag confidence ≥0.05 的候選，若沒有候選通過則 mask 關閉配對路徑。
- 沿用 ALIGN 的信心門檻 **0.05**。低信心或缺少 reference 時，配對路徑 mask 關閉，剩餘 P2 gate 權重重新正規化；不得以標籤或事件位置補回配對。
- reference 可在 query 之前或之後，屬全序列 retrospective 自參照；本設計不主張因果／線上偵測。
- 特異性控制使用相同 bank、K、溫度、容量與配對步驟，但用 ALIGN 凍結的 `C-misalign` 位移控制及 seed `20261221`。此控制不能稱為完全無訊號負對照。
- 對每欄的 `h_q`、配對 reference `h_r`（同一 P2 128 維 token projection），建特徵 `[h_q, h_r, h_q−h_r, |h_q−h_r|]`；pair MLP 為 `512→64→128`（GELU），再用共享的 128→1 head 產生 `l_pair`。P2 固定兩專家與 APP 欄 logits 保留，gate 改為四路 `[P1,B0,APP,pair]`。

**精確容量**：pair MLP `41,152` + pair head `129` + gate 增量 `65`，合計新增 **41,346**，P3-PAIR 共 **571,558** 個參數（相對 P2 `+7.80%`，在 ±10% 內）。

**額外輸入／成本**

- 不需要重新執行 CLIP encoder；需使用相同 589 池 P2 欄 token與 raw series。若只能取得 S6 的 full-patch bank 而沒有 P2 欄 token，須依 S7-P2 完整 provenance 重新建 token 輸入，不能把 full-patch 特徵縮寫成「零成本重用」。
- 以 W2-R 511 序列、101,998 views、46,778,028,806 bytes 的 fp16 full-patch bank作比例參照，P2 欄 token約為其 `1/15`；再按 `589/511` 線性外推，約 **3.6 GB（3.35 GiB）**。這只是假設每 ID 平均 views 相同的容量估計，不是 589 池實測。
- `R=30` bank、15 欄、3 欄候選、896 維的相似度工作量約為 `O(Σ n_i × 30 × 15 × 3 × 896)` MAC；另有 lag estimation。預先做一個合成形狀 benchmark；候選索引只存最多 8 個 reference/欄及權重，不物化 full pair tensor。若要全快取 512 維 pair features，按同一粗略 118k-view 尺度約需 1.8 GB fp16，故預設不落盤。
- 相對 P2 每臂需 15 個外折 fits；若加入 misalign specificity arm則再加 15 個。最終全池模型各需 3 個 seed fits。

**風險／新意界線**：自參照 bank 可能被異常副本污染；受限欄 token會丟掉 15×15 patch 的 row 細節；lag/cosine 路徑可能受週期性及渲染相位影響。RegAD 已使用 feature registration，InCTRL 已使用 reference residual；只能主張在此凍結的同序列欄配對、錯位控制與自然任務契約下的增量，不能宣稱 alignment 或 reference residual 首創。

## 4. 推薦、go/no-go 與候選啟動次序

### 4.1 推薦：先檢查自然錯誤，再只登記一個 confirmatory 主臂

R12 §1.4 建議在增加讀出前，先用凍結 baseline 的自然錯誤拆解檢查：事件首個命中 rank、漏失事件、固定 1% 候選預算召回、誤報與事件共窗／非共窗、重複候選耗用的唯一時間點預算。該診斷只可回答是否有足夠的自然事件—難正常排序問題，不得用標籤構造部署輸入。

**P3-RANK go 條件**：HEADROOM／自然錯誤報告完整、錯誤族可由訓練時可用的既有 P1/B0 分數辨識，並在正式 P3 預登記前由主模型確認該診斷值得做一次固定排序試驗。不要以某一個外折或某分層的事後漂亮結果作啟動依據。由於該診斷可能已檢視 589 池標籤，即使 P3 採巢狀訓練，整體仍是「已曝光 DEV 上、經診斷引導的巢狀估計」，不能稱為獨立驗證。

未滿足 go 條件時，狀態寫 `P3_NO_GO_INSUFFICIENT_NATURAL_HEADROOM`，不訓練 P3，也不把它當作 P3 方法失敗。

### 4.2 候選選擇規則

- 預設只把 **P3-RANK** 登記為 confirmatory 主臂；P3-PATH 作為明確標記的 secondary mechanism/architecture arm，是否同輪執行須在任何 P3 候選指標前決定。
- P3-PAIR 須另滿足 §3.3 的 ALIGN gate，並另寫修正案；不可因 P3-RANK/PATH 結果未達標而事後追加。
- 若一輪執行兩個以上 P3 臂，所有 `P3臂−P2` 的主要 p 值使用 Holm 校正；不得看過輸出後選最好的一臂稱為預先指定主結果。
- 不得以 Phase 1 未來候選指標、P2 外折結果或 P3 pilot 分數調整 `λ`、margin、難正常選取規則、path 結構、K、τ 或容量。

## 5. 預登記結果框架（建議；執行前須定稿）

### 5.1 主要 estimand 與統計

- **主要比較**：唯一 confirmatory P3 臂 − P2，在同一 589 池、同一外折測試 ID 上的 paired official VUS-PR 差。
- **單位／彙總**：每條序列算官方 VUS-PR，組內先平均，再作 source-group 等權平均；五個固定外折的 OOF 預測合併後估計。bootstrap 以組重抽 10,000 次，seed 固定為 `202712110701`（沿用 P2 主比較）。
- **分層守衛**：UCR、TSB-MULTI、TSB-SINGLE。另報逐外折、三種子、各層與全體數值。外折估計的 CI 是固定折／固定 cohort 的條件性估計。
- **多重比較**：若多個 P3 臂都被納入確認性主張，對 `P3臂−P2` 的 family 使用 Holm；每個臂的雙尾 raw p 值由 paired group-bootstrap 的中心化差值計算：`p=(1 + #{|Δ_b−Δ_hat| ≥ |Δ_hat|})/(B+1)`，再做 Holm；同時報各臂 percentile 95% CI。若只執行主臂，無跨 P3 臂校正。

### 5.2 建議判定（與 P2 門檻對齊並直接比較 P3−P2）

判定優先序：資料／指標 fail-closed → `P3_HARMFUL` → `P3_EFFECTIVE` → `P3_POSITIVE_SMALL` → `P3_NO_GAIN`。

| 判定 | 建議條件 |
|---|---|
| `P3_EFFECTIVE` | 全體 `P3−P2 ≥ +0.02`、組級 CI 下界 > 0；UCR 點估 ≥ −0.02 且 CI 下界 > −0.05；MULTI 與 SINGLE 點估皆 ≥ −0.03。多臂時主要比較須通過 Holm 校正。 |
| `P3_POSITIVE_SMALL` | P3−P2 CI 下界 > 0，但未達以上全部條件；多臂時主要比較亦須通過 Holm 校正，否則不宣稱有家族錯誤率控制下的正增益。 |
| `P3_NO_GAIN` | P3−P2 CI 包含 0，或多臂時名目正向但主要比較未通過 Holm。此判定不代表等效。 |
| `P3_HARMFUL` | 全體 CI 上界 < 0，或 UCR CI 上界 < −0.05；多臂時全體主要比較須通過 Holm 校正。 |

任一缺層、NaN/Inf、空組、非有限 CI 端點或共同有效集合不符，都在分類前報錯，不得落入 `P3_POSITIVE_SMALL`。

除主要比較外必報 `P3−B0`、`P3−P1`，以及 AP、1% 固定候選預算事件召回、長事件覆蓋、逐種子／逐外折結果。這些不改主要判定；不因次要指標事後升級。

### 5.3 跨域／EDB 守衛

- 對 P3-RANK/PATH，按 P2 已曝光的 INCART D-B 評估程序報 P3−P2，事前固定點估守衛 `≥ −0.02`。這不是外部確認，也不作正式非劣性檢定。
- P3-PAIR 同樣需明確記錄是否適用該 D-B 程序；若輸入或模型契約不相容，不得假裝完成守衛。
- 現行 `PREREG_S7_EDB.md` S7-EDB-A6 的系統選擇表只含 P2 與 P1。即使 P3 在 DEV 達標，也**不自動取得 EDB 資格**。在任何 EDB 分數／解封之前，須另寫具名修正案定義 P3 eligibility、P3−B0 與 P3−P2 門檻、INCART/UCR guards、凍結系統及唯一選擇順序；否則照現行 A6 決策，或停止，不可事後挑臂。

## 6. P2 pipeline 接線規格

正式實作只能新增於 `stage7/agents/S7_P3/`，不可改動 `PREREG_*`、`S7_P1/` 或 `S7_P2/`。P3 runner 應以唯讀 import/adapter 接入 P2，並固定：

1. 沿用 P2 token aggregate receipt、Phase 1 result SHA、P1/B0 fold-source binding、outer-fold assignments、context stats receipt、scaler fit IDs 及 starts hash；每個 P3 output 另記 P3 code/config SHA。
2. 在正式資料 loader 中，將外折 labels 從模型訓練函式參數中隔離；只向該折 metric adapter 提供外折 labels。
3. Path arm只更換 `P2EGRModel` 的 gate 輸出與 local path；rank arm只替換 loss wrapper；pair arm只增加獨立 reference-feature adapter。其餘 P2 sampling、optimizer、stitch、checkpoint、inference、seed averaging 不複製改寫。
4. 合成測試至少驗證：參數量與 ±10% 容量界線、同輸入時固定專家欄位順序、P3-PATH 權重正規化、P3-RANK 的測試標籤置換不改變訓練樣本／權重／checkpoint、事件權重不受事件長度或重疊 views 重複放大、P3-PAIR 的低信心 mask／錯位 control／候選 tie-break、NaN fail-closed。
5. 測試資料只用人工合成的 signal/token/labels；合成 smoke 可檢查計算與耗時，不可用來選超參數或聲稱任務效能。
6. 先產生逐折的訓練 input identity receipt，確認除指定 loss/branch 外與 P2 完全一致；再啟動正式 fit。若任何外折訓練讀到自己的測試標籤，整個 run 作廢且保留收據。

## 7. 資源、儲存與執行安全

| 臂 | 新 encoder forwards | P2 輸入儲存 | 新參數 | OOF fit 數（3 seeds） | 額外工作 |
|---|---:|---|---:|---:|---|
| P3-PATH | 0 | 0；共用 P2 token/分數 | +65（+0.0123%） | 15 | 同 batch 多算 local head |
| P3-RANK | 0 | 0；共用 P2 token/分數 | 0 | 15 | 同訓練 steps 計 pair loss |
| P3-PAIR | 0（以 P2 欄 token 實作） | 共用 P2 token；約 3.6 GB 全池 rough estimate | +41,346（+7.80%） | 15；misalign 再 +15 | 589 ID 上 reference/lag 配對與候選快取 |

每臂若需全池 final model，另有 3 個 fits；P3-PAIR 若連同 misalign control，共計 30 個 OOF fits + 6 個 final fits。其他兩臂同理，每臂 15+3 fits。

- 訓練步數／每 fit GPU 時間不得高於 P2 recipe；PATH/RANK 只有小量額外運算，但應以合成 batch benchmark 實測。
- P3-PAIR 的 `R=30`、`K=8` 計算量只按視窗數量級估算，長序列會主導成本；preflight 要分層報每 ID 的 window 數、候選數、lag time、similarity time、峰值 RAM/VRAM 與快取大小。未通過資源上限時停下，不改 R/K 以求跑完。
- P2 欄 token 容量估算來自 W2-R 的 511 條／101,998 views fp16 full-patch store，依 `15/225` 欄數比與 `589/511` ID 比例推導。實際 windows 數與 token 收據尚需從正式 store 核實；不得把此估算寫成實測。
- P3 訓練不得搶用 Phase 1 encode 佔用的 kuo GPU slot。只有在 Phase 1/P2 pipeline 明確釋出或 ledger 核准的 lab/lab2 資源後執行；沿用共享 slot、GPU fraction、RAM、PID 與 owner-record 守衛。絕不終止其他人的程序。若無安全資源，排程延後，不降低隔離或記錄標準。

## 8. 文獻與可主張的新意界線

| P3 方向 | 相鄰先例 | 不能主張 | 最多可檢驗的本研究問題 |
|---|---|---|---|
| P3-PATH | Mixture-of-Experts、conditional routing、P2 自身 gated readout | 新的 gating / MoE 原理 | 局部與上下文視覺輸出分路後，在固定 P2 容量與自然事件池上是否有任務增益 |
| P3-RANK | RankNet、Rank-SVM、anomaly-ranking、event-aware scoring/loss | pairwise ranking 首創或一般化的事件損失 | 以訓練折自然事件對高分純正常欄的固定排序目標，是否提升同折外的自然 VUS-PR／候選預算事件召回 |
| P3-PAIR | RegAD feature registration、InCTRL reference/residual | aligned matching、reference residual 首創 | 在同序列自參照、凍結 ViT4TS++ 欄 token及錯位配對對照下，正確配對是否有自然任務增量 |

所有主張限於已曝光 589 DEV 的巢狀估計。若沒有通過 `P3_EFFECTIVE`，或只有機制／次要指標改善，論文不得稱自然任務方法增益。若通過，表述仍須揭露已曝光資料、監督標籤及資料族守衛；不外推至未見來源。

## 9. 開跑前 checklist

- [ ] 此設計轉為具名、版本化正式預登記；執行臂、主臂、bootstrap、Holm family、指標、門檻與修正案時間點先凍結。
- [ ] 589-ID P2 token aggregate 完整，P1 選擇 result SHA、折外 inputs、scores、context 與 token starts/provenance 均驗證。
- [ ] 自然錯誤／headroom 診斷結束並產生書面 go/no-go；沒有以其標籤輸出訓練模型或調超參數。
- [ ] P3 synthetic tests 與 parameter-count receipt 通過；不含真實 label、score、GPU training。
- [ ] 端到端合成巢狀測試證明外折 label isolation；正式 train entrypoint 無法載入 test labels。
- [ ] P3-PAIR 僅在 ALIGN `ALIGN_SUPPORTED` 且 W2-R/ALIGN 收據 complete 後另案審查；否則明確標記 `NOT_RUN`。
- [ ] ledger／GPU／RAM／PID gate 可用；不影響 Phase 1 encode，不終止其他程序。
- [ ] 獨立唯讀程式審查通過後才可計算 P3 指標；不將靜態設計或合成 smoke 描述成正式結果。

## 參考文件

- `stage7/PREREG_S7_P2.md`、`stage7/agents/S7_P2/p2_model.py`、`p2_data.py`、`p2_pipeline.py`
- `stage7/PREREG_S7.md`、`stage7/PREREG_S7_EDB.md`（特別是 S7-EDB-A6）
- `stage5/reviews/S5_REVIEW_R12.md` §1.4、§7
- `stage6/PREREG_W2.md`、`stage6/PREREG_ALIGN.md`、`stage6/agents/S6_W2R/S6_W2R_REPORT.md`、`stage6/agents/S6_ALIGN/S6_ALIGN_REPORT.md`
- 相關文獻：Burges et al., *Learning to Rank using Gradient Descent* (RankNet, 2005)；*A Rank-SVM Approach to Anomaly Detection* (2014)；Huang et al., *Registration Based Few-Shot Anomaly Detection* (RegAD, ECCV 2022)；InCTRL (2024)。
