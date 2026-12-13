# PR #104：R11 獨立增量審查

> 來源：Owner 以網頁版 GPT 對 commit `b65a589` 所做的獨立增量審查（R11），2026-12-11 以檔案轉交主模型（`PR104_R11_delta_review_b65a589_zh_TW.md`）。原文未改。

**審查版本：`b65a58933a004a2d05268c885424adf803920333`**  
**比較基準：R10，`974e2e9`；日期：2026-12-11（Asia/Taipei）**  
**請求：[PR 留言 7592556553](https://github.com/kuo1234/time-series-research-discovery/pull/104#issuecomment-7592556553)**

## 總判決

**【中】【推論】**新增工件與主要統計可重現，P5 停止判定不變。證據支持受控的非局部分數效應、副本遮蔽及其與 PCW 幾何的交互；尚未乾淨識別有用週期 context、純局部機制或直接 attention 占比。W2 可完成既定探索。Stage 7 候選指標與 EDB 解封前，須補齊實際輸入綁定、契約排除接線及完整門禁。

## 範圍與證據標記

- 本報告只審 R10 之後的新增與變更。以下相對路徑一律以 `research/core_synthesis_2026_12_02/` 為根，行號對應上述固定 commit；不把後續 HEAD 當成本次版本。
- 【事實】表示已核對提交的程式、文件、CSV／JSON，或以純數值、合成 fixture 驗證；【推論】表示從這些證據提出的識別判斷、解釋或建議。「作者執行紀錄」與「本次獨立重算」另外區分。
- 【嚴重】表示會改變主要科學結論，或必須在指標解鎖／外部解封前排除的實作缺口；不表示已證實資料洩漏或研究不端。【中】表示實質限制、契約歧義或需收斂主張；【輕】表示修復確認、文件同步或局部問題。
- 審查未執行研究模型、訓練、encode、真實候選指標或解封；未讀 EDB 原始波形、原始標註或封存標籤。沒有修改 GitHub、發布 review、留言或 merge。W2-R／W2-Q 與 Stage 7 尚無結果的部分，只審設計、已提交實作與解鎖條件。
- 這一輪的「數字可重現」是從已提交逐組／逐序列工件重建統計，不是從原始訊號重跑整個模型。修正版 key-block 缺逐組分數，E2 只有摘要可用，兩者的核驗範圍在 §3、§4、§13 明列。

---

## 1. W1b′：識別了什麼，仍未識別什麼？

### R11-1A【輕】【事實】計分 patch 像素不一致的舊問題確實修好了

新版 donor 為 `[80,160)`，crossfade 在 `[80,84)`、`[156,160)`；計分區 `[104,136)` 的讀出只使用第 6–8 欄，其整個像素支援 `[96,144)` 被逐位元檢查。新週期契約要求 `30 < P < 240`、嚴格局部 ACF 極大、`ACF(P) ≥ .5`、半週期 ACF 非正。13 個入選組的像素／渲染檢查都通過。因此，不應把 R10「讀出直接含會改變的拼接像素」原封不動重複列為本版錯誤。

**來源：**`stage6/agents/S6_E1/e1_probes.py:61,110,181,207,261`；`stage6/STAGE6_PLAN_DRAFT.md:378,431–437`；`stage6/agents/S6_E1/results/S6_E1_W1bp_precount.json` 的 `groups[*].primary`、`pixel_check_pass`、`material_class`。

### R11-1B【嚴重】【推論】非局部敏感性成立，但「遠端週期 context 的有用性」仍未乾淨識別

從標準 CLIP、pipeline 契約的逐組值重算如下。這裡使用 `summary_w1bp` 對應的排序與 bootstrap；主 JSON 的另一個 `w1bp.primary.estimates` 分支因排序／隨機數使用不同，第一列 CI 為 `[1.605198,3.463984]`，均值相同，不能混成兩次獨立驗證。

| 子集與統計量 | 重算均值（z） | 95% 組級 CI | 原始分數均值 | 正／負組數 |
|---|---:|---|---:|---:|
| 13 組 `C_ctx′` | 2.529409 | [1.586162, 3.466277] | .03011598 | 12／1 |
| 13 組 `C_ctx′_mask` | .371051 | [.174946, .583012] | .00444025 | 11／2 |
| 13 組兩者之差 | 2.158359 | [1.378400, 2.941682] | .02567573 | 11／2 |
| 7 組 `C_ctx′` | 1.597659 | [.542920, 2.688658] | .01815885 | 6／1 |
| 7 組兩者之差 | 1.443571 | [.499853, 2.489264] | .01556462 | 5／2 |

接縫的局部 raw-patch kNN AUC，13 組左／右為 **.899408／.900888**；即使只用 7 個接縫品質合格組，仍為 **.908163／.862245**。計分欄 local48 的 AUC=.5、對比為 0，是像素相同所保證的負對照，不能推出 patch 外沒有可利用的接縫線索。

遮罩保留 `[60,180)`，包含兩個接縫及近端 context；其餘部分以**各 view 自己的均值**填補。這個操作同時改變遠端波形、邊界與相對正常記憶的分布。遠處圖樣可能調制接縫如何被解讀，因此「均值效應衰減約 85%」並不把接縫中介排除。13 組的弱相關也不能識別中介路徑，遮罩後的平均效應本身仍非零。

**可寫的最強句子：**

> 在所選週期背景的人工拼接中，局部計分 patch 的輸入像素相同，patch 外的排列仍會改變其分數；將遠處波形替換為 view 均值會大幅降低這個相容性對比。此實驗尚未分離週期規則、接縫不連續及兩者交互，也未證明這種敏感性提升自然異常判斷。

`STAGE6_LOG.md:88–89` 的「主要效應來自遠端 context」「識別問題大致解決」應縮小為：**像素支援問題已解決，語義與中介識別只部分改善。**既有 `FULL_W2_Q` 分流可按修正後契約保留；分流通過本身不會補足探針有效性。

**來源：**`stage6/agents/S6_E1/results/S6_E1_scores_analysis.json` 的 `analysis.pipeline.a.summary_w1bp`、`analysis.pipeline.a.w1bp.primary.groups[*].local_cell_scores`、`analysis.pipeline.a.w1bp.seam_sensitivity.primary.groups`；`stage6/agents/S6_W0/w1_probes.py:264`；`stage6/agents/S6_E1/e1_probes.py:69,301,350`；`stage6/STAGE6_PLAN_DRAFT.md:452`。

### R11-1C【中】【推論】7→13 的修改有揭露，但改變了品質契約；負例應完整保留

S6-A8 清楚記錄：先看到幾何／品質計數只剩 7 組，才把主要子集改為 13 組，7 組改作同號敏感度。沒有證據可把它指控為「看到效應後挑組」；但它確實是依可行性回饋調整入選條件。接縫移出直接讀出，並不等於接縫不再影響 context，因此不能拿此點作為語義識別已完成的理由。這是已曝光素材上的修正版探索，不是一次全新獨立確認。

`P=37` 的 `Gdfbacc53f195`：`C_ctx′=−.329871`、mask=`−.163369`、差=`−.166502`，也在 7 組子集中。保留這個負例是正確處理；不能事後提高最小週期把它刪掉。另一個 `P=35` 組的對比為 `+.496195`，也不支持直接歸納成「短週期必然失敗」。

13 組為 UCR 9、MULTI 4。事後按族描述，均值分別為 **2.248392、3.161697**；所以是估計母體偏向 UCR，而非已證明正效應只由 UCR 驅動。4 個 MULTI 組仍不足支持跨族普遍性。

最有價值的小型有效性補充是：**固定接縫及近端訊號，再交叉改遠端相位／規律；另匹配 mask 邊界與填充值。**若無法構造，應沿用「拼接 context 敏感性」名稱，避免把它當成有用 context 的真值。

**來源：**`stage6/STAGE6_PLAN_DRAFT.md:431–437`；`stage6/agents/S6_E1/results/S6_E1_scores_analysis.json` 的 `analysis.pipeline.a.w1bp.primary.groups` 中上述 `group_id`、`period`、`c_ctx`、`c_ctx_mask`；`S6_E1_W1bp_precount.json.groups[*].material_class`。

## 2. E1：residual 是有效作用點，但目前識別的是管線交互

### R11-2A【輕】【事實】末層分解比 R10 完整，數值可重現

已提交的 a–f 確實區分：標準、移除 residual、移除 FFN、兩者皆移除、加入 q-q 的 ClearCLIP 實作，以及只改 q-q。前 11 層共享；b 並非誤刪所有 skip。e 與額外 `e_proj` 的投影差異有揭露，d 仍應稱部分末層刪除，不能倒寫成完整 ClearCLIP。

| 變體／契約 | 正常 ΔQ，raw | 弱目標 ΔR，raw | `C_ctx′`，raw |
|---|---:|---:|---:|
| a 標準 | .01310443 | −.02792404 | .03011598 |
| b，pipeline | .00665946 | −.06601234 | .00566775 |
| c，pipeline | .01370702 | −.02872830 | .03095538 |
| d，pipeline | .00579607 | −.07377395 | .00537748 |
| e，pipeline | .01103659 | −.04797130 | .01664462 |
| f，pipeline | .01340494 | −.02616073 | .03076489 |
| b，固定 a-PCW | .01249588 | −.00221391 | .01944549 |
| d，固定 a-PCW | .01211474 | −.00231096 | .01760292 |

**來源：**`stage6/agents/S6_E1/e1_variants.py:52,287,324,362,432`；`stage6/agents/S6_E1/results/S6_E1_scores_analysis.json` 的 `analysis.{pipeline,attribution}.{a…f}.w1a.targets.*.groups[*].raw_scores`、`w1bp.primary.groups[*]`。上表由逐組原始分數／差值重算，不是從日誌四捨五入值反推。

### R11-2B【嚴重】【推論】「幾乎完全來自 residual／變純局部」超過現有證據；PCW 交互是核心結果

用 2×2 因子對比定義 residual 移除主效應：

\[
E_R=\tfrac12\{(b-a)+(d-c)\}.
\]

| 原始尺度的 residual 主效應 | 各變體重擬 PCW（pipeline） | 固定標準 a-PCW（attribution） |
|---|---|---|
| 正常 ΔQ | −.00717796 [−.01074082, −.00394597] | −.00220339 [−.00479291, +.00022021] |
| 弱目標 ΔR | **−.04156698 [−.05307528, −.03008222]** | **+.01566345 [.01213497, .01952172]** |
| `C_ctx′` | −.02501307 [−.03565105, −.01456565] | −.01319467 [−.01966929, −.00696508] |

弱 ΔR 的方向反轉，而且固定 a-PCW 下 **40/40 組主效應為正**。這不是換 z 分母才出現的假象，raw 距離已反轉。因此，目前可以歸因的是「末層刪除與其後 centering／whitening／近鄰選擇共同構成的管線效應」，還不能說刪除 residual 本身必然增加遮蔽。

固定 a-PCW 也不是無偏的純表示真值：把均值／協方差不同的變體送進標準變體的轉換，可能引入共同偏移、改變 cosine 角度。兩個契約估計不同介入，應並列，不能挑一個作真正機制、把另一個降成不相干敏感度。

最小控制不需要大規模重訓：在既有 token 上，對 a／b／d 交叉檢查「無 PCW、只位置置中、共享／自有 covariance」，把均值來源與 covariance 來源分開；維持相同 cosine normalization，記錄置中前後／白化後的 norm、角度、有效 rank、copy-v-clean 距離間隔。**單純在最終 cosine 前對整個向量乘正數，會被 L2 normalization 抵銷**，不能只用 norm 變化當解釋；置中前的尺度及 covariance 改變則確實可能改方向。

`STAGE6_LOG.md:101–104` 應改成：「在自有 PCW 管線中，所測取捨主要隨 residual 移除出現；固定標準 PCW 時 R 效應方向不同，顯示表示與前處理幾何有重要交互。」移除末層 residual 也沒有消除前 11 層的全域混合，**不是純局部 token 的操作性定義**。

**來源：**`stage6/agents/S6_E1/results/S6_E1_scores_analysis.json` 的 `paired_contrasts.{pipeline,attribution}.w1a.residual_main_effect`、`w1bp_primary.residual_main_effect`；`stage6/agents/S6_E1/e1_scoring.py:139–149,200–219`；`e1_variants.py:324–338,362`；`stage6/STAGE6_LOG.md:101–104`。

### R11-2C【中】【事實】69%→98–99% 是最近「參考視窗」的槽位身分，不是異常 patch 匹配率

| 變體 | pipeline 最近副本窗比例 | 固定 a-PCW 最近副本窗比例 |
|---|---:|---:|
| a | .687778 | .687778 |
| b | .977778 | .358333 |
| c | .698333 | .435556 |
| d | .991667 | .400556 |
| e | .864444 | .410556 |
| f | .681111 | .501111 |

這個統計對第 6–8 欄全部 15 列、共 45 個 query patch 等權計算；每個 reference window 內又對全部 225 個 patch 找最佳匹配。程式確認的是**獲勝 reference window 是否屬於副本槽**，沒有追蹤獲勝 patch 是否位於副本事件形狀，也沒有按 P-only 讀出的 top-row 貢獻加權。

因此，這支持「副本槽在該管線中更常吸引近鄰」，不直接測量局部性，也不足以把「異常圖形本身被認成正常」當已確認的中介機制。建議補保存實際 argmax patch 座標、讀出權重，以及 copy 與 clean 最近距離間隔；先作描述性分析，不另挑最有利 patch 子集當主要終點。

**來源：**`stage6/agents/S6_E1/e1_scoring.py:185–208,233–246`；`stage6/agents/S6_E1/results/S6_E1_scores_analysis.json.nearest_reference_identity_w1a` 中各 `variant|contract` 的 `weak.arms.B.k1_similar_slot_fraction`。上表為 40 組等權重算。

### R11-2D【中】【推論】q-q 的交互只能歸於已測的共同刪除配置

`(e−d)−(f−a)` 排零，支持 affinity 的效果依末層配置而異。但 e−d 發生在 **residual 與 FFN 都已移除**的條件，尚未單獨識別「只有 residual 移除才使 affinity 生效」。f−a 接近零亦不是等效性證明；固定 a-PCW 下正常 ΔQ 的 f−a 為約 `+.00619549`，也不近零。

目前先修正 `STAGE6_LOG.md:102` 為「affinity 效果依所測刪除配置與 PCW 契約而異」即可。只有要主張 residual 特定交互時，才需要補 q-q 下的 b／c 格，不必為字面完整性立刻開整套架構搜尋。

**來源：**`stage6/agents/S6_E1/e1_analysis.py:372–403`；`S6_E1_scores_analysis.json.paired_contrasts` 的 `affinity_x_removal_interaction`、`f-a`；`stage6/STAGE6_LOG.md:102`。

## 3. Key-block、跨骨幹與 W3

### R11-3A【輕】【事實】CLS 修正落地；必須讀修正版 JSON

目前 `KB_TARGET=(target_only,none)` 只切第 6–8 欄 patch query 對尖峰欄 key 的邊，CLS query／key 不切，且在 12 層都套用。舊 CLS-block 結果有保留，這是正確的修正紀錄。

但 `S6_E1_scores_analysis.json.key_block` 中的同名 `KB_TARGET` 仍是舊輸出。正式圖表應明確改讀 **`S6_E1_keyblock_target_fixed.json`**，或另外產生只含修正版的版本化分析入口，避免日後自動整理時把舊數字帶回來。`KB_S2_ALL` 的零 ΔQ 是隔離設計的 sanity check，不是額外一個獨立機制發現。

**來源：**`stage6/agents/S6_E1/e1_variants.py:171–229,432–438`；`stage6/agents/S6_E1/results/S6_E1_keyblock_target_fixed.json.conditions`、`backbones.*.conditions.KB_TARGET.scope_cls_mode`；`stage6/agents/S6_E1/S6_E1_REPORT.md` §9.4、§10.2。

### R11-3B【嚴重】【推論】介入縮減不能當自然 halo 的直接／間接占比

按已提交摘要重算：

\[
\text{特異縮減}=\frac{\overline{\Delta Q}_{\mathrm{control}}-\overline{\Delta Q}_{\mathrm{spike\ block}}}{\overline{\Delta Q}_{\mathrm{unblocked}}}.
\]

| 骨幹／目標，query-only | 特異縮減（重算） | 95% CI（提交摘要；未獨立重算） |
|---|---:|---|
| CLIP，正常 | .387866 | [.289223, .502083] |
| CLIP，弱 | .489050 | [.299302, .665193] |
| DINO，正常 | .293342 | [.135744, .437324] |
| DINO，弱 | .419442 | [.200522, .638529] |
| 隨機 ViT seed 13，正常 | −.036814 | [−.717709, .225294] |
| 隨機 ViT seed 13，弱 | −.460367 | [−2.912572, .117194] |

未扣控制的正常目標縮減約為 CLIP .541、DINO .449；扣控制後則為 .388、.293。日誌「約一半／其餘 40–55%」混用了這兩種量。

更根本的限制是：切 attention 邊會重新正規化 softmax，並改變後續層輸入；直接與間接路徑可能交互、補償或抵銷。因此這是**特定刪邊介入對整個計分管線的總效應**，不是原網路自然傳遞的可加份額。介入後剩下 ΔQ，與保留的多跳路徑相容，但不能量成原本固定百分比的間接效果。

隨機 seed 的 CI 很寬，沒有確立特異下降不等於直接效果恰為零。也沒有同一架構多個 seed、預訓練前後的配對設計，可支持「預訓練使一半效果轉為直接傳遞」。

**建議替換句：**在兩個所測預訓練 checkpoint，刪除計分 patch 對尖峰欄的 attention 邊，比同欄數控制更降低 ΔQ；同一介入在單一隨機初始化上未確立特異下降。介入後仍有分數差，與保留的間接路徑相容。

**來源：**`stage6/STAGE6_LOG.md:106–117`；`stage6/agents/S6_E1/e1_variants.py:272–320`；`e1_analysis.py:521–627`；`S6_E1_keyblock_target_fixed.json.backbones.*.conditions.KB_TARGET.versions.query_only.report.specific_reduction`。本次核對的點比值最大誤差 `1.11×10⁻¹⁶`；修正版沒有逐組 block 分數，不能聲稱獨立重建其 CI。

### R11-3C【中】【推論】K=8 與比值閘門適合作探索護欄，尚不足排除位置混淆或建立非劣性

8 套控制互異、固定種子、欄數相同，並避開尖峰與計分欄；程式實作與修正案一致。但控制未匹配相對距離、左右位置、原 attention 質量或波形能量。8 是控制抽樣數，不是 8 倍獨立來源組；現有 bootstrap 只重抽 40 組，條件化於這 8 套控制。

未阻擋 ΔQ 的 CI 下界 >0，能避免分母跨零時硬解讀比值，不能讓寬區間自動變精確。最低成本補充是位置／距離／左右分層控制，或可行時窮舉剩餘欄；再做既有第二個隨機 seed 的相同介入。若不補，限縮存在性與介入主張即可，不必要求所有研究等待無限骨幹掃描。

另外，「弱 ΔR 變化不到 6%」只有點估計：CLIP 相對控制的額外遮蔽為 `−.00155435`，約原遮蔽量 **5.57%**，比值 CI 對應約 **2.67%–9.00%** 加重；相對未阻擋的 `spike−none=−.00065066`，CI 則含零。兩種對照不能互換。未預定實用 margin，不支持「不實質加重」或非劣性已成立。

**來源：**`stage6/agents/S6_E1/e1_variants.py:137–168`；`e1_analysis.py:543–575,674–696`；`stage6/STAGE6_PLAN_DRAFT.md:438–455`；修正版 JSON 上述 `specific_reduction.weak_dr`；`stage6/STAGE6_LOG.md:116`。

### R11-3D【中】【推論】跨骨幹支持存在命題；W3 支持所測預訓練管線的價值，沒有證明 CLIP 特有或等效

跨骨幹事後 CI 正確對齊 40 組，兩個隨機 seed 先在組內平均，沒有擴張樣本量。本次重算相關 80 個估計／差值 CI 均吻合。

- 隨機 ViT 兩 seed 平均正常 ΔQ=`1.145969`，CI 排零；相對 CLIP 的差=`−.212402`，CI 約 `[−.866,+.554]`。可反證「預訓練是 halo 存在的必要條件」，不能推成幅度等效或所有 ViT 都如此。
- 弱 ΔR 的 random-mean−CLIP=`+2.921669 [1.887142,4.031019]`；raw 距離差約 `+.02106 [.01364,.02858]`，支持這批設定中隨機模型遮蔽較弱，並非只有各自 z 尺度所致。
- DINO−CLIP 弱 ΔR 的 CI 含零，沒有建立兩者差異；同樣不等於等效。raw patch 的 ΔQ=0 是局部表徵建構結果，不能代表所有非 ViT 方法。

W3 的 18 個比較亦全部重現。原生契約下，CLIP−DINO 的 **AP=`−.010116 [−.064502,.046766]`**、**recall@1%=`−.014848 [−.067110,.028220]`**，VUS=`+.046827 [.006183,.095063]`。共同契約也只有 VUS 差確立。CLIP 對 random／raw 的三個指標、兩種契約皆正，可支持所測預訓練管線的實用價值；不能寫成 CLIP 全面勝 DINO、語言對齊的獨有貢獻，或經多重比較校正的確認結論。

**來源：**`stage6/agents/S6_W1/results/S6_W1_cross_backbone_descriptive.json.methods.*.w1a.*.group_effects`；`S6_W1_cross_backbone_posthoc_ci.json.target_estimates`、`paired_differences`、`bootstrap`；`stage6/agents/S6_W3/results/S6_W3_scores_analysis.json.groups[*].contracts`、`paired_primary_comparisons`；`stage6/agents/S6_W1/S6_W1_REPORT.md:239–268,354–396`。

## 4. E2 延後與 W2 結果前應固定的解讀

### R11-4A【中】【推論】停止這一族 E2 生成器合理；「不可行」必須限定在已探索設計

v3 已把 E2 的設計分析與 W2-R 真實標籤實驗分開，並明說不是不可能性結果。新宿主綁定審計又從已提交 6 個 final decoy JSON 得到：**frozen primary 同分布與留出同時 ≥.75 的條件為 0/6**。按自己先寫的 gate 停止，不寫成 E2 成功，是合理處理。

以 `decoy_f1.0_null` 為例，frozen primary 同分布 `.702489`、留出 `.776400`；aligned 為 `.905644`、`.854489`。但同一 primary 的**配對內**辨識為 `.993333／.980000`，遠高於跨池 pooled AUC。這顯示跨配對尺度／校準異質性也是可能瓶頸，不能只推論成 token 丟掉訊息。固定 oracle 是一個已達成的統計量，其效能是可達性的下界，並非任意讀出器的上界。

「留出」是此生成器的留出參數族，不是新自然資料庫。decoy、對齊旗標、抽樣方案是在前面結果之後加入，約 30 個條件／特徵組、單一 seed 宇宙，且 gate 2 正式程序未執行；後來 LR／GBM 是 300 池的描述性審計。這些揭露值得保留，不宜把跨像素代理、CLIP、不同生成器版本合併成普遍的訊號與捷徑不可兼得定律。

**來源：**`stage6/PREREG_W2.md:164–180`；`stage6/agents/S6_E2_DESIGN/E2_HOST_BINDING_FEASIBILITY.md:365–443`；`results2_lab/clip_decoy_f1.0_null_eval.json.frozen.g1`；其餘五個同族 JSON 的 `gate1_pass_frozen`。本次重算 gate 邏輯與摘要差值，沒有逐池分數可獨立重建 AUC／CI。

### R11-4B【中】【事實】host-binding oracle 並非完整重現 W2-R 的 K=8 配對輸入

`hb2_geom.py` 的 primary oracle 對每個參考窗先取最佳 patch，然後用**已知副本旗標排除全部副本窗**，對其餘參考殘差平均。這裡沒有執行 K=8、240 點貪婪去重；`greedy_select` 用在其他特徵，沒有接進 `oracle_scores`。aligned oracle 同樣排除副本，另使用已知事件欄位／同列位移。PCW 又是在 50 對校準素材上凍結，W2-R 則是序列內估計。

**【推論】**對齊與跨位置最佳匹配的差，確實提示「不受約束的 argmax 可能丟失時間對應」，但這是條件式 oracle 診斷，不能當成完整 W2-R 輸入資訊上限，更不能拿 gate 1 未過預先判 W2-R 必敗。`STAGE6_LOG.md:72–74` 應補這個契約差異。`.79–.91` 也應保留備忘錄原本的 `f≥.75` 限定；全部 6 個 frozen 條件 aligned 值實際約為 `.706–.906`。

若日後重啟 E2，先在**相同視窗選取、相同 copy 保留規則、相同 PCW、相同讀出支援**下比較對齊。無捷徑的論據也應考慮反向可預測性與不確定性；例如 `max(AUC,1−AUC)` 及預先指定的容許上界，而不是只有一個弱分類器的點估計 ≤.60 就稱資訊不存在。

**來源：**`stage6/agents/S6_E2_DESIGN/hb2_geom.py:114–155,170–178,241–255`；`E2_HOST_BINDING_FEASIBILITY.md:348,367–380,443,447`；`stage6/PREREG_W2.md:31–39,174–179`。

### R11-4C【中】【事實】A 的「query-only 不變性」只對固定表示成立，規格目前寫得過強

W2-R 對全序列 token fit PCW，再把白化、L2-normalized 的 query 送入 A。A 確實忽略顯式 e／p；現有單元測試也只固定 q、變動 aux。可是預登記要求「改 query 視窗以外的內容，A 輸出逐位元不變」，這和全序列 PCW 依賴不一致。

本次只用實際 NumPy 前處理函式建立 `8×225×896` 合成 token：固定原始 query、改其他 7 窗，重擬 PCW 後 **201,599／201,600** 個 q 座標改變，最大差 **.05186415**；A 的列平均後欄輸入最大差 **.03775049**。固定原 PCW state 時 q 才逐位元相同。沒有建立或執行模型，所以這是輸入依賴的反例，沒有冒稱量到真實模型輸出差。

**【推論】**應改稱「固定共同 PCW 表示下的 query-feature baseline」，將不變性測試分成固定 state 與重擬 state。這是無標籤的轉導式正規化，**不是標籤洩漏**，也不否定同一幾何下 B−A、C−B 的增量比較。不必據此重啟全部訓練，但不可把 A 當成整條管線完全不依賴 reference 的因果對照。

**來源：**`stage5/agents/S5_P5/rr_features.py:60–104`；`stage6/agents/S6_W2R/w2r_data.py:125–155`；`w2r_selection.py:111–114`；`w2r_model.py:176–182`；`test_w2r_contract.py:292–314`；`stage6/PREREG_W2.md:152`。

### R11-4D【中】【事實】W2-Q 的標籤語義與 context ranking 有張力，不能把通過守衛當有用異常證據

S6-A10 要求 `s(INCOMP)−s(COMP)≥1` logit，卻把**全部 W1b′ cell 的所有點標為正常**放入 `L_AD`。這不構成數學矛盾：兩個 logit 都可以很負而相差 1。但其監督語義是「正常樣本之間的相容性排序」，不是「INCOMP 是異常」的標籤真值。

**【推論】**應在結果前明寫這是輔助排序；若未來真正要以 counterfactual anomaly 為目標，需另行前瞻定義標籤與位置規則。當輪已開始的訓練保持原配方，不能看數字後改標籤或 margin。Q2 在同類生成器上守住 `C_ctx′`，只能說學得／保留此操作性排序；要提升成「保留有用 context」，還需 §1 的有效性控制或自然 context 異常證據。

Q0–Q3 共用增強池有助於分離正則化增量，但 Q1−Q0 也同時改了輸入維度與投影參數；不宜稱成容量完全匹配的純 layer 效果。應公開各臂參數量、同折同種子 Q1 teacher 的凍結 checkpoint、每折有效 context 組數與配對數、每項 loss／梯度，以及正確排除注入點的有效遮罩。

**來源：**`stage6/STAGE6_PLAN_DRAFT.md:184–212,458–474`。截至本 commit，W2-Q 執行碼尚未提交，故本項是已凍結設計審查，不是已驗證其訓練實作。

### R11-4E【中】【推論】現在就固定「結果組合 → 可說的話」，避免又把一次 pilot 擴成整體方法成功

W2-R v3 已具備值得保留的限制：R1／R2 的 seed 同號、B 對照、shuffle 不可靠時額外的 C−B gate、兩種尺度分母、正常重複守衛、自然 N1，以及一輪停止規則。仍需把以下解讀寫成結果前附錄，**不更改既有 pass/fail**：

| 將來觀察到的結果 | 可支持的解讀 | 尚不能支持 |
|---|---|---|
| C 勝 C-shuffle，未勝 B | 正確配對比被破壞的配對好 | 超越摘要、向量內容必要 |
| R1–R4 全過，C−C-scalar 未確立 | 依凍結規則，配對特徵得到支持 | 向量內容本身有效；把 `CONTENT_SUPPORTED` 當語義證明 |
| C−C-scalar 正且自然任務、probe 同向 | 描述性支持向量增量 | 獨立確認或生成器外普遍性 |
| R2 過、自然 R1 未過 | 受控 probe 成功 | 實際檢出改進 |
| R1 過、R2 未過 | 任務增益 | 已修復副本遮蔽 |
| Q2 勝 Q1、未勝 Q3 | 相對普通 AD head 的正則化增量 | 異常 context 特異的目標優勢 |
| Q2 同時勝 Q1／Q3，僅 probe 改善 | 對指定介入較穩健 | 自然效用、乾淨的有用 context 保留 |

R3 是點估計非負，R4 及 W2-Q 的 guard 也是點估計規則，**都不是已建立的非劣性**。可以如約判通過，但報告須並列區間、raw 尺度、絕對正常重複增量與來源族；不要事後把 point guard 改成 CI gate，再重寫當輪判定。

P-REF 的有效配對支援也應放在主結果旁：16 組重算 F5 平均只有 **1.307778** 個副本槽進入 C，C5 為 **3.968889**；F5 不是長事件多副本測試。C-shuffle 又有更多 mask，且搬入的 d／Δt 仍屬 donor block，與當前 q 重算的 q−r 不完全一致。主要對比測的是整組配對資訊的一致性，不能單獨歸因於內容方向。

自然 N1 從已提交逐序列清單重數為 **765 事件／202 組**，其中 MULTI 737／189、NONUCR 26／13、UCR 2／1；一個來源組跨 MULTI／UCR，所以分層組數不可直接相加。N1 用標籤做參考移除，適合事後機制診斷，不是可部署的 label-free 方法，也不是完全隨機化的自然因果識別。

**來源：**`stage6/PREREG_W2.md:12–19,35–45,75–90,97–148`；`stage6/STAGE6_PLAN_DRAFT.md:199–212`；`stage6/agents/S6_W2R/w2r_pref_selection_counts.json.per_group.*.perturbed`、`p_ref_c_shuffle`；`w2r_preflight_counts.json.n1_applicability.sequences`。重算差異與方法見 §13。

## 5. Stage 7：相容修正合理，正式解鎖還有兩項實際綁定缺口

### R11-5A【中】【事實】重現 legacy x30 符合 B0 定義，但「影響極小」不能外推

S4 取數分母使用 `torch.ceil(valid_count.float()*.3)`，topk 容量使用 Python `math.ceil(.3*len(ref_ids))`；索引被 clamp，但分母沒跟著縮小。S7 新函式確實重現這個不一致。

以 commit 中的 `x30_patch_reduce` 對全 1 距離作純數值檢查：

| 有效參考數＝完整參考池大小 | float32 計算的 k | Python topk 容量 | legacy 相容輸出 | 數學上的均值 |
|---|---:|---:|---:|---:|
| 49 | 15 | 15 | 1.00000000 | 1 |
| 50 | 16 | 15 | **.93750000** | 1 |
| 1,500 | 451 | 450 | **.99778271** | 1 |

**【推論】**B0 原本就指向已實作的 S4_BENCH，因此在任何候選指標前恢復相容性合理；不應此時偷偷用修正數學定義替換 primary。可是同函式也用於 R1b block distances，小參考池可有 6.25% 的分數縮放差，不能由一條 900k 序列的 VUS 差 `1.5e−6` 推論所有臂都無實質影響。分數差 6.25% 也**不等於** VUS 差 6.25%。

建議保留 **legacy-compatible primary**，先寫定每臂容量／分母 mismatch 的 query 比例；另登記 repaired-x30 敏感度是否執行與其範圍。若後續只存點分數而無法重建 repaired 版，就如實限制結論，不能宣稱已證明排序穩健。`STAGE7_LOG.md:31` 應只描述已檢查那條序列。

**來源：**`stage4/harness/s4_vit4ts.py:529–560,669–678`；`stage7/agents/S7_P1/s7_p1.py:216–319,1149–1158`；`stage7/PREREG_S7.md:30,104–105`；`stage7/STAGE7_LOG.md:27–31`。

### R11-5B【輕】【事實】R10 的多項修正已真正落實，不能再引用過時交叉審查判本版未修

已確認：

- **Eva 共同比較母體：**新版 helper 對所有方法使用相同有效集合。重做 R10 合成反例：B0 的 a=.6、b=.2，final 只有 a=.6；在容許此合成排除比例時，新版兩列都為 .6、paired Δ=0。
- **NaN：**`classify_primary_result_strict` 拒絕 NaN／空集合／CI 倒置，合成 fixture 得到 `FailClosedError`，沒有誤入 `POSITIVE_SMALL`。
- **H1：**gate-off 為 no-op；相關性用 active 子集，至少 8 個 active 組，gain／guard 仍用全體。20 組、8 active 的 fixture 得全體 gain=.04、active correlation=−1，按新規格准入。
- **主要與敏感度分離：**primary 白名單未混入所有儲存臂；每個外折 selector 只取得訓練補集的 metrics。這不把已曝光 DEV 升成新獨立確認，但當輪 nested selection 的分工是正確方向。
- **alias 與 provenance：**最新 alias verifier 已要求現行 manifest ID 集合；早一輪 `S7_A4_CROSS_REVIEW.md:104–114` 的同項未修結論已被後續實作超越。
- **凍結樹：**本次獨立重算 P1 程式樹為 `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`，與日誌一致。

**來源：**`stage7/agents/S7_A4/s7_a4_eval.py:384–464,643–821,849–1026,1185–1309`；`check_s4_aliases.py:163–214`；`run_s7_a4_eval.py:197–202`；`stage7/STAGE7_LOG.md:39`。上述 fixture 不是實際候選評估，也未重跑作者報告的 GPU 測試。

### R11-5C【嚴重】【事實】指紋核對的 metric 模組和實際執行來源可能不同

正式入口把 `--metrics-dir` 傳給 `current_parity_inputs`，指紋覆蓋 **metrics_dir/s4_metrics.py**；但 `make_gated_official_metric` 與 zero-event／mechanism label loader 卻從 **--harness-dir** 載入 `s4_metrics`。CLI 沒有強制兩者是同一份檔案，也沒核對實際 import module 的來源 SHA。

本次合成檔案驗證：保持 metrics-dir 不變，修改真正會由 harness-dir 載入的 `s4_metrics.py`，`current_parity_inputs` 字典完全不變。這是正常 CLI 指錯路徑就可能遇到的缺口，不是蓄意繞過 Python 私有屬性的假想攻擊；也沒有證據顯示作者已實際用錯路徑。

**候選指標解鎖前必修：**統一 evaluator／label loader 的實際來源與被指紋的來源；驗證載入 module 的 `__file__`／內容 SHA；以 fixture 證明改動真正執行的 evaluator 必須使舊 parity／unlock 失效。不要只對另一個同名檔案加更多 hash。

**來源：**`stage7/agents/S7_A4/run_s7_a4_eval.py:152–157,179–181,218–222`；`stage7/agents/S7_P1/encode_s7_tokens.py:225–262`；`stage7/agents/S7_A4/s7_a4_eval.py:522–530`。

### R11-5D【嚴重】【事實】當前 x／label bytes 尚未綁定，manifest 宣稱 SHA 不等於驗過實際輸入

`current_parity_inputs` 沒有 data-dir；provenance 核對比較的是 store 中的 raw SHA 與 manifest 欄位。真正 evaluator 則依 ID 直接讀 NPZ 的 x／label，沒有驗證該 NPZ 或 canonical arrays 的 digest。

合成 fixture 保持 manifest 與其餘指紋輸入不變，只改同名 NPZ 的 label 位置：檔案 SHA 已變，`current_parity_inputs` 仍完全不變。因此更換資料目錄、轉換版本或同名資料，未必會使舊解鎖收據失效。這是版本綁定缺口，**不是已發生真實標籤變動的指控**。

Phase 1 的 Eva B0 重比發生在候選 metrics 與 selection 之後，不能代替前置防護。應由 parity 執行端凍結每 ID 的實際 x／label canonical-array SHA 或 NPZ SHA、長度與 dtype，Phase 1 在任何候選計算前重驗，並把資料 manifest SHA 加入 bindings。原始 CSV source SHA 與 NPZ／陣列 SHA 若不同，應分欄，不可混用。

**來源：**`stage7/agents/S7_A4/s7_a4_eval.py:1466–1483,1520–1529,1698–1729,1762–1774`；`run_s7_a4_eval.py:159–164,218–222`；`stage4/harness/s4_metrics.py:37–42`。

### R11-5E【中】【事實】2% 共同失敗規則不能自動豁免 B0 parity 失敗

`STAGE7_LOG.md:8` 寫個別 parity 失敗依 S7-A5 的 2% 規則處理；但正式預登記與現行 A4 程式要求全部 589 列 parity 成功、無 pending、無超容差列。A5 的 2% 原本用於候選官方指標的共同失敗 mask，不是允許最多 11 條 B0 parity 不一致。

目前 code 比日誌嚴格，應保留此條件並修正文句。最新樹的完整 589-ID parity 仍須完成；「前一版 pilot 5/5 過」不能寫成「本版已過」。若遇到真正的 undefined 或資料問題，需按契約區分，不能悄悄塞進共同 mask。

解鎖檔、單次 token、score SHA、store／parity／tree 綁定是有效的防誤用與追溯護欄，但不是抵抗同權限操作者的安全隔離。無須為此無限加鎖；先修 R11-5C／5D 這兩項實際正常路徑缺口，再保留最新 alias、全池 parity、retry ledger 與具體解鎖 bindings 即可。

**來源：**`stage7/PREREG_S7.md:122,178–186,209–211`；`stage7/agents/S7_A4/s7_a4_eval.py:1546–1598`；`s7_a4_lock.py:242–268`；`stage7/STAGE7_LOG.md:8–9,39–42`。

## 6. EDB：格式契約有進展，production 解封流程尚未完成

### R11-6A【輕】【事實】共用 parser、版本化授權與 P5 邊界修復成立

稽核器 `audit_record` 與 label converter 都呼叫同一個 `parse_record`，解決 R10 的雙解析器風險。ST／T 配對、signal0、n=1 的描述性處理、NOTE 影子及整體 BLOCKED 條件已寫入共用 core。本次核對 codebook、core、converter、audit entry、tests、exporter、evaluator、preparation tests、metadata roster 等 **9 個 SHA 全部相符**。

R10→本版兩個 P5 檔案 `unseal_edb_p5_after_score_freeze.py`、`wfdb_st_episode_labels.py` 的最終 git diff 為空，符合已還原的說明。新授權將 P5 gate 標為 `STOP_NOT_APPLICABLE_TO_STAGE7`，沒有偽造 PASS。這只能核對已提交的最終狀態，不能由 git diff 證明未提交期間每一次行為。

**來源：**`stage7/agents/S7_EDB/run_s7_edb_audit.py:13,64`；同目錄 `edb_annotation_core.py:621–641,643–729,755–762,775,781–818`、`edb_s7_label_converter.py:16–28`、`owner_authorization_s7_v2.json:14–23`；`stage7/PREREG_S7_EDB.md:229–237,273`；相關 freeze receipts 的 `tool_sha256`、`frozen_*_sha256` 等欄位。

### R11-6B【中】【推論】「只修一次」可理解為一個凍結規則的稽核週期；A0-D1 接受不能消除文件曝光

預登記容許 codebook commit 前的格式診斷；commit 時序為 A0 定稿→codebook freeze／A1→新授權→稽核 PASS。多份 pre-commit 草稿不等於多次模型效果試驗。若只有最終 SHA 執行一次結果稽核，在未看候選績效下修正 T 單點、導程與配對語義，比為維持初稿而保留已知錯誤合理。

但 A0 原本要求非 EDB 文件，草擬者已讀 EDB 文件是實際偏差。主模型接受可以改變程序地位，不能讓草擬者恢復盲態；他人獨立提出相同規則增加規則合理性，也不能證明原草擬未受影響。應保留 `DOC_EXPOSURE_POSSIBLY_INFORMED`、前次 87／89 的歷史、最終排除母體，並禁止看過 11／89 後再按排除率調 codebook。

`EDB_EXPOSURE_LOG_V1.md:7` 仍是 Pending A0-D1，應 append 已接受的日期／commit 交叉引用，保留原記錄。這是同步問題，不能回寫刪掉曝光史。

**來源：**`stage7/PREREG_S7_EDB.md:18–25,132–140,239–271`；`stage5/agents/S5_DATA/EDB_EXPOSURE_LOG_V1.md:7`；commit `45a36da`→`6da9b33`→`ac8c48f`→`c1ef436` 的提交內容與時序。

### R11-6C【中】【事實】header 收據鏈的兩端有記錄，但尚不能由 annotation hash 推出整條鏈等價

公開收據記載 ingress header SHA `edca6aad…`，後來 metadata roster 使用重建 header SHA `1948710c…`；日誌另報 annotation 清單 89／89 相符。這是不同證據：annotation bytes 不變，不能單獨證明 header 解析、signal 選取、metadata 適格判定與 subject grouping 都等價。

本次未讀保管區原件，**沒有獨立重算 89 份 `.atr` 或私有 header**。主模型對 schema 重建的裁定可以接受為已披露操作修正；解封前仍應補不含 excluded IDs 的 sanitized receipt：舊／新 header 衍生關係、產生程式與設定 SHA、input inventory、metadata roster／group SHA、audit runner 與 wrapper SHA、時間與唯一成功執行 ledger。

兩次 wrapper 預檢若未進分類入口，可以當操作失敗而非再次試驗 codebook；第二次是否讀 `.atr` 的不確定要保留，不能改成確定未讀。補收據即可，不應為了證明一次性而重新執行新的規則稽核。

**來源：**`stage7/STAGE7_LOG.md:18–19`；`stage5/agents/S5_DATA/edb_ingress_receipt_v1.json.header_schema_manifest_sha256`；`stage7/agents/S7_EDB/s7_edb_model_metadata_roster_receipt_v1.json.source_sha256.custodian_export.custody_header_schema_sha256`；同目錄 `s7_edb_audit_summary_v1.json`（目前摘要未含完整 runner／inputs／time 綁定）。

### R11-6D【嚴重】【事實】evaluator 尚無標籤契約「整筆排除」資料流

契約要求對 metadata 合格的全部 89×45 段評分，歧義／未配對的整筆排除只在 custody 解封時套用。可是 evaluator 強制 score、signal、label 三份 entries 都涵蓋完整 roster×segments，迴圈只分單類段、計算失敗與有效段，沒有 record-level `CONTRACT_EXCLUDED` disposition。converter 對被排除記錄會拋錯，不能自然提供其完整 label grid。

合成 fixture 中，兩筆 metadata records 有一筆因契約排除而合法缺 labels，`_validate_keyset` 立即拒絕。若以全零遮罩補齊，會把契約排除誤當全正常，丟失正確分母與原因，**不可如此補救**。

**解封前必修：**score／signal 仍涵蓋全部 89×45；custody label receipt 另列每筆 `INCLUDE`／具名 `CONTRACT_EXCLUDED` 及 frozen parser provenance。只要求 INCLUDE 記錄有完整 labels。契約排除、單類段、metric failure 分別計數；排除 IDs 留在保管區。加入從 converter 到 evaluator 的合成整合測試，包含 valid、ambiguous、unpaired、全正常、全異常及跨段事件。

**來源：**`stage7/PREREG_S7_EDB.md:64–74,183–185`；`stage7/agents/S7_EDB/s7_edb_custody_evaluator.py:370–373,408–486`；`edb_s7_label_converter.py:23`；`test_s7_edb_preparation.py:274–281`。現有 converter 單獨拋錯測試不等於整筆排除資料流已接通。

### R11-6E【嚴重】【事實】2% 分數硬閘門與完整解封入口，不能由目前 helper 的 FROZEN 字串代替

收據誠實標示 `PREPARED_NOT_UNLOCKED`、`execution_status=NOT_EXECUTED_NO_LABELS_READ_NO_SCORES_PRODUCED`、`unseal_capability_present=false`，所以這是**尚待完成的 production 接線**，不是已違規解封。

目前 evaluator 驗 schema、`FROZEN` 字串、signal0、臂白名單與逐檔 SHA，但沒有驗第一次完整 DEV 判定、最終組合非 B0、版本化授權、receipt 已 commit／push、完整依賴 hash、一次性解封與前後收據核對。其裸 CLI 不應直接成為正式入口。

特別是分數載入只驗 hash／shape，沒有在 labels 之前完成有限性 gate。本次合成 45 段中 FINAL 有 2 段 NaN，**4.44%**，在模擬官方缺列回傳的 fixture 下仍通過 helper 的 **5% 指標失敗 gate**。這不表示真實官方計算已發生；它證明兩種門檻需要分開接線。

正式 orchestrator 必須先對 4,005 段×凍結臂完成 2% score preflight、依賴與分數凍結收據驗證，再允許讀 label receipt／呼叫 converter。EDB scorer 的 source hash、renderer／B0 相容性、完整 exporter manifest 與建模端讀不到標註目錄的權限實測，也要有收據。現行 `READY_TO_SCORE` 規則未被具名取消，不應從其他階段的加速指示自動推定 EDB 也免除。

**來源：**`stage7/agents/S7_EDB/s7_edb_custody_evaluator_freeze_receipt_v1.json:12,17,35`；`s7_edb_custody_evaluator.py:179–198,306–334,408,658–688`；`stage7/PREREG_S7_EDB.md:43–55,144–170,186–194`。

### R11-6F【中】【事實】5% 計算失敗的分母與聯集語義尚未閉合

evaluator 用所有臂共同成功的段聚合，卻逐臂檢查 5% 失敗率。全分數有限的合成例：B0 在 2／45 段失敗、FINAL 在另外 2／45 段失敗，兩臂各 **4.44%**、gate 通過，但共同排除為 **8.89%**。

預登記「超過可定義段 5%」未明講逐臂或聯集，所以這是必須在解封前消除的契約歧義，不是已明文違約的確定事實。建議主對比用共同失敗聯集／全部 label-definable 段為主 gate，另報每臂；明定留一法臂失敗是否能刪掉 B0−FINAL 的主要比較段。若選擇保留所有臂共同母體，亦須報告並約束其聯集失敗率。

預定的失敗段差=0／最壞情形敏感度、逐群差值、正例率、群內記錄／段數、邊界與排除統計、AP／lab VUS／候選預算召回，也未在目前 helper 的最終輸出中完整出現。應在解封前完成，或具名縮減描述性輸出規格；不要等數字出來再選擇能報什麼。

**來源：**`stage7/agents/S7_EDB/s7_edb_custody_evaluator.py:465–486,563–574,616–655`；`stage7/PREREG_S7_EDB.md:75,106,123–128,167`。

### R11-6G【中】【推論】`TRANSFER_` 是正確定位；62 群不保證檢出 +.02

metadata roster 重算為 **89 筆／78 群**。11／89=`.1235955056`，與摘要 `.12359551` 只差四捨五入。**62 有效群只能核對稽核摘要，不能由公開逐群 disposition 獨立重建**；稽核把至少有 signal0 interval 的群計入，最後還要有 mixed、metric 成功段，實際分析 n 可能更少。

按已登記的常態近似，n=62 時：

\[
\mathrm{MDD}=\frac{(1.96+.84)\sigma}{\sqrt{62}}=.35560036\sigma.
\]

| 群差值 SD 假設 σ | 80% power 的 MDD 近似 |
|---:|---:|
| .05 | .01778 |
| .10 | .03556 |
| .15 | .05334 |
| .20 | .07112 |

對真差 .02 約有 80% 雙尾檢出力，需要 σ≤**.05624**；σ=.10 時約只有 **35%**。這是拒絕零效果的近似 power，**不是得到 `TRANSFER_SUPPORTED` 的機率**；後者另要求點估計 ≥.02，真差恰為 .02 時，跨過這個點估計門檻的機率約一半。σ_DEV 來自 OOF selector，EDB 測的是全 DEV 選出的 final，且資料域不同，方差未必可移轉。

本次重建 589 選擇池，確認 6 筆 LTSTDB 檔名線索與 1 筆 TSB-LTDB。這不能證明與 EDB 一定重疊，也不能證明互斥。維持 lineage UNKNOWN 與 `TRANSFER_` 合理；62≥40 只是不用加 exploratory 前綴的單位門檻，不會創造來源獨立性。日誌括號「≥30，不加 EXPLORATORY」應改為此版 n≥40；30–39 仍須加前綴。

外部結果只能回答：**已曝光混合 DEV 選出的凍結組合，在此 EDB codebook 與 40k 段內自參照上的轉移表現。**不能稱一般跨領域確認、機制確認或保證無效／等價；`NO_GAIN` 尤其不可如此解讀。

**來源：**`stage7/agents/S7_EDB/s7_edb_audit_summary_v1.json.effective_subject_groups`；同目錄 `run_s7_edb_audit.py:93–94`、`s7_edb_model_metadata_roster_v1.csv`、`s7_edb_model_metadata_roster_receipt_v1.json.selection_pool_lineage_assessment`；`stage7/PREREG_S7_EDB.md:57–77,95–121`；`stage7/STAGE7_LOG.md:15,34–35`。σ 網格是本次敏感度計算，不是 EDB 方差估計。

## 7. 流程偏離：影響哪些證據，如何補救？

### R11-7A【中】【事實】Owner 授權改變作業程序，不等於原預登記從未被偏離

`STAGE6_LOG.md:67` 把取消關卡統稱為「非預登記」，下一條卻承認跳過 `PREREG_W2.md:162` 的開跑前審查。這個總括句應更正。Owner 有權接受加速，仍須如實區分：取消審查程序、修正演算法、改分析與結果後修補，各自發生於什麼資訊狀態。

| 偏離 | 影響與可接受補救 |
|---|---|
| 【中】【推論】W2-R 跳過開跑前審查 | 不自動使結果失效，但少了一道實作與契約核對；現在應凍結實際執行碼、啟動命令、fold／checkpoint／cache hashes，於開啟主結果前完成針對具體缺口的審查。不要補簽成當時已 `READY_TO_RUN`。 |
| 【中】【推論】W2-Q 煙霧測試後直接執行 | 同上；尤其公開合成標籤表、teacher、同池抽樣、loss reduction 與有效遮罩。尚無提交碼時，獨立審查不能認證實際 run。 |
| 【中】【推論】E1 與審查並行 | key-block 的 CLS 錯誤已造成受影響重算；保留舊版與新版、實作者何時看過哪些數字。修正版可作探索性證據，不能把事後修正寫成原設計完全成功。 |
| 【中】【推論】S7 取消差異審查、最新樹不另跑 pilot | 可用當前樹／store 的完整 parity 補足直接數值風險；不能拿前版 pilot 或合成測試數量代替。候選解鎖仍須等 R11-5C／5D 與全池 parity。 |
| 【中】【推論】實作代理直接改 S6-A10(6)，主模型事後採用 | 採用可使後續規格有效，不能刪掉越權史。應保存提案、實際執行、採用三個時間及各角色已接觸的輸出；若修改先於相關訓練／結果，可作結果前操作化，若已執行則列執行中偏離。現有句子不足重建每個時間點，不能自行斷言已看結果。 |

**來源：**`stage6/STAGE6_LOG.md:66–69`；`stage6/STAGE6_PLAN_DRAFT.md:461,474`；`stage6/PREREG_W2.md:150–162`；`stage7/STAGE7_LOG.md:6–9,39–42`；`stage6/agents/S6_E1/S6_E1_REPORT.md` §9.4、§10.2。

### R11-7B【中】【事實】已提交 W2-R snapshot 與「正在訓練」狀態尚未對齊

本 commit 的 `S6_W2R_REPORT.md` 仍明寫 `PRETRAINING_CHECKS_PARTIAL — NOT READY_TO_RUN`，剩餘工作含 CUDA／CPU selection parity、disk-backed fold data path、端到端訓練／評分整合；它是較早的 pretraining snapshot。留言說訓練正在進行，兩者可能只是提交時間不同，不能據此指控違規或結果缺失；但**本次能核驗的程式不等於完整實際訓練版本**。

應在主要結果開啟前補上實際 runner、依賴／host、float32 或 fp16 選擇、真實形狀 parity 結果與 checkpoint receipts，並在舊報告頂端追加新狀態連結。若改成 fp16，需依既有偏離承諾報與 float32 的分數／選取差，不能只報記憶體節省。

**來源：**`stage6/agents/S6_W2R/S6_W2R_REPORT.md:3–6,75–103`；`stage6/STAGE6_LOG.md:69`；本次審查請求 C、F 段。

### R11-7C【輕】【事實】P5 補件與 R10 更正值得正式結案，但仍有一份歷史原始碼缺口

`STAGE5_LOG.md:94–108` 已正確撤回 H5b 不可能性、H5c 普遍 FPR 傷害與「所有修正都在產物前」等說法，並保留 P5 STOP。新工件核驗結果：

- `SOURCE_SHA256SUMS` **45／45**、`ARTIFACT_SHA256SUMS` **122／122** 相符，未發現清單外檔案。
- 帶 ID 的逐序列表與 fold mapping 一致：**511 序列／381 組，無同組跨折**。24 個 D-A 對比的均值／CI 均可由逐序列表重算，最大差 **5.55×10⁻¹⁷**。
- 程式中的 fold scaler 使用訓練 indices；group fold 排除與 target／transform 的訓練範圍有實作。這比只有匿名差值向量更可核查，但收據數量吻合並不是所有 runtime 成員、cache 與 checkpoint 都已從原始資料重現的證明。
- 90 份模型收據中 62 份對上 S1-fixed、27 份對上 legacy；**1 份** `fold1/EGR_old/seed20261208` 的 `bc8bc36d…` 原始碼仍未找到，README 已誠實揭露。不能寫成 100% provenance 閉合；也不能僅憑這一點推翻所有結果或 STOP。

RR−shuffle 現可不依匿名向量排序假設，重算為 **+.00440531 [−.00256941,.01132631]**；RR−old 為 **+.00859749 [.00023358,.01700503]**。前者仍未建立增量，後者小幅正向不等於通過完整方法守衛。這是 R10 可重算性限制的實質改善，而非方法判定翻案。

**來源：**`stage5/agents/S5_P5/ARTIFACTS_README.md:25–58,65–85`；同代理目錄下 `code_executed/p5_development.py:808–816,855–873,1573–1585`、`code_executed/p5_evaluation.py:358–389`、`results_final/artifacts/sequence_group_fold.csv`、`results_final/artifacts/d_a_per_series_metrics.csv`；90 份收據位於 `stage5/agents/S5_P5/results_final/artifacts/provenance/model_receipts/models/` 全樹；`stage5/STAGE5_LOG.md:94–112`。

### R11-7D【中】【推論】逐輪結果前寫規則，仍只限制當輪自由度

跨輪已使用 W1、E1、W3、P5、E2 的結果選下一個問題、生成器、對照與表徵；7→13 的可行性修正、E2 約 30 組條件探索、key-block 擴充亦在此範圍。揭露是必要的，但不會重置 DEV 曝光。應將這一串明確稱為**適應性探索流程**，分開當輪固定比較與歷史選擇過程。

W2 與 Stage 7 的組級 CI 反映給定資料、折、生成器與選擇流程後的抽樣不確定性；沒有把歷次研究方向搜尋納入。外部 EDB 即使正向，也只支持凍結組合在限定轉移契約上的效果，不能反向洗成整條機制鏈被確認。

**來源：**`stage6/STAGE6_PLAN_DRAFT.md:422–437`；`stage6/agents/S6_E2_DESIGN/E2_HOST_BINDING_FEASIBILITY.md:434–443`；`stage6/PREREG_W2.md:28`；`paper/CLAIMS_LEDGER.md:166`（K06）；`stage7/PREREG_S7_EDB.md:114–121`。

## 8. 值得繼續的兩個方向：先做能區分原因的最小實驗

### R11-8A【中】【推論】第一優先：保留時間／相位對應的 reference 配對

**動機。**E2 同一資料的 aligned oracle 明顯高於跨位置最佳匹配，提示目前 `argmax over 225 patches` 可能把可辨識的對應關係丟掉。這比再堆一個泛用 MLP 更直接對準已觀察的瓶頸。但 oracle 用了事件欄位與 copy 旗標，正式方法必須去掉這些特權資訊。

**最小方法。**保留 W2-R 的視窗池、K、去重、head 與訓練預算；只改窗內配對為有界的時間／相位對齊。可由原始波形或固定訓練折特徵估計粗位移，再在有限欄帶內 soft-match；保留無約束匹配作對照，並在對齊信心不足時按事前規則退回。不能在測試時使用真實事件位置、事件數、copy 身分或人工 aligned oracle。

**最小可判斷實驗。**在同一選定 reference windows 上比較三種匹配：目前全格 argmax、估計對齊的有限欄帶、同寬但錯位／隨機位移控制；匹配可用參考數與 mask。另保留 scalar-only 與時間距離對照，避免因縮小搜尋集合、讓距離一律變大而假裝理解內容。預先固定唯一位移規則與少量候選帶寬，沿用 source-group OOF；任何下一輪選參只在內折。

成功要同時見到：自然 VUS／AP 或候選召回改善、相對 B 的增量、copy 遮蔽減少而正常重複不被抬高；再檢查 argmax 位置、有效參考與 fallback。若只提高已知事件欄位 oracle，仍只是診斷；若只在週期資料有效，應據此限定適用域。

**新意邊界【事實】。**RegAD 已用 feature registration 對齊 test 與正常 support 後做異常偵測；InCTRL 已學 query 對 few-shot 正常樣本的 residual。因此「先對齊再比較」「學 reference residual」都不是新元件。[L3][L4] 可爭取的新意是：**在受污染的同序列自參照中，實測何種時間對應保留有助於區分正常規律與異常副本，並用內容、標量、錯位與正常重複對照識別增量。**這仍須與完整文獻比較後才能主張首創。

**專案依據：**R11-4B；`stage6/agents/S6_E2_DESIGN/hb2_geom.py:114–155,241–255`；`E2_HOST_BINDING_FEASIBILITY.md:447`；`stage6/PREREG_W2.md:35–56,106–146`。這是下一個前瞻 pilot，不能回填改正在跑的 W2-R primary。

### R11-8B【中】【推論】第二優先：控制幾何後保留兩種證據，而非直接刪掉 residual

**動機。**E1 顯示 residual 刪除對 Q／R 的作用高度依賴 PCW。最值得問的是：能否保留原路徑的參考辨別力，同時讓另一條讀出較不受非局部擾動？先把幾何與表示分開，才知道需要學習什麼。

**第一步只做機制校準。**先完成 R11-2B 的 a／b／d × centering／whitening 分解與 argmax 身分追蹤。如果取捨主要由 covariance／均值重擬造成，優先修正幾何契約，未必需要新增可訓練模組。

**有殘留取捨才做小模型。**保留原始末層與 attention-output 兩路表示，各自對 query／reference 使用一致、事前固定的轉換；先比較固定權重融合，再用容量受限的線性／小 gate 讀出。輸入只能是可部署的 query／reference 一致性訊號，不能用測試標籤或 oracle 類型。不要把兩個不同座標系的向量直接混做 cosine，也不要把 attention-output 命名成已證明的純局部通道。

最低對照包括原始 a、部分刪除 d、faithful e、固定權重融合、同容量單路 head。成功不能只有 halo z 下降，還要在 raw 尺度、自然任務、正常重複、copy 遮蔽與長事件覆蓋上守住事前定義的實用 margin。下一輪若要正式非劣性，應先定義 margin 與單尾區間；不把目前 W2 的點守衛事後改判。

**新意邊界【事實】。**ClearCLIP 已研究 residual 移除、self-self attention、FFN 移除，並明確掃過 `X_res + α X_attn` 的相對權重；CLIP Surgery 已有雙路徑與 FFN 處理；DeCLIP 已把 content／context 分開並以 crop／DINO 提供訓練訊號。[L1][L2][L5] 因此「加一個 residual gate」「雙分支」「多層加 PEFT」本身不足作主要新意。可守的是**自參照污染與前處理幾何造成的雙向取捨，以及超出固定融合、同監督對照的可辨識改善**。

**專案依據：**R11-2B／2C；`stage6/agents/S6_E1/results/S6_E1_scores_analysis.json.paired_contrasts`；`stage6/STAGE6_PLAN_DRAFT.md:184–213`。目前不建議展開更多大骨幹／大 PEFT 搜尋；先讓正在跑的 W2 與最小控制決定是否值得升級。

## 9. 論文敘事與 CLAIMS_LEDGER 更新

### R11-9A【中】【推論】R10 PAPER-1 主軸可保留，但新增重點應是「表示 × 幾何 × 參考」

目前最可辯護的主軸仍是：**視覺時間序列異常偵測中，視窗內證據傳遞與跨視窗自參照如何共同影響分數，以及減少一種錯誤為何可能惡化另一種。**本輪把它加深成：部分取捨並非單一 token 混合路徑所能解釋，而取決於末層表示、PCW 幾何與 reference matching 的共同作用。

可以現在寫的貢獻有三項：

1. **受控診斷與可核算工件。**W1a／P-REF 的 Q、R 操作，以及 W1b′ 的像素支援修正；W1b′ 只納入非局部拼接敏感性，不納入乾淨的有用 context 真值。
2. **具體的交互與介入敏感度。**E1 的 residual×PCW 反轉、經控制校正的 key-block 效應、跨骨幹存在性與 W3 的預訓練管線價值。不能提升成普遍 attention 路徑份額或不可突破取捨定理。
3. **有條件的負結果與方法邊界。**P5 STOP、正常重複特異性未建立、E2 生成器在既定 gate 下未合格；價值來自完整對照與限制，不在嘗試數或審查輪數。

W2-R／W2-Q 若只在 probe 改善，最多是受控任務進展；自然任務也改善、超出同監督對照且不違反守衛，才適合升成方法貢獻。Stage 7 若正向，首先是固定候選組合的工程增益；只有機制終點也對應改善，才稱機制導向優化。EDB 是受限外部轉移，不能回頭確認整條機制故事。

最可能的拒稿理由仍是：**核心現象與 dense CLIP／近鄰污染先例重疊，但因果識別不足；人工介入增益未轉成自然效用；反覆曝光 DEV 上的選擇與外部血緣限制。**本輪最值得補的不是又一大張模型表，而是 R11-2B 的幾何分解、R11-1C 的接縫×遠端交叉控制，以及 W2 的自然任務／同監督對比。若 EDB gate 通過，再完成一次凍結轉移。

**來源：**`stage5/reviews/S5_REVIEW_R10.md:439–453`；本報告 §1–§8 的核對；`paper/CLAIMS_LEDGER.md:107,166,187–219`；先例 [L1]–[L5]。

### R11-9B【中】【事實】107 列帳本保留了歷史，但「目前狀態」已落後本版

獨立解析得到 **107 個唯一 claim ID**。建議追加「R11／b65a589 後狀態」或在有日期的現況欄更新，保留原始歷史；不要把舊撤回列刪掉。下表行號均指 `paper/CLAIMS_LEDGER.md`。

| 列與行號 | 本版應更新的狀態 | 必須保留的限制／本報告依據 |
|---|---|---|
| 【中】【推論】A02 `:50` | key-block 已有修正版介入結果 | 特定刪邊總效應；不是自然直接／間接占比。R11-3B。 |
| 【中】【推論】A05 `:53`、J01 `:155`、J02 `:156` | E1 已完成，新增 residual×PCW 契約交互 | d 仍部分 ClearCLIP；e 為新對照；兩契約都報，非純局部或必然取捨。R11-2。 |
| 【中】【推論】A07 `:55`、I07 `:146`、J03 `:157` | 舊 W1b 保留有效性問題；另列 W1b′ 像素修復與正對比 | 不把舊結論洗成正確；7→13、接縫中介、P=37 負例仍在。R11-1。 |
| 【中】【推論】D04 `:79`、I11 `:150` | W3 已完成，不再寫停機／無結果 | 支持所測預訓練管線；CLIP−DINO AP／recall 未確立，非等效。R11-3D。 |
| 【中】【推論】G06 `:104` | 增列 Owner 加速、並行審查、實作者改計畫、修正版時序 | 授權不消除偏離；不再統稱「非預登記關卡」。R11-7。 |
| 【中】【推論】G09 `:107` | 維持不主張零件首創，加入對齊與幾何交互的候選新意 | ClearCLIP 的 α、RegAD、InCTRL、DeCLIP 對應要明確。R11-8。 |
| 【中】【推論】G10 `:108`、K07 `:167` | 保留舊 BLOCKED，追加 A0／A1 後格式 PASS、89／11／62；工具 PREPARED | 文件曝光、UNKNOWN、未評分；完整排除／解封接線仍待完成。R11-6。 |
| 【輕】【事實】I05 `:144`、J05 `:159` | 補件已到位、可從帶 ID 表重算；不再寫最終碼／逐序列檔都缺 | 45／122 hash 符合；一份 legacy hash 未找到；不是完整模型重現。R11-7C。 |
| 【輕】【事實】J04 `:158` | 保留 +.0996 的開發 OOF 描述，新增本次逐序列核算 | 不歸因成 RR 或 gate 的單獨收益；STOP 不變。 |
| 【中】【推論】I09 `:148` | W2-Q 依 A9／A10 執行中，無結果 | 程式尚未提交；W1b′ 標籤排序限制；不能提前 supported。R11-4D、7B。 |
| 【中】【推論】I10 `:149` | W2-R v3 六臂設計已定、執行中，無結果 | 已曝光 DEV；配對特徵與向量內容分開；A 的條件式不變性。R11-4。 |
| 【中】【推論】I12 `:151` | W3 已有 recall@1%；W2／Stage 7 待結果 | 不能只剩 VUS 有利差；各階段候選預算契約需明列。 |
| 【中】【推論】K01 `:161` | 最新 P1 樹已凍結、全池 encode 中，尚無候選結果 | 最新完整 parity 未完成，不提前稱效能通過。R11-5。 |
| 【輕】【事實】K02 `:162`、K04 `:164` | 共同 Eva 與 H1 active-only 政策已有實作及合成驗證 | 結果仍待；未准入不等於 H1 無互補性。R11-5B。 |
| 【嚴重】【事實】K03 `:163` | NaN／runner／alias 等已修，但實際 evaluator、x／label 綁定仍缺 | 列 R11-5C／5D 為候選解鎖前必要條件，不沿用已過時 NaN 缺陷。 |
| 【中】【推論】K05 `:165`、K06 `:166` | 保留既定交互表與條件性 OOF CI | 加 legacy x30 與 effective-reference 診斷；block-min 不保證獨立。 |

**維持而非翻案：**I01–I04（`:140–143`）的 P5 結論與未執行外部試驗不因補件改判；H21–H29（`:130–138`）的撤回繼續有效，尤其 H25／H26／H27 不能因新 W1b′／E1 而刪掉舊錯誤歷史。

**其他過時文字：**`:40` 的 W3／E1 無結果、P5 工件不在 repo；章節映射 `:187–199` 與弱點表 `:209–219` 的多個待做時態，都需同步。歷史附錄若明示當時狀態則可以保留，不必重寫成現在才知道的版本。

---

## 10. EDB 解封前必須完成

以下是解封條件清單，不是要求現在啟動 EDB；若 Stage 7 首次完整 DEV 判定未達既定條件，就依約保留封存。引用的 R11 編號指向上面已核對的程式／規格來源。

- [ ] **【嚴重】【事實】完成 custody record disposition 接線。**全 89×45 score／signal grid 不變，label receipt 區分 INCLUDE 與整筆契約排除；不得用全零 labels 代替排除。端到端合成測試要走到群聚合。見 R11-6D。
- [ ] **【嚴重】【事實】補 labels 之前的 2% 分數 preflight。**逐臂核對完整段集合、長度、有限性、窗長與 score hash；>2% 就不得凍結／解封，不能由 5% metric gate 代替。見 R11-6E。
- [ ] **【嚴重】【事實】完成 Stage 7 專用正式入口。**機器核對第一次完整 DEV 結果至少 `POSITIVE_SMALL`、final≠B0、版本化授權、組合／依賴凍結、receipt commit／push、一次性 ledger 與解封前後 hash。不修改 P5 gate 或舊 unseal 程式。見 R11-6A、6E；`PREREG_S7_EDB.md:43–55,153–170`。
- [ ] **【中】【事實】固定 5% metric gate 的分母與聯集規則。**明定主比較共同母體、留一法臂失敗的影響、single-class／契約排除／計算失敗三種計數，並完成差=0／最壞敏感度。見 R11-6F。
- [ ] **【中】【推論】補 sanitized header／audit 收據鏈。**綁定舊／新 header、產生程式、input inventory、roster／groups、wrapper、唯一成功稽核時間；保留兩次預檢及 `.atr` 存取不確定。不要釋放 excluded IDs，也不要重跑新規則稽核。見 R11-6C。
- [ ] **【中】【事實】完成 EDB scorer 接線、權限與 exporter receipts。**使用凍結 B0／最終臂；分段來源 SHA 取代 S4 artifact；依既定非 EDB／合成樣段做獨立程序 parity；建模端不能讀標註目錄須實測。見 `PREREG_S7_EDB.md:89–91,144–152,186–194`。
- [ ] **【中】【推論】預先固定所有輸出表與單位門檻。**群差值、有效 n、群內記錄／段數、正例率、邊界／排除、次要指標與成本；對最後 mixed／成功段後的 n 重新套 <30、30–39 門檻。不要把稽核 62 當已保證的評估 n。見 R11-6F／6G。
- [ ] **【中】【推論】在任何 EDB 分數前寫 MDD 與 σ 敏感度。**使用實際 DEV 差值 SD，另保留方差不可移轉的限制與網格；不得用低 power 的 NO_GAIN 推論等價。見 R11-6G。
- [ ] **【中】【事實】同步資訊狀態與審查程序。**追加 A0-D1 accepted 交叉引用，保留 UNKNOWN／`TRANSFER_`；依仍生效的 `READY_TO_SCORE` 規格完成具體一致性審查，若 Owner 變更此程序則具名記錄，不自動沿用其他階段豁免。見 R11-6B、6E。

## 11. W2-R／W2-Q／Stage 7 結果出來後應優先檢查

### W2-R

- [ ] **【中】【推論】先驗 R1–R4 判定碼與原始 contrasts，再讀敘事。**保留各 seed、共同 B 分母、raw、絕對正常重複量；R3／R4 通過仍只叫點守衛通過。來源：`PREREG_W2.md:97–128`；R11-4E。
- [ ] **【中】【推論】檢查 C−B、C−C-scalar 與 shuffle 破壞幅度。**同時列 C-shuffle−B、mask／distance／Δt／cos 邊際與小 n fallback；依預定 `.25z` 規則觸發額外 C−B gate，不事後換更弱 shuffle。來源：`PREREG_W2.md:75–90,110–138`。
- [ ] **【中】【推論】連結自然效用與 probe。**P-REF 僅 16 個 UCR 組、F5 只保留少數副本；N1 以組內事件先平均，分來源族、時間位置及實際 top-K 移除比例報告。檢查 AP、候選召回、長事件覆蓋與 INCART 已曝光轉移，不只挑 VUS。來源：`PREREG_W2.md:115–146`；R11-4E。
- [ ] **【中】【事實】核對真正 OOF provenance。**每組 score 對應不含其來源組／lineage 的 checkpoint；scaler、取樣、輸入 precision 與 final epoch 和凍結 runner 一致。不能只拿 fold 數量相符當全部成員證明。來源：`PREREG_W2.md:21–28,92–95,159`；R11-7B／7C。

### W2-Q

- [ ] **【中】【推論】分開 Q1−Q0、Q2−Q1、Q2−Q3。**前者含輸入／容量差，後兩者才測特定配對目標；相同增強池不表示 context 真值已被驗證。來源：`STAGE6_PLAN_DRAFT.md:199–212,465–474`；R11-4D。
- [ ] **【中】【推論】同時看 harmful-context 抑制與自然事件保留。**raw halo、弱事件 AP、長事件覆蓋、VUS、固定預算召回、各族與各 seed；小點估計退化守衛不等於非劣。來源：`STAGE6_PLAN_DRAFT.md:210–212`。
- [ ] **【中】【事實】核查 teacher／mask／合成標籤與抽樣。**teacher 必須是同折同種子的 frozen Q1；事件點 preserve 與 nuisance 有效位置正確；每折 W1b′ 組數、配對重用、各 loss／gradient 要完整。來源：`STAGE6_PLAN_DRAFT.md:187–198,458–474`。
- [ ] **【中】【推論】若 context guard 正向，只按 R11-1 的有效性界線解讀。**同生成器外折通過不等於自然有用 context；不得因 P=37 負例或某折不佳事後改適用子集。來源：R11-1B／1C、R11-4D。

### Stage 7

- [ ] **【嚴重】【事實】確認結果來自修完 R11-5C／5D 的入口與第一次完整解鎖 run。**保留實際 module、資料、tree／store／parity／cohort bindings 與完整 ledger；不能事後只看最佳完整 run。來源：`run_s7_a4_eval.py:119–211`；`PREREG_S7_EDB.md:45–48`。
- [ ] **【中】【推論】先看組等權外折增量與三層守衛，另列 final 全池選擇表。**後者是開發選擇結果，不能當新外測；bootstrap 是給定折與 selector 的條件性區間。來源：`s7_a4_eval.py:849–1026`；`CLAIMS_LEDGER.md:166`。
- [ ] **【中】【推論】對照 H1 active、R×T7 與有效 reference。**報五折選擇頻率、gate-off no-op、准入失敗理由、block／fallback／容量 mismatch。R1b 增益不能直接歸於理想化的 30% 平均或獨立區塊。來源：`PREREG_S7.md:154–161`；R11-5A／5B。
- [ ] **【中】【推論】公開共同 mask 的構成與族群分布。**Eva 各方法共同數量、零事件移除、metric failure 聯集、對來源組的集中程度；2% 比例小不代表對組等權估計影響小。來源：`s7_a4_eval.py:643–742,1185–1309,1683–1711`。

## 12. 依優先序排列的行動建議

### 必須

1. **【嚴重】【事實】在 Stage 7 候選解鎖前，修真正 evaluator 與 x／label bytes 綁定，完成當前樹／store 的全池 parity。**不要將 parity 失敗混入 2% 候選 mask。見 R11-5C／5D／5E。
2. **【嚴重】【事實】在 EDB 解封前，完成 §10，尤其 disposition、2% pre-score、5% 聯集語義與正式入口。**目前 PREPARED 狀態不是錯誤，拿它直接開封才會越過未完成條件。見 R11-6D／6E／6F。
3. **【嚴重】【推論】修正日誌及論文的三類過度主張。**W1b′ 不是乾淨的有用 context 證明；residual removal 不是純局部機制；key-block 比率不是自然直接／間接占比。同步 §9 帳本與之後的 PR 狀態摘要。見 R11-1B、2B、3B。
4. **【中】【事實】在 W2 主結果開啟前凍結實際執行版本與解讀附錄。**補 W2-Q 碼、W2-R 最終 runner／precision／checkpoints；澄清 A 的條件式不變性及 W1b′ 全正常標籤的輔助排序語義。保留當輪既定判定，不重寫已跑配方。見 R11-4C／4D／4E、7B。
5. **【中】【事實】補版本與資訊接觸紀錄，更新現況文字。**保留原失敗／越權／修正史；P5 一份 legacy hash 未找到維持揭露；不能把新補件改寫為原先已公開。見 R11-7、9B。

### 建議

1. **【中】【推論】先做既有 token 的 residual×幾何最小分解，保存實際匹配 patch 與讀出權重。**它直接區分本輪最重要的替代解釋。見 R11-2B／2C。
2. **【中】【推論】做小型接縫×遠端 context 交叉控制。**若無法實作，縮小 context 主張即可；不要用更多相同拼接樣本代替識別。見 R11-1C。
3. **【中】【推論】公開修正版 key-block 的逐組／逐控制分數。**可核算 CI 的工件比再多一輪文字審查更有用；再視成本加位置匹配控制與既有第二個 random seed。見 R11-3B／3C。
4. **【中】【推論】W2 完成後，優先選 §8 的時間對應 pilot；第二順位才是控制幾何後的保留式雙路讀出。**都需超過強摘要／固定融合與自然效用對照，採新一輪事前規格。見 R11-8。
5. **【中】【推論】預定 legacy x30 的 mismatch 診斷及 repaired 敏感度。**保持本輪 primary，不以看到增益後才選數值契約。見 R11-5A。

### 可延後

1. **【輕】【推論】更多骨幹、廣泛 PEFT／架構搜尋。**目前主要不確定在識別與幾何，不在候選不足；只有要宣稱 ViT 普遍性或預訓練改變路徑份額時，才需要更廣 seed／架構設計。見 R11-3D、8B。
2. **【輕】【推論】重新啟動完整 E2 聯合生成器。**等 W2 自然任務與摘要對照結果，再依凍結重啟條件決定；不以多輪調生成器取代內容增量證據。見 `PREREG_W2.md:174–180`。
3. **【輕】【推論】強安全隔離式重寫所有 Python 護欄。**現階段先完成可實際出錯的輸入／版本綁定；同權限蓄意修改的防範不宜成為無限阻塞條件。EDB 已預定的檔案權限隔離仍須做。見 R11-5E、6E。

## 13. 獨立重算的數字與方法

### 13.1【輕】【事實】核算總表：數值一致與因果識別是兩件事

| 核算範圍 | 本次做法 | 與提交結果的差異／限制 |
|---|---|---|
| W1b′、E1 變體／因子、跨骨幹 CI、W3 | 從組 ID 對齊的分數／差值向量，獨立 NumPy 均值與 10,000 次 percentile bootstrap | **209 個均值＋CI**，最大絕對差 **2.22×10⁻¹⁶**。沒有重跑 encoder。 |
| key-block 修正版 | 從未阻擋／spike／8 組控制的摘要均值重算特異縮減 | 點比值最大差 **1.11×10⁻¹⁶**；無逐組 block 分數，**未獨立重算 CI**。 |
| P5 D-A | 逐序列 CSV→組內均值→paired 差→組級 bootstrap | 24 對比 mean／CI 最大差 **5.55×10⁻¹⁷**；投影向量最大差 **3.33×10⁻¹⁶**。 |
| P5 工件 | 逐檔 SHA、ID／group／fold join、90 份模型收據 | 45／45 source、122／122 artifacts 相符；一份已揭露的 trainer hash 未匹配。 |
| W2-R preflight | 16 組逐組副本／mask 均值、511 序列事件清單重數 | 副本／mask 均值最大差 **4.44×10⁻¹⁶**；N1 765／202 完全一致。 |
| E2 | 六份 frozen 摘要的 gate 邏輯、aligned−primary 差 | **0／6 通過**，與提交 flags 一致；沒有逐池分數，AUC／CI 只核對摘要。 |
| Stage 7 | P1 tree hash、小型 Eva／H1／NaN／x30／指紋合成 fixture | tree SHA 相符；重現兩項正常路徑綁定缺口。沒有解鎖或候選 metric。 |
| EDB | 公開 metadata／摘要算術、9 檔 SHA、mock metric fixture、MDD | 89／78 相符；11／89 僅四捨五入差；62 只核對摘要，未讀私有 disposition。 |

### 13.2【輕】【事實】可重建的統計程序

**W1b′／E1。**讀 `S6_E1_scores_analysis.json`，W1a 每組由 raw arms 重建 `ΔQ=C−A`、`ΔR=B−A`、交互 `D−C−B+A`。W1b′ 的 raw 均值／CI 從提交的逐組 `c_ctx_raw`／`c_ctx_mask_raw` 差值重算；另以 `cells`／`masked_cells` 核對標準化四格公式，不冒稱重建未提交的四格 raw cell scores。先依 group ID 排序，組等權；因子效應在**同組內**形成後再 bootstrap，不對各變體獨立抽樣。每次抽 n 組、抽 10,000 次，取均值分布 `.025/.975` quantile。對應 `e1_analysis.py` 的 seed 規則：base `20261216`；summary 為 `base+3000+10j`，z 另加 1；paired 為 `base+5000+contrast_offset+10j`，residual 主效應 offset=1000。保留原排列與 seed 才能逐位核對 Monte Carlo CI；不同合法重抽 seed 的末位差不表示結論不一致。

**跨骨幹。**讀 `S6_W1_cross_backbone_descriptive.json` 的 `group_effects`；兩個 random seed 先在同組平均，差值也在同組形成；`seed=202712100611`、10,000 次 group bootstrap。raw distance 與 normalized scale 分開，不把 seed 當獨立組。

**W3。**讀 `S6_W3_scores_analysis.json.groups[*].contracts`；對每個 contract／comparator／metric 形成 CLIP−comparator 的 30 組向量，按 ID 排序；VUS、AP、recall@1% 分別使用 `20261216/17/18`，各 10,000 次。全部 18 項 mean／CI 重現。

**P5。**讀 `results_final/artifacts/d_a_per_series_metrics.csv`，各方法先依 group 求均值，再相減；依每個對比重設 `seed=202712100501`，按 ALL／UCR／MULTI／NONUCR 順序共用該 RNG，重抽 10,000 次。實作對應 `code_executed/p5_evaluation.py:358–389`；沒有呼叫原研究 evaluator 或使用匿名向量的假定排序。

| P5 全體 381 組對比 | 重算平均 | 95% CI |
|---|---:|---|
| EGR-old−PCW_x30 | .090975753879 | [.071446675667, .110507606520] |
| RR-gate-only−EGR-old | .007193568090 | [.000213454410, .013889515975] |
| EGR-RR−RR-gate-only | .001403926399 | [−.004716411746, .007634352951] |
| EGR-RR−RR-shuffle | .004405308238 | [−.002569405280, .011326306359] |
| EGR-RR−EGR-old | .008597494490 | [.000233575308, .017005031637] |
| APP−PCW_x30 | .046511003486 | [.019076775662, .072574908635] |

由前述平均對比相加可得 RR−PCW 的平均 `.099573248369`，與 +.0996 四捨五入一致；**不能把兩個 CI 端點相加當其 CI**，本報告沒有如此計算。

P5 fold 逐列核對為：折 1–5 序列數 **98／117／100／100／96**；來源組數 **69／79／79／73／81**。source／artifact manifest 分別逐行以 SHA-256 比對實際 bytes；P-REF 聚合 hash 用檔名、NUL、bytes 依指定順序串接，P-REAL 依原絕對來源路徑與五檔 SHA 的 canonical JSON，分別重現 `b6041425…`、`49cdda89…`。這只證明提交工件對上收據，不補足那份 `bc8bc36d…` 歷史 trainer。

**來源：**`stage6/agents/S6_E1/e1_analysis.py` 的 summary／paired bootstrap；`stage6/agents/S6_W0/s6_analysis.py:1021–1061`；上述各結果 JSON；`stage5/agents/S5_P5/ARTIFACTS_README.md:28–58`、`code_executed/p5_probe.py:124–138`、`p5_real.py:127–141`。

### 13.3【輕】【事實】E2 六條件的摘要邏輯核對

下表是從各 JSON 抽取 AUC 後重新算 gate，不是重新用 labels 計 AUC。gate 要 frozen primary 的同分布／留出**兩者**都 ≥.75。

| `clip_decoy_*_eval.json` | primary 同分布 | primary 留出 | aligned 同分布 | aligned 留出 | 重算 gate |
|---|---:|---:|---:|---:|---|
| f0.5_null | .668178 | .677378 | .808844 | .737733 | 未過 |
| f0.5_raw | .595867 | .610222 | .724978 | .706044 | 未過 |
| f0.75_null | .693378 | .732133 | .857511 | .807289 | 未過 |
| f0.75_raw | .638889 | .657289 | .814622 | .815067 | 未過 |
| f1.0_null | .702489 | .776400 | .905644 | .854489 | 未過 |
| f1.0_raw | .672089 | .694044 | .879333 | .869467 | 未過 |

例如 f1.0_null 的 aligned−primary 差為 **+.20315556／+.07808889**。沒有逐池配對分數，不能從兩個 AUC 的邊際 CI 直接推導這個差的 CI。本報告只把它當描述性差距。

**來源：**`stage6/agents/S6_E2_DESIGN/results2_lab/clip_decoy_f*_eval.json` 的 `frozen.g1.primary`、`frozen.g1.aligned`、`gate1_pass_frozen`。

### 13.4【輕】【事實】W2-R 的計數與合成反例

逐組平均後，perturbed P-REF 的 C 配對塊：F5 副本數 **1.30777778**、mask **3.04444444**；C5 副本數 **3.96888889**、mask **2.41805556**；E5 正常重複副本數 **4.77222222**。所有條件、exact／perturbed 兩模式的逐組均值都對上全體摘要，最大差 `4.44×10⁻¹⁶`。

N1 以每列 `len(applicable_events)` 求和，再以 group ID 去重，得到 765／202；跨 stratum 的 group `G520d60c9514c` 同時出現在 MULTI、UCR，解釋分層組數 203 不等於總組數 202。沒有重新讀取來源標籤。

PCW fixture 固定第一個原始 query，僅改其他窗；用提交的 `fit_pcw_transform`、`apply_pcw_transform`、`l2_normalize` 重擬或固定 state，比較 normalized q 與列平均後的逐欄輸入。得到 R11-4C 的 `.05186415／.03775049` 差；固定 state 則相同。此例只測前處理，不 forward 任何模型。

**來源：**`stage6/agents/S6_W2R/w2r_pref_selection_counts.json.per_group`；`w2r_preflight_counts.json.n1_applicability.sequences`；R11-4C 所列函式。

### 13.5【輕】【事實】Stage 7／EDB 的小型驗證邊界

Stage 7 使用合成 all-one 距離驗 x30、合成共同母體驗 Eva、20 組 fixture 驗 active-only H1、NaN fixture 驗 strict classifier；指紋反例只修改臨時假檔案。P1 tree hash 依相對路徑及內容的既定函式重建。**沒有把作者的 pilot 5／5、GPU parity 或全部測試數量說成本次重跑。**

EDB fixture 使用自行生成的 NumPy signal／label／score 與 mock metric，分別驗：契約排除 labels 缺列會被拒絕、2／45 非有限分數可通過 5% helper gate、兩臂各 2／45 不同 metric 失敗會共同刪 4／45。沒有開啟真實 EDB label、執行官方 metric 或解封。

metadata 89／78 由公開名冊重數；稽核 11／89 差僅 `4.38×10⁻⁹` 的摘要四捨五入。MDD 依預登記公式；power 使用常態近似

\[
P(|Z+\delta\sqrt n/\sigma|>1.96),\quad Z\sim N(0,1),
\]

不是 bootstrap 精確 power，也沒有估計未知的 EDB σ。62 群只由公開彙總核對，未重建私有排除清單。

## 文獻：本輪新增方向的先例核對

以下只用原論文／作者論文頁；文獻所報績效沒有移作本專案的效果證據。

- **[L1] ClearCLIP: Decomposing CLIP Representations for Dense Vision-Language Inference（2024）。**核對 §3.3 的 residual／FFN／self-self attention，以及 §3.3、§4.2 的 `X_res+αX_attn` 相對權重分析。用來限制「末層刪除／調權重」的新穎性主張。
- **[L2] A Closer Look at the Explainability of Contrastive Language-Image Pre-training／CLIP Surgery。**核對 §3.2 的 consistent attention、dual paths 與 FFN 處理；用來限制「保留原路徑再加新路徑」本身的新意。
- **[L3] Huang et al., Registration based Few-Shot Anomaly Detection，ECCV 2022。**核對摘要與 §4：由 registration 學習對齊，測試時比較 registered features 與正常 support；它的乾淨 support 設定不同於本專案受污染的測試序列自參照。
- **[L4] Zhu and Pang, Toward Generalist Anomaly Detection via In-context Residual Learning with Few-shot Sample Prompts，CVPR 2024（InCTRL）。**核對原論文摘要／方法說明：query 對 few-shot 正常 sample prompts 的 patch／image residual learning；不是首次使用參考 residual 的空白領域。
- **[L5] Wang et al., DeCLIP: Decoupled Learning for Open-Vocabulary Dense Perception，CVPR 2025。**核對原論文摘要：分離 content／context，分別藉 image crop 與 DINO 等視覺模型改進；不能把「內容與 context 解耦」單獨當新貢獻。

[L1]: https://arxiv.org/html/2407.12442v1
[L2]: https://arxiv.org/html/2304.05653v2
[L3]: https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840300.pdf
[L4]: https://arxiv.org/abs/2403.06495
[L5]: https://arxiv.org/abs/2505.04410


