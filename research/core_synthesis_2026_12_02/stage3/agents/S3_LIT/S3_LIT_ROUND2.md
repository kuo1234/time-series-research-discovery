# S3_LIT｜Stage 3 Round 2 定向新穎性查核

查核基準日：2026-12-05｜範圍：定向比對 S3_MAIN 的 min-baseline 分解、事件條件化 view 排除、normal-tail 校準及 dense/sparse 融合；不是窮盡性檢索、專利檢索、法律優先權意見或效能實驗。

## 摘要

1. 【事實】候選 `min` 是逐時間點對 covering views 的 view-baseline 取最小值，再加上 excess 的平均 stitch；它不是 group-testing 的最小 satisfying set 或 set-cover 解。[S3_MAIN/explore3.py:14–27；R2-01]
2. 【事實】候選 EA 以 normal-calibrated sharp channel 定事件遮罩；預設 `gt` 分支只在 baseline 的 `min` 項排除共窗 views，stitched excess 仍用全部 views，無乾淨 baseline 時回退正常 view-baseline 中位數。另有 `stitch` 分支在事件外才排除整個 view 分數。[S3_MAIN/ea.py:74–107, 109–137]
3. 【事實】事件排除／重評已有 TSAD 先例；重疊 view 同點不一致及 image context-exclusion 亦有近鄰，但其干預單位和候選不同。[R2-03；S3-07, S3-15, S3-23, S3-24]
4. 【判斷】稱其為 “explaining away” 只能是操作性比喻；Pearl 的術語指觀察共同效果後，原本獨立的原因變得相依，候選並未建模此類機率圖或條件機率。[R2-09]
5. 【事實】`TailCal` 是 pooled normal scores 的經驗 survival 加 q99 以上指數尾外插；`+1` 項本身不使整體變換成 conformal p-value，也沒有自動處理時間相依的定理。[S3_MAIN/explore1.py:11–27；R2-08]
6. 【事實】TSAD 已有依賴下的 score calibration（M²AD 的 sensor p-values、加權 Fisher 與 Gamma moments）；其統計量和校準模型與候選不同。[R2-04]
7. 【事實】候選分別校準 dense Stouffer 與 sparse max 分支，最後取兩者最大值；該最大值沒有再作內部 null-tail 校準。Stage 3 的外層 LOBO 另以其他 base 的正常分數定經驗 1% FAR 門檻。[S3_MAIN/explore5.py:22–41；stage3/harness/s3_eval.py:253–267]
8. 【判斷】元件層新穎性風險：min-baseline／excess **高**；事件條件化 view 排除 **中至高**；經驗尾校準 **高**；dense/sparse omnibus **高**。更窄的「固定 ViT4TS 契約、同一 timestamp × covering-view × 共窗事件狀態的 stitch 前分數分解及受控路徑識別」評為**中**，僅代表本次列明來源未找到完全相同 formulation。
9. 本輪只讀文獻、官方頁面／程式與本地候選定義；未執行模型、先例程式或 CLIP encode，額外 encode = **0**；未讀 CONFIRM，未 commit／push／merge，未修改 Stage 1／2 檔案。

## 1. 查核口徑與候選實作

本輪候選比較契約沿用 [Stage 3 brief](../../STAGE3_BRIEF.md)：固定 ViT4TS 的 T=1440、240 點視窗、stride 60、凍結 encoder、per-view LMP 分數及原始 stitch；並沿用 Stage 3 的 normal-only、outer leave-one-base-out（LOBO）評估限制。Round 1 的領域先例及其狀態見 [`S3_LIT_REPORT.md`](S3_LIT_REPORT.md) 與 [`sources.csv`](sources.csv)。

以下是檢視程式後的**操作定義**，不把程式註解中的理論名稱當成數學等價：

| 候選機制 | 本地程式所做的事 | 不應混稱 |
|---|---|---|
| min-baseline／local excess | 對每個 view 的分數向量 \(V_v\)，以該 view 沿時間的 q 分位數 \(b_v\) 作 baseline，令 \(e_v(t)=V_v(t)-b_v\)；對覆蓋 t 的 views，計算 \(\min_v b_v+\operatorname{mean}_v e_v(t)\)。`explore3.py` 比較 q=.25/.5；`ea.py` 預設 q=.25。[`explore3.py:14–27, 39–45`; `ea.py:42–45, 93–107`] | 不是對事件集合求最小 cover，也不是解 group-testing 的 Boolean recovery 問題。 |
| EA event-conditioned context | sharp channel（num，及可選 lvl）先經 normal-tail 映射，合併後以 pooled normal 的高分位數 gate 建立事件 runs，再膨脹 `pad`。預設 `ctx="gt"`：事件外，與事件 mask 相交的 view 從 baseline `min` 候選中排除；stitched excess `loc` 仍由所有 views 計算；若沒有乾淨 baseline，填正常 view-baseline 中位數；事件內保留原 baseline。`ctx="stitch"` 則在事件外從平均 stitch 排除相交 view 的整個分數，無可用 view 時填正常 stitch 中位數，事件內保留原 stitch。[`ea.py:59–73, 74–107, 109–137`] | 預設 `gt` 不是整個 view score exclusion；兩個分支都不是把事件視窗輸入替換為重建值後重跑 detector，也不是 Bayesian posterior 下的 explaining-away。 |
| TailCal | 經驗 survival 為 \((\#\{x_i>s\}+1)/(n+1)\)；高於 q99 時使用尺度 \(\beta=\operatorname{mean}(x_{\rm top}-q_{.99})\) 的指數尾外插。等價尾部形式為 \(\hat p(s)=.01\exp[-(s-q_{.99})/\beta]\)。[`explore1.py:11–27`] | 不是只因有 `+1` 就成為有限樣本有效的 conformal p-value；也不是任意依賴下的 p-merging 保證。 |
| dense/sparse 融合 | 先將兩 channel 的 surprise \(u\) 轉成 \(\Phi^{-1}(1-10^{-u})\)：dense 用兩個 z 的和除以 \(\sqrt 2\)，sparse 用兩 channel surprise 的最大值；兩分支各自 TailCal，最後回傳校準後分數的最大值。[`explore5.py:17–41`; 相同結構見 `ea.py:120–137`] | 不應把兩個分支的個別尾變換等同於「已校準的 omnibus p-value」；候選沒有對最後的 max 再擬合一個 null-tail。 |

`outer_lobo()` 會將 held base 以外的 N0/N1 傳入 `fit`，再以那些正常資料經完整 pipeline 的分數選 1% FAR 門檻，最後評估 held base。[`stage3/harness/s3_eval.py:253–276`; brief §5] 這是評估流程的經驗門檻，不等於候選內部每個統計量都具有限樣本 Type-I-error 保證。尤其在 `EA.fit`／`ChanFuse.fit` 中，TailCal 也由該 normal pool 擬合；門檻校準、內部 score transform 與理論 p-value 必須分開陳述。

## 2. 逐機制近鄰比較

### 2.1 min-baseline + excess stitch

**最近先例與相同處**

- **TSAD：** ViT4TS 本身已做 overlapping views 的 pointwise score stitch；Coulaud et al. 直接研究 reconstruction-based TSAD 的 inference stride，將涵蓋同一點的 window errors 平均，報告其特定 benchmark 中平均相對增益最高約 28%。這支持 overlap aggregation 已有先例，不代表其研究候選的 view-baseline/excess 分解。[S3-01, S3-06]
- **視覺／影像：** Buglakova et al. 在生物影像 segmentation 中比較有效重疊 tiles 對同一位置的預測差異，是跨 view disagreement 的近鄰；但其目的為 tile normalization artifact 診斷，不是把 TSAD 分數拆成 baseline 與 excess。[S3-07]
- **統計／group testing：** Aldridge et al. 的 SCOMP 從 definite-defective 集合出發，反覆選擇能解釋最多未解釋陽性 tests 的 item，直到得到 satisfying set。其資料為 noiseless binary OR tests；演算法的「greedy cover」是對未解釋測試項目的組合式涵蓋。[R2-01]

**差異與風險**

候選的 `min` 只是逐 t 對可見 view-baseline 取下包絡，再把各 view 減 baseline 的 excess stitch 回來。它沒有 binary test matrix、positive/negative outcomes、未解釋測試集合、defective set、或 SCOMP 的逐輪 greedy 選 item 步驟。SCOMP 的 separability／success 性質不可移植到 ViT 分數。候選的逐 view 分位數 baseline 與 pointwise mean excess 是特定分解，但 min、分位數 baseline、overlap aggregation 均為已知算子。

- **新穎性風險：高（一般 min/overlap 算子）；中至高（精確分解配方）。**
- **保守措辭：**「以 covering-view 的低分位 baseline 下包絡搭配平均 excess，作為 ViT4TS stitch 前分數的操作性分解。」避免「group-testing decoder」「minimum-cover guarantee」「理論上去除背景」等表述。

### 2.2 Event-conditioned view exclusion（程式標記為 explaining-away）

**最近先例與相同處**

- **TSAD：** MMA 的 Dynamic Anomaly Filtering 以初始分數圈選疑似區段、以重建 normal values 替換後再評分，目的是降低鄰近 false alarms；這是 mask/repair/rescore 先例，但候選排除的是「與事件相交的整個視窗」，不重建輸入，也不重新跑 ViT。[S3-15]
- **視覺／影像 AD：** WinCLIP 的 context-excluding masked windows，以及 BoundarySupport 對修改背景後可用正常 patch support 的研究，都顯示遮除／改變局部上下文並非新概念；前者為視覺 prompt/window aggregation，後者特別提醒「像素未變」不代表完整上下文下的 embedding 不變，均不等於時間序列 view exclusion。[S3-23, S3-24]
- **統計 outlier 術語：** masking 通常指異常群集或另一異常使某真異常不易被辨認；swamping 指正常點因其他異常而被錯判。多重 outlier 研究在其參數分布假設下明確衡量兩種錯誤；generalized ESD 則示範 masking 與順序檢定的關係。不會自動等同候選的事件 mask 操作。[R2-02, R2-03, R2-11, R2-12]
- **Bayesian explaining away：** 在 collider（兩個原因指向共同效果）中，條件化觀察共同效果會使原因相依；得知其中一個原因可降低另一原因的可信度。[R2-09]

**差異與風險**

候選的事件 mask 是依 normal-calibrated sharp score 門檻所作的演算法 gate。它沒有明示原因變量、共同效果的生成模型、條件機率或 collider 結構。將高分事件視為一個 context 的解釋、並排除其共窗 view 對部分聚合項的影響，最多是「事件條件化的 context/view 排除」；不能據此稱為因果 explaining-away。預設 `gt` 分支只改 baseline 項、保留所有 view excess；`stitch` 分支則可能移除弱事件唯一可用的 view 分數證據。兩者都可能在錯誤 gate 下造成分數變化；是否降低鄰近正常點誤報而不損傷弱事件定位，需分別以弱事件 recall 與 normal FAR/episode 實測。

- **新穎性風險：中至高（精確的事件×covering-view 排除規則）；高（一般 mask/context exclusion 主張）。**
- **保守措辭：**「以 sharp-channel gate 產生事件遮罩，對事件外點重新聚合未與事件相交的 covering views。」將 explaining-away 明確限制為**操作性標籤**；將 masking/swamping 稱為待評估的失效型態，不宣稱已消除。

### 2.3 Empirical normal-tail transform 與外層門檻

**最近先例與相同處**

- **TSAD：** M²AD 在多感測器 TSAD 中由每 sensor GMM 誤差分布產生 p-values，再用加權 Fisher statistic 聚合，並以 training scores 的 Gamma moments 校準依賴下的聚合分布；官方程式直接實作 GMM CDF、加權 \(-2\log p\) 及 moment-fitted Gamma survival。[R2-04] ECAD 則以 LOO ensemble residual ranks 產生 sequential p-values，對一般 time-series dependence 的有效性是**近似**且依賴誤差序列／估計品質等假設，不是僅靠經驗 survival 的無條件保證。[R2-08]
- **尾端校準：** SPOT 是 streaming anomaly thresholding 的 EVT 先例。它與候選都處理高分尾端，但 SPOT 的精確估計步驟本輪未能從全文核實；不把它寫成與候選同一算法。[R2-10]
- **統計：** 經驗分布尾部、尾端外插及 dependent-score calibration 均有長期先例；「校準」一詞本身不構成新穎性。
- **視覺／影像 AD：** Round 1 所列影像工作包含 normal patch memory、context manipulation 等，但並非候選這種 per-timepoint empirical normal-tail 校準；它們不是這段校準公式的等價先例。[S3-09, S3-24]

**差異與風險**

TailCal 在 q99 以上固定使用指數尾（等價於 GPD 的指數特例 \(\xi=0\)），用 q99 以上樣本的平均 excess 估尺度，未估 shape、未報尾參數不確定性，也沒有尾模型診斷。M²AD 的 Gamma 校準針對 sensor-level p-values 聚合後的 Fisher statistic；候選則對異質 score 的 empirical survival 做 mapping，統計量、樣本單位和外插假設都不同。M²AD 的依賴校準概念已是直接 TSAD 先例，但不替候選的指數尾或 nominal p-value 背書。

`(n_gt+1)/(n+1)` 是經驗 survival 的平滑形式；有限樣本 conformal p-value 的 validity 需要測試點與 calibration scores 的適當交換性／時間序列方法的明示假設。時間點彼此相依、分數由同一批正常序列擬合、且上尾另作指數外插時，不能只靠 `+1` 推出 exchangeability validity。M²AD 的 Gamma moment fit 也非任意依賴下的通用精確檢定；GFisher 文獻顯示，依賴下不恰當的尾部近似可能扭曲小 p-values。[R2-05]

- **新穎性風險：高（經驗尾分數／指數外插一般概念）；中至高（特定 pooled-normal/LOBO 用法）。**
- **保守措辭：**「對 pooled normal score 施加經驗 survival 轉換，並以固定指數尾外插形成排序分數；最終 operating threshold 由 outer-LOBO 正常資料經驗選取。」在未證明有效性前，避免「valid p-value」「conformal」「保證 1% Type-I error」。

### 2.4 Dense Stouffer + sparse max + max-of-branches

**最近先例與相同處**

- **TSAD：** M²AD 是已發表的 dependence-aware multi-sensor score fusion；FlowFuse 將多個 detector/view 分數聯合建模並用分歧表徵不確定性。兩者均建立「異質異常證據需融合」的先例，和候選不是同一融合式。[R2-04；S3-08]
- **視覺／影像 AD：** Round 1 的 FE-CLIP、FreqAnchorAD 等已有多來源／頻率分支的 image AD 先例；它們降低「加一個分支再融合」的元件新穎性，但不提供本候選相依 score 校準的統計保證。[S3-21, S3-22]
- **統計：** Stouffer 對 z-scores 求和通常依賴獨立或明示的 covariance model；Futschik et al. 提出同時兼顧稀疏／密集替代的 global-null omnibus，逐一校準候選累積統計量後取最顯著結果，但其方法推導明示 p-values 獨立並以 null simulation 校準。[R2-07] Brown/GFisher 等則為 dependent p-values 的參數化組合／校準先例；Vovk et al. 建立任意依賴下 valid p-merging functions，但輸入必須先是 valid p-values。[R2-05, R2-06]

**差異與風險**

候選 dense 是兩個已轉換分數的 Stouffer 形式；sparse 是取較大 surprise；最後取兩分支各自 TailCal 後的最大值。兩支路與同時間的 score 通常相關；程式未為最後 `max(dense, sparse)` 再估一個單一 null-tail 分布。outer-LOBO 的 normal threshold 可以在指定評估設計上控制經驗 point FAR，但不會把輸出分數變成 p-value，也不自動建立跨序列、跨資料機制的 Type-I-error 保證。

- **新穎性風險：高（dense/sparse 組合及 max/omnibus 一般概念）；中至高（特定兩通道與分層經驗重校準）。**
- **保守措辭：**「比較 dense 與 sparse 兩種分數讀出，並以正常資料選取最終 decision threshold。」只有在直接校準完整 max statistic 的 null 分布、驗證相依假設及尾端誤差後，才考慮稱為 calibrated omnibus test。

## 3. 避免的術語與主張

| 不宜使用的說法 | 查核後較精確的說法 |
|---|---|
| 「group-testing/min-cover 保證」 | 「covering views 的 min-baseline 聚合」；SCOMP 的 greedy cover 與候選不同，且其理論限於 noiseless binary OR testing。[R2-01] |
| 「Bayesian explaining-away 已被實作／驗證」 | 「事件條件化的 view 排除」；explain-away 僅作操作性名稱，沒有 collider posterior 或因果估計。[R2-09] |
| 「已解決 masking/swamping」 | 「測試是否減少正常鄰域誤報，同時不降低弱事件定位」；分別以 normal FAR/episodes 與 weak-event recall 評估。[R2-02, R2-03] |
| 「TailCal 是 conformal p-value／任意依賴 valid p」 | 「經驗 normal-tail surprise 加指數尾外插」；`+1` 不等於交換性／時間序列有效性證明。[R2-06, R2-08] |
| 「最大校準分支就是 null-calibrated omnibus」 | 「分支各自經驗校準後取最大值；外層 LOBO 再選 operating threshold」。最大值未由候選內部重新校準。 |

## 4. Round 2 新穎性判斷

### 【事實】

1. 重疊 inference aggregation、同位置跨 tile 差異、TSAD 的 mask/replace/rescore、多 sensor dependent-score calibration、多分支融合、global-null omnibus 與時間序列近似 conformal calibration 均有文獻先例。[S3-06, S3-07, S3-15, S3-21, S3-22；R2-04–R2-08]
2. 本輪已讀 SCOMP、multiple-outlier masking/swamping、M²AD、GFisher、arbitrary-dependence p-merging、Futschik omnibus、ECAD 的相關全文段落；SPOT 全文取用受限，只作高層級 EVT 近鄰，不據此比較細節。[R2-01–R2-10]
3. M²AD 官方 repository 的 pinned tree 與 `src/models/gmm.py`、`src/m2ad.py` 已作 targeted source inspection；未執行程式。該 pinned tree 顯示公開實作路徑，但未見獨立 LICENSE 檔，故不對授權狀態作推論。[R2-04]

### 【推論】

元件新穎性主張風險普遍高；最可能保留辨識度的是更狹義、可識別的研究問題：固定 Stage 3 ViT4TS 契約，保存每個 timestamp 的每個 covering-view stitch 前分數 \(s_{j,t}\)，依共窗事件狀態分解其變化，並透過固定 renderer、query、reference memory、readout 的配對干預辨認路徑。它不應被描述成新 stitch operator、群體檢測算法、因果 explaining-away 或通用融合器。對本次有限來源「未找到完全相同 formulation」僅能支持**中等**風險判斷，不等同完整優先權檢索。

### 【建議保守主張】

> 「重疊視窗聚合、view disagreement、事件遮罩後的重評、reference/context 操作、多來源分數融合及 dependent-score 校準均有既有先例。本研究不主張這些元件本身首創；我們檢驗的是，在固定 ViT4TS 契約下，同一 timestamp 的 covering-view stitch 前分數能否依共窗事件狀態作可重現分解，並以配對控制區分 renderer、query-context、reference-memory 與 readout 路徑。就本次列明的查核來源，未找到完全相同的 TSAD formulation；這是有限查核結果，不是全球優先權判定。」

**可識別性底線：**先將 natural placements 的共窗事件關聯與配對干預效果分開；不得把前者稱因果。對融合器直接評估完整最終 max 分數在 held-out normal bases 的 FAR 與尾端穩定度；對事件排除同步報 weak recall、strong coverage、normal point FAR 及 false-alarm episodes。遵守 brief 的 label-free routing、outer-LOBO 門檻、base 為統計單位及既有 CONFIRM 封存規則。[STAGE3_BRIEF.md §3–5]

## 5. 查核限制與執行狀態

- 搜尋為定向公開文獻與 repository 查核，不代表窮盡所有 TSAD、影像 AD、統計／多重檢定、專利或非公開來源；「未找到」不能推出不存在。
- M²AD 程式僅 targeted read，不是完整 source audit 或 reproduction；SPOT 的原始 PDF 無法由本環境文字擷取，故僅列 FT-partial。
- 本輪沒有執行任何論文程式、模型、GPU 工作或 CLIP forward；新增 encode = **0**。沒有讀取 CONFIRM、沒有更動 Stage 1／Stage 2、沒有 commit／push／merge。

## 來源

來源完整書目、URL、全文深度與程式查核狀態見 [`sources_round2.csv`](sources_round2.csv)；Round 1 來源仍見 [`sources.csv`](sources.csv)。
