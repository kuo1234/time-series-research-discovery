# E2｜六類方法方向的新穎性獨立查核

**查核基準日：2026-12-02**

## 摘要

1. **範圍聲明：**brief 未凍結正式六候選；本文把「逐 timestamp × 覆蓋視窗 × 共窗事件的分解」與五個指定近鄰列為六個審查分類，不代表正式候選清單。
2. **最直接的概念近鄰是 Buglakova tile-mismatch：**同一輸出位置由不同重疊 tile 預測時比較差異，已構成跨視窗一致性診斷先例。[E2-07][FT] [E2-08][CODE]
3. **MMA 已有 anomaly-mask/reconstruct/rescore：**Dynamic Anomaly Filtering 先定位疑似異常區、以模型重建正常值替換，再重跑並重算分數；不能把「事件移除後重評」或「減少鄰域誤報」單獨主張為新。[E2-05][FT] [E2-06][CODE]
4. **Anlu 已明確提出 counterfactual supervision：**同一 query 配兩種 reference，依正常規則得到不同標籤；不可泛稱「首次將反事實用於 TSAD」。其目的不是分解 ViT4TS 的視覺輸出分數。[E2-03][FT]
5. **SCRA-CLIP 已涵蓋多尺度局部 context deviation、gated/bounded residual 視覺修正；α-entmax 已在 frozen CLIP 最後視覺注意力層用於 dense prediction。**這些元件本身新穎性低。[E2-01][FT] [E2-02][FT]
6. **最可辯護但仍屬中等風險的差異：**不是「看跨窗分數是否一致」，而是在固定全域 renderer、memory 與 readout 契約下，對同一時間點估計覆蓋窗間穩定項與事件共窗相關項，並用配對干預分別定位 query/context、reference、renderer、readout 的貢獻。
7. 本次有限查核未找到完全相同的 TSAD 輸出分解設計；這是**檢索範圍內未見**，不是優先權證明、全球首創結論或可專利性意見。
8. **實作釋出更正：**Anlu s38000 推論權重以 Apache-2.0 發布；TSB-AD 整合 PR #85 可公開檢視但仍未合併到 upstream `main`，模型卡明示未釋出 optimizer／training paths。[E2-04][META] [E2-10][CODE]

## 1. 範圍與證據規則

### 1.1 六個審查分類

本文審查下列六類方法方向：

1. **本研究方向：**ViT4TS 同一 timestamp 的多個 covering-window 分數，拆解跨窗穩定證據與事件共窗造成的分數變化，並以干預定位來源。
2. **SCRA-CLIP：**多尺度局部脈絡偏差與 gated visual adaptation。
3. **Sparse Attention：**frozen CLIP 最後視覺 attention 的 α-entmax 正規化。
4. **Anlu：**reference-conditioned counterfactual supervision。
5. **MMA：**Dynamic Anomaly Filtering（DAF）。
6. **Buglakova et al.：**tile-mismatch 診斷。

Brief 說明研究問題與證據界線，但未列出正式凍結的六候選；以上是依現有研究報告／本次指定查核對象組成的**審查分類**，不得寫成 brief 已正式選定的候選。[內部範圍：`AGENT_BRIEF.md:5-12`]

### 1.2 記號與查核界線

- **[FT]** 查讀原始論文全文中與方法／結果相關段落；不等同逐頁通讀。
- **[CODE]** 查核作者／官方 repository 的相關程式、README 或授權線索；只代表表列路徑的目標式查核。
- **[META]** 查核發布頁、GitHub API metadata、PR 狀態或模型卡；不冒稱原始碼審計。
- **[ABS]** 僅摘要或搜尋摘錄。本報告核心方法判斷以 [FT] 為主。
- 「高／中」指**新穎性風險**：高代表核心元件已有直接先例；中代表找到相鄰概念，但仍可能有可精確界定的問題／識別差異。
- 「未找到」只涵蓋 `sources.csv` 所列來源及本輪有限檢索，不表示不存在其他論文、專利或未公開工作；不構成法律優先權／自由實施意見。

## 2. 逐類比較

| 審查分類 | 最近先例與已查核內容 | 新穎性風險 | 可辯護的差異／不可主張事項 |
|---|---|---|---|
| **1. 跨覆蓋窗 timestamp 輸出分解＋路徑干預** | Buglakova 直接比較同一像素在兩個重疊 tile 的 valid-overlap 預測；MMA 會遮蔽估計異常段、以重建正常值替換後重新評分；Anlu 以 reference-conditioned counterfactual labels 迫使模型使用 reference。[E2-03][FT] [E2-05][FT] [E2-07][FT] | **中（目前最值得守，但非低風險）** | 差異必須落在**同一 timestamp × 每個 covering view × 共窗事件因素**的輸出分解及可識別路徑：renderer 固定／重估、query token、reference memory、readout 分開比較。單獨「跨窗 score dispersion」「同點不同窗不一致」「leave-event-out 再評分」已有直接近鄰，不能當新穎點。有限查核未找到完全相同的 TSAD 公式／factorial，但不可寫「全球首次」。 |
| **2. SCRA-CLIP 局部 context deviation／gated residual** | SCRA-CLIP 使用 3×3／5×5 空間平均池化形成多尺度 context，對 patch 特徵算 deviation，再用分開 gate 融合 context／deviation，以幅度受限 residual 更新正規化視覺特徵；CLIP encoder frozen，並配有 vMF prototype-conditioned prompting。[E2-01][FT] | **高（若主張元件新）／中（若主張不同 TSAD 識別問題）** | 「局部脈絡偏差」「多尺度 pooling」「gated/bounded residual」「frozen CLIP adapter」都已有非常接近先例。最多可主張其影像 ZSAD 設定沒有處理時間序列 line-plot 的重疊窗共事件效應；但只把 CGVA 移植到 ViT4TS，屬應用改造，不能單靠換資料型態推定方法新穎。 |
| **3. α-entmax CLIP attention** | Sparse Attention 原文以 inference-time α-entmax（主要 α=1.2）替代 frozen CLIP 視覺最後一層／少數末層 softmax，檢驗 qk 與 qq/kk/vv 等 self-correlation attention，測 dense segmentation 及 fine-grained retrieval。效果依原注意力擴散程度而變；ViT-B/16 的 vvv 組合有退步例。[E2-02][FT] | **高（若主張 sparse attention 或其 CLIP 化）／中（若只報 TSAD 專屬實證）** | α-entmax、末層稀疏化和凍結 CLIP 均是既有方法。可研究其是否降低 ViT4TS 的事件共窗 context，但不能宣稱這些操作新，也不能從 image segmentation 結果外推弱異常安全、長事件保持或 FAR 不退步。需要與原 softmax、identity/V-V 類 attention、簡單讀出控制對照。 |
| **4. Anlu counterfactual supervision** | Anlu 一筆訓練單位含同一 query、兩個支持不同正常規則的 references；在兩 reference label 不同的位置，忽略 reference 的 detector 無法同時符合兩標籤。它對 frozen TSFM 加 reference memory、zero-init gated adapters。論文報告 350 條 TSB-AD-U 上 VUS-PR 0.607，對照 frozen TSFM 0.542；reference 清零時降至 0.499。[E2-03][FT] | **高（若主張 counterfactual TSAD、reference-conditioned labels 或 gated adapters）／中（若主張 ViT4TS 輸出歸因）** | 「首次在 TSAD 使用 counterfactual」「首次使用零初始化 gated adapter」均不可主張。Anlu 的反事實回答「正常規則由 reference 決定時，此 query 應被判什麼」；本研究方向則嘗試在同一輸出時間點分離視窗內其他事件改變分數的路徑，問題、干預單位、輸出量不同。二者仍有反事實概念重疊，需明文承認。 |
| **5. MMA Dynamic Anomaly Filtering** | MMA 在 inference 先以 window-level reconstruction score 的訓練 3σ 門檻找可疑窗，再以 patch score 找異常區段；遮蔽並由 MLP-Mixer 重建正常值，將處理後窗送回模型第二次重建／重評，以降低異常片段干擾鄰近正常區的重建誤差和誤報。論文對移除 DAF 的 ablation 報告平均 VUS-PR 下降 3.18%、F1-(PA%K) 下降 5.17%。[E2-05][FT] | **高（若主張 mask/replace/rescore 或鄰近誤報 mitigation）／中（若主張分解 output component）** | 官方程式的 `model/patch_detector.py::rejudge` 有相應兩階段流程。它是 reconstruction detector 的局部 anomaly remediation，不將同一時間點不同覆蓋窗分數分成穩定項和事件共窗項，也不分離 CLIP query/reference/renderer/readout。可守的差異限於後者的測量與識別設計。注意 repo 中 `anomaly_mode="dynamic"` 另是 `toolkit/get_anomaly_score.py` 的分數轉換，不等同 DAF。[E2-06][CODE] |
| **6. Buglakova tile-mismatch** | 論文提出 tile mismatch 與 train/eval disparity 指標；在有效重疊區比較不同 tile 對同位置的預測，報 max distance 與 median \(1-\mathrm{Dice}\)，研究其與 tile-wise feature normalization、sliding-window stitching artifact 的關係。[E2-07][FT] 官方 `no_tiling/metrics.py::quantify_tiling_mismatch` 會裁掉 ERF halo 後比較重疊輸出，並計算輸出差與分類差異。[E2-08][CODE] | **高（若主張同位置跨 tile/view prediction disagreement diagnostic）／中（若主張事件條件化的時間序列因果分解）** | 這是本研究方向最直接的概念先例。不可主張「首次比較同一位置的多個 overlap-window/tile 預測」。可主張的區隔只能是：ViT4TS 對時間序列視窗分數，將不一致條件化於共窗事件，並以固定 renderer／memory/readout 的反事實分別識別路徑，而不是單純量測分割輸出在重疊像素的差異或診斷 normalization artifact。 |

### 2.1 Anlu 釋出狀態：權重、推論整合與訓練碼分開判定

- **已驗證事實：**HF `thu-sail-lab/Anlu` 模型卡標示 Apache-2.0，發布 `s38000` Safetensors 推論 checkpoint，並明確說明 optimizer state 與 training paths 未包含。[E2-04][META]
- **已驗證事實：**模型卡提供 `from TSB_AD.models.Anlu import Anlu` 的使用範例；但 upstream `thedatumorg/TSB-AD` 查核時的 `main` recursive tree 未列出 `TSB_AD/models/Anlu.py`。[E2-04][META] [E2-09][CODE]
- **已驗證事實：**TSB-AD PR #85「Add Anlu to TSB-AD」是公開、未合併 PR，含 `TSB_AD/models/Anlu.py`、`TSB_AD/models/anlu/` 架構與 dispatcher / hyperparameter 變更；PR 將其定位為 frozen s38000 inference integration。[E2-10][CODE] [E2-10][META]
- **判斷：**精確說法是「官方權重公開；可見的 TSB-AD 推論整合存在於未合併 PR／作者模型卡所指版本；訓練路徑未隨該權重卡釋出，公開訓練碼未在本次確認」。不應寫成完全沒有 Anlu 程式，也不應把推論 integration 說成可重訓的完整原始訓練 pipeline。

### 2.2 MMA 程式查核：避免名稱相似造成誤引

- PVLDB 原文 §3.6 說明 DAF 的定位、patch 區域估算、替換、第二次重建與分數重算；§4.6 有 DAF ablation。[E2-05][FT]
- 官方 repo 的 `model/patch_detector.py` `PatchDetector.rejudge` 與 `PatchContrastDetector.rejudge` 實作先看 window error，接著 patch error、構造遮罩、重建並重評；程式與論文機制一致到同一方法家族，但實作細節（例如估計中心、區段長度及最多 40% patch 上限）應以程式為準，不可把論文示意圖當逐行程式規格。[E2-06][CODE]
- `main.py` / config 中 `anomaly_mode` 的 `"dynamic"` 是 score mode；repo 另有 `toolkit/get_anomaly_score.py::get_dynamic_scores`。該名稱不是 Dynamic Anomaly Filtering 的實作證據，DAF 的查核點是 `rejudge`。[E2-06][CODE]

## 3. 新穎性結論與可採用的主張邊界

### 已驗證事實

1. **元件層級的先例很密集。**多尺度 local pooling/context deviation/gated residual、CLIP attention sparsification、counterfactual supervision、異常區替換後 rescore、以及同位置跨重疊 tile 預測比較，分別都已可在指定原始來源中找到。[E2-01][FT] [E2-02][FT] [E2-03][FT] [E2-05][FT] [E2-07][FT] [E2-06][CODE] [E2-08][CODE]
2. Buglakova 的 tile-mismatch 與 MMA 的 DAF 分別先佔了「同位置多 view 不一致診斷」與「移除疑似事件、減輕鄰域污染」兩側；把兩個概念放在一起仍不會自動產生新穎性。[E2-05][FT] [E2-07][FT]
3. 本研究內部結果曾在固定 renderer 事件移除條件觀察到 final token／P-OEWK query 分數變化，也有 I1 full LMP 的 query/reference/renderer 分解；這些是研究機制線索，不是新穎性證明或泛化效能結論。[E2-11][CODE] [B_ATTENTION_REPORT.md:53-71,137-155] [F_ALTERNATIVES_REPORT.md:18-27]

### 合理推論

1. 最可辯護的貢獻不是某一算子，而是**問題表徵＋識別協議**：對相同 timestamp 收集其各 covering views，將事件共窗狀態與分數差異連結；控制 renderer 是否重估，固定 query/reference memory 與 readout 的 factorial contrasts；再比較未平滑、未 stitch 的中間分數，防止把 postprocessing 效應稱為 encoder halo。
2. 為免和 tile-mismatch 只剩任務換域之差，論文至少要提供：
   - 明確的 \(s_{j,t}\) 覆蓋窗分數與「穩定項／共窗項」估計式及其識別假設；
   - 同一 base、同一 timestamp、配對 placements，而非把時間點或重疊視窗當 iid；
   - 固定 global renderer 對照、重估 renderer 對照、固定 query token 的 memory leave-out、固定 token 的 readout ablation；
   - 對 nearest simple controls 的增量：tile mismatch 型 dispersion、MMA 型 mask-rescore、普通 overlap aggregation／min/max/mean、原始 ViT4TS；
   - 避免用被目標事件本身改變的總序列統計量當無條件「因果分量」；觀察到 placement 相關只能稱 association，受控 counterfactual 才能支持該路徑的因果解讀。
3. 即使上述設計完整，結論也宜寫成「提出／評估一個事件條件化跨覆蓋窗分解與識別 protocol，並在 ViT4TS 上驗證」，不要僅因它用在 ViT4TS 就宣稱新 detector 或第一個 cross-window method。

### 未驗證假說／未完成查核

- 尚未做窮盡文獻搜尋、專利搜尋或系統性 citation graph review；沒有證明全球文獻中不存在與第 1 類完全相同的方法。
- 本報告不測試六類方法在目前 ViT4TS 數據上的新效能；注意力、adapter、filtering 的效能與 no-harm 條件仍須各自預註冊和實驗驗證。
- SCRA-CLIP 原文稱 code 將於 publication 後公開；截至查核日，本次未確認官方 repo。Sparse Attention 亦未確認論文官方程式。公開可讀論文不等於程式／權重採相同授權。[E2-01][META] [E2-02][META]
- Buglakova artifact 的 `setup.py` metadata 寫 `license='MIT'`，但查核的 repository 根目錄 listing 沒有獨立 `LICENSE` 檔；因此本報告記錄 metadata 宣告，不據此擴張成完整法律授權審核。[E2-08][CODE]

## 4. 建議用語

**建議採用：**

> 「既有 tile-mismatch 工作已比較同一像素在不同重疊 tile 的預測差異，MMA 已用異常區重建替換後重評，Anlu 已以 reference-conditioned counterfactual supervision 訓練 TSAD。本文不主張上述元件首創；我們研究的是，在固定 ViT4TS renderer、memory 與 readout 契約下，如何對同一時間點的重疊視窗分數依共窗事件條件化，並以配對干預辨認 query/context、renderer、reference 與 readout 的不同作用。就本次查核來源而言，未找到完全相同的 TSAD 輸出分解與識別設計。」

**不建議採用：**

- 「首次將 counterfactual 用於 time-series anomaly detection」。
- 「首次提出跨窗／跨 tile 的同位置預測差異」。
- 「首次以 mask-and-rescore 消除異常污染／halo」。
- 「首次用稀疏注意力、entmax、局部 context deviation 或 gated residual 改善 CLIP patch 表徵」。
- 「注意力 context 是唯一因果來源」或「反事實一致性已證明能提高 detector 效能」。

## 5. 主要核對來源

完整查核深度、官方 artifact 狀態與範圍限制見同目錄 [`sources.csv`](sources.csv)。本報告僅審查方法新穎性及來源公開狀態，沒有修改任何既有研究資料、訓練模型或存取 CONFIRM 資料。
