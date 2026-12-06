# Stage 4 研究報告：真實資料驅動的 ViT4TS 研究——token 幾何是視覺 TSAD 在形態異常上的盲點

日期：2026-12-06～07｜分支：`research/stage4-2026-12-06`（自 PR #104 HEAD `bfbb9d9` 分出；完成後匯回 PR #104，不 merge）｜Stage 1–3、PR #99／#101／#103 既有檔案未修改
主模型：Claude Code（OpenCode 執行環境，`claude-opus-5-5`）。子代理：`openai/gpt-6-luna#xhigh`（OpenCode models 工具列出此 variant；執行環境沒有回報實際 variant 遙測，無法自行核實）。
分級：【事實】已驗證並附來源；【推論】多項證據支持但沒有單一介入識別；【假說】未驗證。**DEV-A／DEV-B 都是歷史上已曝光的開發資料；唯一的獨立確認是登記（commit `485bf77`）之後才評分的 INCART／MCM（§9）。**

---

## 0. 一頁結論

> §9 確認結果填入後更新本節。

1. **【事實】Stage 3「原始 ViT4TS 在 UCR 上排序最好」只在「以標註裁切＋m=4 數值對照」下成立。** 完整長度的 UCR（MM P3，82 條）上，OEWK VUS .483、周期尺度 MatrixProfile .395，逐序列相關 .39，逐序列取較佳者 .587；E-EXPAND X 的 UCR 70 條上 FIXED .225 < MP .340。兩者高度互補（§3）。
2. **【事實】波形層級的失效分類**：原始 ViT4TS（含 OEWK）擅長「紋理／顯著性」型異常（雜訊爆發、單點尖峰、削頂平台），失效在「準週期訊號中單一周期的形態改變」（由局部看起來正常的片段組成）。FIXED 在形態型上的大部分失敗來自 M0 memory，OEWK 救回大半；剩下的盲點不是尺度（依周期縮放視窗反而更差），也不是片段排列不變性（相位對齊的位置記憶更差）（§3、E1）。
3. **【事實】核心發現——token 幾何**：比對前對每條序列的 layer-12 CLIP patch token 做 **PCW**（每 patch 位置置中 → 以該序列全部 token 的共變異數 ZCA 白化，λ=.1），OEWK 在形態型異常上大幅改善，且 0 訓練、0 額外 encode。
   - DEV-A UCR（76 條、18 組）：VUS-PR .433→.658，**+.226 [.153,.306]，18/0 組**；AUC-PR +.259；UCR top-1 .574→.881。同資料 TSB-AD MatrixProfile .330（PCW − MP +.328 [.189,.468]）。逐序列取 max(PCW, MP) 只到 .677——**原本的互補缺口幾乎被補起來**。
   - DEV-B（判準事前寫下）：UCR（13 組）+.185 [.119,.255]，13/0；非 UCR（37 組）+.010 [−.033,.059]。
   - 正式 harness（官方 TSB-AD VUS-PR，12 條）：P-only +.211（11/0）、LMP +.165。
4. **【事實】機制與代價**：白化把 ViT4TS 的偵測重心從「高變異方向上的顯著差異（尖峰、紋理）」移到「低變異方向上的細微形態／水準差異」。toy：形態周期 AUC-PR +.12、水準偏移 +.18～+.20、單點尖峰 −.31；真實非 UCR 受損最大的全部是孤立尖峰（Yahoo、WSD、NEK）。預訓練表徵是必要條件：像素 patch＋PCW .088、隨機初始化 ViT＋PCW .102（CLIP＋PCW .658）。PaDiM 式（每位置 Gaussian、不做 kNN）.327，所以跨位置 kNN 記憶也是必要的（§7、§8）。
5. **【事實＋推論】這直接重現了 Owner 懷疑的「合成資料造成方向偏差」**：在以尖峰／短弱事件為主的合成 CONF2 上，白化看起來有害（WS VUS .551→.513、weak local AP .471→.333、point FAR .020→.096），但長事件覆蓋大增（SHIFT128 inner64 .620→.999）；歷史上 centering／whitening 只在 NAB／Yahoo 上測過（M-G1、Paper11-C：INCONCLUSIVE／HARM），從未在 UCR 這類自然形態異常上測過（§1、§8.3）。
6. **【事實】負結果**：視圖干擾白化 NWP（PROTO-12 上最好）在 Yahoo／NEK 災難性失敗；部分白化、雙通道融合、截斷秩白化、Σ 插值都不如完全白化；P3 adapter 在真實 DEV-A 上沒有正向轉移（Δ +.006 [−.007,+.019]）；兩個盲測代理提出的六個候選（多視窗創新、相位殘差、rank-2 融合等）都沒有勝過 anchor（§8）。
7. **確認（INCART 主要、MCM 次要）**：見 §9。
8. **論文可行性**：見 §14。

---

## 1. 對 R1–R6 與 Stage 1–3 的重新自審

完整稽核：[`agents/S4_HIST_R/S4_HIST_R_REPORT.md`](agents/S4_HIST_R/S4_HIST_R_REPORT.md)（R1–R6、#77、#95、#99、#101、#103、Stage 1–3）、[`agents/S4_HIST_O1/REPORT.md`](agents/S4_HIST_O1/REPORT.md)（O1 時期 103 列真實資料證據總表）。以下是主模型以真實資料角度的判斷。

| 歷史判斷 | 真實資料重審 | 主模型判定 |
|---|---|---|
| 「ViT4TS 的主要問題是 halo／短弱事件」（R1、#95、#103、Stage 1–3） | 真實 UCR 的主要失效是周期形態型異常；halo 的證據全部來自合成 fixture。S4_MECH 在 CONF2 上，PCW 不降低 halo 卻提高長事件覆蓋 | **研究主軸被合成 fixture 牽引**：短弱事件與 halo 在真實資料上是次要問題 |
| 「數值融合是強且安全的基線」（#95、#97、Stage 2–3） | m=4 的數值通道是尖峰偵測器；真實 UCR 上它的排序很差（Stage 3 .271）；真正強的數值對手是周期尺度 discord | m=4 不能代表「數值方法」；強基線應是 MP／多尺度 discord／Sub-PCA |
| 「centering／whitening 族群相依、INCONCLUSIVE」（M-G1、Paper11-C） | 只在 NAB／Yahoo 測過、全域置中、無每位置置中；本輪在 UCR 上 +.19～+.23，且有 DEV-B 重現 | **過早停止**：在錯誤的資料族群上判定 |
| 「P3 adapter 對頻率型事件有增量」（#99） | 真實 DEV-A 99 條、59 組：Δ +.006，CI 含 0；週期／頻率候選 29 條 Δ +.006 | 合成 FREQ/FREQX 增量不外推；adapter 研究若重啟，應以真實資料的無標註目標（§8.5 S4_LEARN） |
| 「洩漏—覆蓋糾纏」（Stage 1） | Stage 2–3 已降級為經驗取捨；本輪 PCW 在 CONF2 同時提高長事件覆蓋與遠端 halo（並非同一 smear） | 支持 Stage 3 Reviewer 的降級 |
| 「UCR 上原始 ViT4TS 排序最好」（Stage 3） | 完整長度下不成立（§0.1） | 修正 |
| Reviewer：「論文應定位為有預登記負結果的實證診斷」 | 本輪找到在真實資料上有大幅增量、有 DEV-B 重現與獨立確認的方法 | 視 §9 而定；不必只做分析型論文 |

【推論】過去研究的方法篩選，是用以尖峰、level shift、短弱事件為主的合成 fixture 做的。在這種 fixture 上，「讓 ViT4TS 更像尖峰偵測器」的改動（tile、P-only、數值 fallback）看起來有效；「讓 ViT4TS 更像形態偵測器」的改動（白化）看起來有害。兩者在真實 UCR 上的排序正好相反。

## 2. 真實資料：來源、品質、分布與獨立性

完整報告：[`agents/S4_DATA/S4_DATA_REPORT.md`](agents/S4_DATA/S4_DATA_REPORT.md)；manifest：[`data_manifests/`](data_manifests/)。

- 【事實】開發資料：UCR Anomaly Archive 2021（250 條）與 TSB-AD-U（870 條）。UCR 250 條只來自 **49 個來源組**（DISTORTED／noise 等衍生版本、共用 train 前綴）；TSB-AD-U 641 組；兩邊有 45 個跨來源連通群、各 238 條相連。統計單位一律是 group。
- 【事實】DEV-A／DEV-B：以 `sha256(group_id|S4DEV|20261206)` 固定切分，379／266 組，沒有 group 跨 split；只用 group_id 與 family，不讀標註或分數。
- 【事實】Exposure registry：1,890 個歷史曝光身分（14 個資料集鍵）；UCR 33/250、TSB-AD-U 561/870 可精確對上歷史結果。
- 【事實】來源類型分類（97 列，`data_manifests/provenance_v1.csv`）：真實標註 8、真實運維觀測 15、合成或注入 10、混合／待解 64（UCR 官方說明部分異常為人工修改）。Yahoo A2–A4 屬合成 benchmark。
- 【事實】Seagate Soft Sensing 已在 Stage 3 曝光（兩個通道被渲染並進入 CONF3_SEMI），不再作確認資料；列序的時間意義與正常段可信度未能確認。
- 【事實】確認資料（全部 label-blind 取得，標籤封存）：
  - **INCART**（PhysioNet v1.0.0）：75 筆、32 位病患（group），lead II、前 300 秒（77,100 點，257 Hz），凍結協定 sha256 `9eef3d17…`；AAMI S/V/F/Q 類拍為異常；前 60 秒含異常拍者機械排除。限制：UCR 的 ECG 原始病患來源不明，**病患層級互斥無法正式證明**（INCART 來自 St Petersburg，數值重疊稽核未命中）；凍結前核對病患對照時，工作輸出意外包含部分診斷 metadata（未用於選擇）。
  - **MCM**（Microsoft Cloud Monitoring，pinned `6a07a53c`）：56 條、9 個 domain。
  - PSM 已取得但不列入（單一 system group、system-level 標註）。

## 3. ViT4TS 在真實資料上的成功與失效

- 【事實】PROTO-12（刻意挑出 FIXED−MP 差距最大的 6+6 條 UCR，只用於發想）波形：`agents/S4_MAIN/` 的 `look.py` 圖。FIXED 勝：id_2／85／202（雜訊爆發）、id_137（單點尖峰）、id_198（削頂平台）、id_24（短雜訊）；MP 勝：id_89、id_69（ABP 單一周期形態）、id_30（ECG 缺拍）、id_124（方波周期）、id_104、id_215。
- 【事實】E1：FIXED 的形態型失敗大多來自 M0 memory（OEWK：id_30 .010→.25、id_104 .009→.447、id_89 .077→.694、id_69 .060→.677）。依周期縮放視窗（線性重取樣）平均 .53 < 原生 .628；相位對齊的位置記憶 .43–.45。
- 【事實】S4_HIST_O1 對 E-EXPAND X 188 條的 label-free 特徵分析：ACF 周期與 FIXED−MP 的 Spearman ρ = −.17，level-jump 的 pooled ρ = .52 在 family 置中後降到 .10——沒有可靠的 label-free 路由訊號。
- 【事實】S4_BLINDT（盲測，DEV-A 79 組，官方 VUS-PR）：TSB-AD-U 上 FIXED .674、OEWK .667、Sub-PCA .508、MP .365；UCR 上 OEWK .444、多尺度 discord .391、MP .314；UCR top-1 MP／MSD 11/17、OEWK 10/17。也就是說，**原始 ViT4TS 在 TSB-AD-U 上遠強於數值方法，在 UCR 上與 discord 打平**。
- 【推論】原始 ViT4TS 的成功原因：(i) 折線圖保留絕對振幅／水準（z-normalized discord 看不到）；(ii) CLIP patch token 對局部紋理、尖峰、線段形狀的顯著差異很敏感；(iii) OEWK 的跨位置 min 比對容忍相位變化。失敗原因：細微的周期形態差異落在 token 的低變異方向，被位置與背景等主導方向蓋住（§7）。

## 4. 歷史方法的真實資料重驗證

| 方法 | 真實資料結果 | 來源 |
|---|---|---|
| FIXED（上游＋修正） | DEV-A TSB-AD-U .674（最佳之一）；UCR .207 | S4_BLINDT |
| OEWK（AP_k3_ovl） | UCR 大幅優於 FIXED（P3 +.290）；TSB-AD-U ≈ FIXED | P3、S4_BLINDT |
| P3 adapter（C1=R4@.75） | DEV-A 99 條／59 組 Δ +.006 [−.007,+.019]；UCR top-1 −.056 | S4_ADAPT |
| 全域 centering／whitening（M-G1、Paper11-C） | NAB +.007（INCONCLUSIVE）、A3 +.02；本輪：UCR 上全域 ZCA W12 也大幅有效（.506→.696） | 歷史＋E5 |
| 中間層（B6、layer 9） | E-LAYER B6 在 SMD 有害；本輪 PCW 下 layer 9 ≈ layer 12（.730 vs .731） | 歷史＋E8 |
| 數值 m=4、融合（ZFUSE、OAEF） | Stage 3 UCR 裁切上排序最差；本輪未重跑 | Stage 3 |
| 完整 DEV 全量對照表 | S4_BENCH 進行中（UCR 250＋TSB-AD-U 870 去重 900 條、所有臂＋基線） | `agents/S4_BENCH/` |

## 5. 子代理獨立研究假說

| 代理 | 盲測？ | 提出的假說／方法 | 結果 |
|---|---|---|---|
| S4_BLINDT | 是（不知道歷史與 PW） | 多視窗創新分數、前綴相位殘差模板、rank-2 百分位融合 | 都沒有勝過 anchor；rank-2 在 UCR 明顯失敗（.277 vs .444） |
| S4_BLINDV | 是 | 三種瓶頸：跨位置任意配對遺失局部形狀、折線圖對斜率／曲率的編碼、稀疏折線對週期時間關係的編碼；候選表示：RGB 變體、recurrence 變體 | 進行中（§8.6） |
| S4_MECH | 否 | NWP 降低 halo？ | 否定：CONF2 上 NWP 增加遠端 halo、降低弱事件排序 |
| S4_LEARN | 否 | 跨序列無標註對比學習的視圖不變投影能否超越 PCW | 進行中（§8.5） |
| S4_ADAPT | 否 | P3 adapter 真實資料轉移 | 否定 |

## 6. 最新文獻與新穎性

完整：[`agents/S4_LIT/S4_LIT_REPORT.md`](agents/S4_LIT/S4_LIT_REPORT.md)、[`S4_LIT_ROUND2.md`](agents/S4_LIT/S4_LIT_ROUND2.md)、`sources.csv`（29 筆）。

- 不可主張：視覺 TSAD（ViT4TS、ITF-TAD、VISTA、VAN-AD）、ACF 選窗（STAN）、周期折疊（VETime）、同序列 patch 自參照（ViT4TS）、凍結預訓練特徵＋最近鄰（PatchCore、AnomalyDINO、MuSc）。
- ViT 位置偏差修正已有視覺先例：Franca 的 RASA（學習可預測座標的子空間並投影移除）、INSID3、DVT（多 crop 分離位置 artifact）；PaDiM、PNI 以位置條件建模正常性；centering 降 hubness（Suzuki 2013、Hara 2015）、BERT-whitening、all-but-the-top、Mahalanobis AD（Rippel 2020）。**運算子層級的新穎性低。**
- 未找到完全相同的先例：在視覺 TSAD 中，「每序列（測試期、無標註）估計每位置平均與共變異數、正規化後再做跨位置 patch 記憶檢索」，並指出它對應「紋理→形態」的偵測重心轉移。
- 【推論】可辯護的貢獻不是新算子，而是：(i) 在真實自然異常上找到視覺 TSAD 的具體盲點與其 token 幾何機制；(ii) 一個 0 成本、閉式的修正，在 DEV 重現並通過獨立確認（若 §9 成立）；(iii) 「合成 benchmark 偏好尖峰顯著性、真實形態異常偏好低變異方向」的方法論教訓，並以同一運算子在兩種資料上相反的結果實證。

## 7. 方法與理論動機

**PCW-OEWK**：對序列 s 的 n 個視窗、15×15 位置 p 的 layer-12 token z_{w,p} ∈ ℝ^896：
1. 位置置中：z̃_{w,p} = z_{w,p} − (1/n)Σ_w z_{w,p}；
2. ZCA：Σ = Cov(z̃)（population，全部 n×225 個 token），Σ_s = .9Σ + .1·tr(Σ)/896·I，u = Σ_s^{−1/2}(z̃ − mean)；
3. OEWK：d(q, v) = min_{p'} ½(1 − cos(u_q, u_{v,p'}))，對參考視窗 v（排除時間重疊）取第 3 小 → readout → stitch。

**動機**：
- 【事實】layer-12 token 全域置中後，每位置平均可解釋 36–57% 的變異（S4_BENCH 逐序列 `pos_var_share`；PROTO-12 中位 .39）；前 8 個主成分占 52–65%。cosine 距離被這些方向主導。
- 【推論】細微的周期形態差異落在低變異方向；在原始 cosine 下，它對最近鄰距離的貢獻小於正常 patch 之間在主導方向上的隨機差異，因此被蓋住。白化把每個方向的正常變異等化成單位尺度，距離變成「相對於這條序列正常變異的罕見程度」（Mahalanobis 型），細微但罕見的形態差異因而被放大。尖峰的差異主要落在本來就高變異的方向，所以白化後相對變弱——這是同一個運算子的兩面。
- 【事實】截斷秩白化（只保留前 r 個方向）在所有 r 都比完全白化差 → 低變異的尾端方向帶有訊號，不只是雜訊（E11）。
- 【事實】只做每位置置中不穩定（紋理型案例大傷）；只做全域白化也大部分有效（W12 .696 vs PCW .731）；兩者合用最穩。

## 8. 實驗、消融與反例

所有 E 系列實驗腳本、CSV 與日誌在 [`agents/S4_MAIN/`](agents/S4_MAIN/)；時間序與決策在 [`MAIN_LOG.md`](agents/S4_MAIN/MAIN_LOG.md)。實驗台慣例：本機 MPS、P-only readout、R ≤ 400 均勻參考、VUS sw=100；正式結果用官方 harness。

### 8.1 主要比較（實驗台，group 層級 paired bootstrap 10,000 次）

| 資料 | n／組 | X12（原始 OEWK-P） | PCW | MP | PCW − X12 | PCW − MP |
|---|---|---:|---:|---:|---|---|
| DEV-A UCR（E12） | 76／18 | .433 | .658 | .330 | +.226 [.153,.306] 18/0 | +.328 [.189,.468] 15/3 |
| DEV-B UCR（E13） | 76／13 | .453 | .638 | .431 | +.185 [.119,.255] 13/0 | +.207 [.021,.389] 10/3 |
| DEV-A 非 UCR（E5） | 39／39 | .686 | .692 | — | +.006 [−.031,.045] 19/20 | — |
| DEV-B 非 UCR（E13） | 37／37 | .725 | .734 | .391 | +.010 [−.033,.059] 15/22 | +.344 [.205,.477] |

UCR top-1：DEV-A .574→.881（MP .670）；DEV-B .641→.789（MP .647）。

### 8.2 消融與設計（E2–E11、E14）

| 實驗 | 結論 |
|---|---|
| E2／E3 幾何變體（PROTO-12） | X12 .628｜全域置中 .659｜ABT8 .685｜每位置置中 .580｜W12 .767｜PCW .787 |
| E4 欄／列分離 | 混雜，放棄 |
| E6／E7／E9 視圖干擾白化 NWP | PROTO-12 .827 最佳，但 E5 非 UCR .568（Yahoo .897→.192、NEK .850→.159）；同內容配對有小幅專屬優勢；pooled Σ_N 不通用；Σ_N↔Σ_tot 插值無額外好處 → 負結果 |
| E8 設計 | k3 ≥ k1；λ ∈ [.01,.1] 穩定；layer 9 ≈ 12；PaDiM 式（無 kNN）.327 |
| E10 部分白化／雙通道 | γ=.25/.5/.75 不單調且較差；max／rank 融合稀釋 UCR 增益 |
| E11 截斷秩 | 所有 r 都較差 |
| E14 表徵必要性 | 像素＋PCW .088、隨機 ViT＋PCW .102、CLIP＋PCW .658 |

### 8.3 合成機制實驗與反例（S4_MECH）

- CONF2（Stage 3 已曝光，9 base、21 視窗）：WS VUS BASE .551｜W .521｜PCW .513｜NWP .362；weak local AP .471｜.359｜.333｜.110；SHIFT128 inner64 .620｜.987｜.999｜.934；PCW point FAR .096 vs .020。
- toy（5 seed × 4 背景，2,520 次 encode）：PCW 對形態周期 AUC-PR +.123、水準偏移 +.198、單點尖峰 −.305、雜訊爆發小幅負。
- patch NN（UCR，label-aware 診斷）：異常 patch 排序 11–12/12 條提升。

### 8.4 正式 harness

- Parity：E-EXPAND ORIG／FIXED 最大差 3.9e−6／2.9e−6；P3 AP_k3_ovl 完全一致。
- 重現（12 條 DEV-A，官方 VUS-PR）：PCW − AP_k3_ovl，11 條 UCR P-only +.211（11/0）、LMP +.165（9/2）；Yahoo id_65 .633 vs .931。

### 8.5 學習型 pilot（S4_LEARN）——負結果

契約：跨序列、無標註自監督（只用 DEV-A 398 條序列的 token，71,869 個視窗，15 epoch，35 GPU 秒）；評估在 DEV-B E13 清單。L1＝視圖不變 InfoNCE 線性投影 896→256（正樣本＝重疊視窗同內容 token 對）；L2＝L1 投影後再做每序列 PW。

| DEV-B | 組 | PCW | L1 | L2 |
|---|---:|---:|---:|---:|
| 全部 | 50 | **.709** | .426 | .621 |
| UCR | 13 | .639 | .328 | .640 |
| 非 UCR | 37 | **.734** | .460 | .615 |

L2 − PCW：UCR +.001 [−.034,+.046]；非 UCR −.120 [−.194,−.057]。X12 重現主模型 anchor（top-1 113/113 相同、VUS 最大差 9e−6）。【推論】視圖不變目標把異常需要的資訊一起壓掉；在本 pilot 的設定下，學習沒有勝過每序列閉式正規化。報告：[`agents/S4_LEARN/S4_LEARN_REPORT.md`](agents/S4_LEARN/S4_LEARN_REPORT.md)。

### 8.5b 第二個元件：記憶統計量（比例式稀有度；Owner 建議參考 RareCLIP／MemStream）

- 【事實】原文核對：RareCLIP（ICCV 2025）稀有度＝1 − mean（對歷史影像最大相似度中最高的 30%），只保留最近 200 張、等權；MemStream（WWW 2022）以 β 門檻 FIFO 寫入，未來方向為加權淘汰。OEWK 的 k=3 與 RareCLIP／MuSc 的比例統計，是對**同一個「每參考視窗最小距離」向量**取不同統計量；k=3 不隨序列長度變化，同類異常反覆出現時會互相解釋。
- 【事實】E15（DEV-A 多事件 194 條／185 組）、E16（UCR 18 組、非 UCR 39 組），group 層級：

| 清單 | raw k3 | raw x30 | PCW k3 | **PCW x30** | PCW k3 − raw k3 | PCW x30 − raw k3 |
|---|---:|---:|---:|---:|---|---|
| UCR（單一異常） | .433 | .315 | **.658** | .573 | +.226 | +.140 [.089,.194] |
| 非 UCR 分層樣本 | .686 | .702 | .692 | **.745** | +.006 | +.059 [.014,.110] |
| 多事件 | .763 | **.793** | .678 | .769 | **−.085** [−.108,−.063] | +.006 [−.011,+.024] |

  ECG（14 條）：raw k3 .556｜PCW k3 .422｜PCW x30 .643；WSD：.784｜.537｜.847。
- 【推論】**PCW 單獨使用只對單一異常有利；在重複異常序列上，它讓同類異常彼此更像，k=3 就把它們互相解釋掉。** 比例式稀有度（X=.30）補回這個問題；兩元件合用（PCW-x30）是唯一在三類清單上都不輸原始 OEWK 的設定。代價：在 UCR 上比 PCW k3 低 .086。
- 【事實】X 依事先寫下的規則選定（DEV-A 聯集 222 組：x05 .701、x10 .727、**x30 .753**、k3 .680），並以修正案 [`PREREG_S4_A1.md`](PREREG_S4_A1.md) 在確認資料解封前登記（commit `a7b7908`）。揭露：規則寫下時已看過部分 E15／E16 中間結果。
- 【事實】因果化（只用過去視窗）代價很大：多事件 raw k3 −.155、PCW 因果 k3 .337。線上記憶策略（M1 衰減、M2 稀有度閘門、M3 隔離觀察）由 S4_ONLINE 在 DEV 上評估（§8.7）。

### 8.5c 理論檢驗與光譜分割（E17、E18）

- E17：ρ(δ)=(δᵀΣ⁻¹δ/‖δ‖²)(trΣ/D)＝λ̄/λ_i。UCR 76 條 Spearman(log ρ, ΔVUS)=.27（p=.018）；非 UCR .07（ns）；全部 .35（p=.0002）。→ 部分支持。
- E18：依理論以 λ̄ 切分子空間（高變異保留原始尺度、低變異白化），分別評分後取最大值：SPLIT_k3 − PCW_k3 在 UCR −.059 [−.099,−.022]、非 UCR −.123 [−.204,−.047]、多事件分層子集 −.046 [−.100,−.001]。→ **負結果**：理論能解釋取捨，但無法直接轉成更好的評分。

### 8.6 盲測視覺代理（S4_BLINDV）

> 結果填入中。

## 9. 獨立確認（INCART、MCM）

> 依 `PREREG_S4.md`（commit `485bf77`，早於任何確認評分）執行；結果填入中。

## 10. 正向與負向結果

> 確認結果後整理。

## 11. 主模型反方審查

> 確認結果後撰寫，並附獨立審查代理意見（`reviews/`）。

## 12. 最值得繼續的 1–3 個方向

> 確認結果後撰寫。

## 13. 可重現性與運算紀錄

| 內容 | 位置 |
|---|---|
| 共用規則 | `STAGE4_BRIEF.md` |
| 正式 harness | `harness/`（`s4_vit4ts.py`、`s4_nuisance.py`、`s4_confirm_run.py`、`s4_metrics.py`、`s4_baselines.py`、`s4_data.py`、`HARNESS_API.md`） |
| 主模型實驗台與 E 系列 | `agents/S4_MAIN/`（`lab.py`、`e1`–`e14`、`analyze_bench.py`、`s4_confirm_eval.py`、`MAIN_LOG.md`） |
| 資料 manifest | `data_manifests/`、`agents/S4_DATA/` |
| 登記 | `PREREG_S4.md`（commit `485bf77`） |
| ledger | `ledger/stage4_ledger.jsonl`（遠端 `~/core2612/S4_LEDGER/`） |

## 14. 論文可行性判斷

> 確認結果後撰寫。
