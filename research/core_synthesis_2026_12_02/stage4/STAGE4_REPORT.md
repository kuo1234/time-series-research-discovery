# Stage 4 研究報告：以真實資料重新理解 ViT4TS——token 幾何與近鄰統計何時有用、何時有害

日期：2026-12-06～07｜分支：`research/stage4-2026-12-06`（自 PR #104 HEAD `bfbb9d9` 分出，匯回 PR #104，不 merge）｜Stage 1–3、PR #99／#101／#103 既有檔案未修改。
主模型：Claude Code（OpenCode 執行環境，`claude-opus-5-5`）。子代理：`openai/gpt-6-luna#xhigh`（OpenCode models 工具列出此 variant；執行環境沒有回報實際 variant 遙測，無法自行核實）；反方審查：`openai/gpt-6.2-sol#high`（同樣無法核實 variant）。
分級：【事實】已驗證並附來源；【推論】多項證據支持但沒有單一介入識別；【假說】未驗證。
**DEV-A／DEV-B 都是歷史上已曝光的開發資料，而且 DEV-B 有 4 組進入過選模（§11）。唯一的外部確認是登記之後才解封的 INCART／MCM（§9）。**

---

## 0. 一頁結論

1. **【事實】預先登記的主假說未支持。** 主方法 PCW（每序列每 patch 位置置中＋ZCA 白化，再做 OEWK）相對同 readout 的原始 OEWK，在外部 INCART 子集上 VUS-PR −.043 [−.128,+.039]（4/6 病患）→ **H1 未達**；在 MCM 雲端 KPI 上 −.078 [−.124,−.028] → H4 未達。只有次要 H3（PCW 對 MatrixProfile，INCART +.177 [.063,.318]）達標。修正案 A1 的「PCW＋比例式稀有度（X=.30）」在 INCART +.067 [−.001,+.146]（H6 未達）、MCM −.053（H8 未達）。
2. **【事實】開發資料上，PCW 對 UCR-linked 序列的排序改善很大，而且可以重算**：DEV-A 18 組 .433→.658，+.226 [.153,.306]（18/0）；DEV-B 13 組 +.185 [.119,.255]（13/0），排除進入過選模的 4 組後 +.166 [.096,.239]（9/9）；正式 harness（官方 TSB-AD VUS-PR，11 條）P-only +.211 [.110,.314]。但它**不是通用改善**：非 UCR 分層樣本約持平（+.006、+.010），多事件序列明顯有害（E15，185 組 −.085 [−.108,−.063]），外部確認也沒有推廣。
3. **【事實】近鄰統計會和幾何交互作用。** 在多事件序列上，把 OEWK 的「第 3 小」換成 RareCLIP／MuSc 式的比例統計（最小 30% 參考視窗距離的平均），PCW 的傷害被大部分補回（交互作用 +.060 [.044,.079]），但 PCW-x30 仍輸原始 token 的 x30（−.024 [−.041,−.008]）。
4. **【事實】OEWK 相對原始 ViT4TS（FIXED）的排序優勢在外部 INCART 子集上觀察到同方向**（同 readout P-only +.186 [.054,.364]、LMP +.181 [.037,.377]，10/10 病患，描述性），但前綴校準下 point FAR 上升；MCM 上沒有這個優勢。
5. **【事實】Stage 3「原始 ViT4TS 在 UCR 上排序最好」只在「標註裁切＋m=4 數值對照」下成立**；完整長度下，周期尺度 discord 是強對手，兩者互補。
6. **【推論】這次研究直接重現了 Owner 懷疑的「合成資料造成方向偏差」**：同一個白化運算子，在尖峰為主的合成 CONF2 上看起來有害（WS VUS .551→.513、weak local AP .471→.333），在 UCR-linked 開發資料上大幅有利，在外部 ECG／KPI 上又不成立。方法排序取決於資料的異常型態組成，單一 benchmark（不論合成或真實）都不足以決定方法。
7. **【事實】負結果**：視圖干擾白化 NWP、部分白化、雙通道融合、截斷秩白化、光譜分割、Σ 插值、跨序列自監督度量學習、P3 adapter 真實資料轉移（+.006 [−.007,+.019]）都沒有成立；盲測代理 S4_BLINDT 的三個候選都沒有勝過 anchor，S4_BLINDV 的三個候選 VUS-PR CI 都含 0（recurrence plot 在 UCR top-1 有訊號）。
8. **論文定位（主模型與反方審查一致）**：不是新偵測器。最穩健的是「**帶預登記外部檢驗的離線視覺 TSAD 實證診斷：token 幾何與近鄰統計何時改善、何時傷害排序**」，以來源組配對、強對照、正負結果與明確失效邊界支撐。運算子層級（白化、位置去偏、30% 比例稀有度）都有直接先例。

---

## 1. 對 R1–R6 與 Stage 1–3 的重新自審

完整稽核：[`agents/S4_HIST_R/S4_HIST_R_REPORT.md`](agents/S4_HIST_R/S4_HIST_R_REPORT.md)（R1–R6、#77、#95、#99、#101、#103、Stage 1–3）、[`agents/S4_HIST_O1/REPORT.md`](agents/S4_HIST_O1/REPORT.md)（O1 時期 103 列真實資料證據總表）。

| 歷史判斷 | 以真實資料重審 | 主模型判定 |
|---|---|---|
| ViT4TS 的主要問題是 halo／短弱事件（R1、#95、#103、Stage 1–3） | halo 證據全部來自合成 fixture；真實 UCR 的主要失效是周期形態型異常 | 研究主軸曾被合成 fixture 牽引；halo／短弱事件在真實資料上是次要問題 |
| 數值融合是強且安全的基線（#95、#97、Stage 2–3） | m=4 數值通道本質是尖峰偵測器；在 UCR 上排序很差，在 MCM 上卻最好（NUM_m4 .659） | 「數值方法」不能用 m=4 代表；強數值基線要依資料型態（周期 discord、Sub-PCA、尖峰偵測）分別列出 |
| centering／whitening 族群相依、INCONCLUSIVE（M-G1、Paper11-C） | 只在 NAB／Yahoo 測過全域版本；在 UCR-linked 上大幅有利，在多事件與外部資料上不利 | 歷史判定在其資料上正確；它的效果確實強烈依資料型態而定，不是普遍有效或無效 |
| P3 adapter 對頻率型事件有增量（#99） | 真實 DEV-A 99 條／59 組：+.006 [−.007,+.019]；週期／頻率候選 29 條 +.006 | 合成 FREQ／FREQX 增量不外推 |
| OEWK 優於上游 M0（MM／P3） | DEV 與外部 INCART 子集同方向 | 本輪最穩定的歷史結論之一 |
| UCR 上原始 ViT4TS 排序最好（Stage 3） | 完整長度下不成立 | 修正 |
| Reviewer：最穩健定位是「有預登記負結果的實證診斷」（Stage 3） | 本輪找到開發資料上的大幅增益，但外部主假說未過 | Stage 3 Reviewer 的判斷在本輪再次成立 |

【推論】過去的方法篩選用的是以尖峰、level shift、短弱事件為主的合成 fixture。在這種 fixture 上，「讓 ViT4TS 更像尖峰偵測器」的改動看起來有效，「讓它更像形態偵測器」的改動看起來有害；兩者在 UCR-linked 開發資料上排序相反，而外部 ECG／KPI 又和 UCR 不同。教訓不是「改用真實資料就對了」，而是任何單一資料族群都會引導方向，確認需要事前依異常型態分層的外部資料。

## 2. 真實資料：來源、品質、分布與獨立性

完整報告：[`agents/S4_DATA/S4_DATA_REPORT.md`](agents/S4_DATA/S4_DATA_REPORT.md)；manifest：[`data_manifests/`](data_manifests/)。

- 【事實】開發資料：UCR Anomaly Archive 2021（250 條）只來自 **49 個來源組**（DISTORTED／noise 衍生版、共用 train 前綴）；TSB-AD-U 870 條、641 組；兩邊 45 個跨來源連通群、各 238 條相連。統計單位一律是 group。
- 【事實】DEV-A／DEV-B 以 `sha256(group_id|S4DEV|20261206)` 固定切分（379／266 組），只用 group 與 family；無 group 或 raw hash 跨 split。
- 【事實】Exposure registry 1,890 個歷史曝光身分；來源類型分類 97 列（真實標註 8、真實運維觀測 15、合成或注入 10、混合／待解 64；UCR 官方說明部分異常為人工修改）。Yahoo 在 E15 中 97 條只有 16 條檔名帶 Synthetic，不可整體稱為合成。
- 【事實】Seagate 已在 Stage 3 曝光，不再作確認資料；列序的時間意義與正常段可信度未能確認。
- 【事實】外部確認資料（label-blind 取得、標籤封存、評估器先 commit 再解封）：
  - **INCART**（PhysioNet v1.0.0）：75 筆／32 位病患，lead II 前 300 秒（257 Hz）；AAMI S/V/F/Q 拍區間為正類；凍結協定排除前 60 秒含正類的記錄。實際：50 筆（24 位病患，其中 15 位全部記錄）被前綴規則排除、13 筆無正標籤 → **評估 12 筆／10 位病患**，測試段正點比例中位 1.18%。病患層級與 UCR ECG 的互斥無法證明；凍結前診斷 metadata 曾意外曝光（未用於選擇）。
  - **MCM**（Microsoft Cloud Monitoring，pinned `6a07a53c`）：56 條／9 domain；6 條無正標籤 → 評估 50 條／8 domain；無 train 前綴，只報排序。兩條與 DEV 有局部相似者恰好無正標籤而被排除。
  - PSM 不列入（單一 system group、system-level 標註）。

## 3. ViT4TS 在真實資料上的成功與失效

- 【事實】PROTO-12（刻意挑出 FIXED−MP 差距最大的 6+6 條 UCR，**只用於發想；其中 6 條屬 DEV-B 的 4 組**）：FIXED 勝的是雜訊爆發、單點尖峰、削頂平台；MP 勝的是準週期訊號中單一周期的形態改變。FIXED 在形態型上的大部分失敗來自 M0 memory，OEWK 救回大半（E1）。
- 【事實】依周期縮放視窗（線性重取樣，會吃掉單點尖峰）、相位對齊位置記憶都較差（E1）——只能否定這些實作，不能排除尺度或相位瓶頸。
- 【事實】S4_BLINDT（盲測，DEV-A 79 組，官方 VUS-PR）：TSB-AD-U 上 FIXED .674、OEWK .667、Sub-PCA .508、MP .365；UCR 上 OEWK-LMP .444、OEWK-P .381、多尺度 discord .391；UCR top-1 MP／多尺度 discord 11/17、OEWK 10/17。
- 【事實】外部：INCART 上 OEWK P-only .280 vs FIXED .118、MP .060；MCM 上 OEWK .533 ≈ FIXED .537，最佳是尖峰型的 NUM_knn1_m4 .659。
- 【推論】原始 ViT4TS 的長處：折線圖保留絕對振幅、CLIP patch token 對紋理／尖峰／線段形狀的顯著差異敏感、OEWK 的跨位置 min 容忍相位變化。限制：細微周期形態差異在原始 cosine 下貢獻小（PCW 在 UCR-linked 上的增益支持這點），而 PCW 又會削弱顯著尖峰並讓同類重複異常互相解釋。

## 4. 歷史方法的真實資料重驗證

| 方法 | 真實資料結果 | 來源 |
|---|---|---|
| FIXED（上游＋修正） | DEV-A TSB-AD-U .674（最佳之一）；UCR .207；INCART .118；MCM .537 | S4_BLINDT、確認 |
| OEWK（AP_k3_ovl） | UCR 大幅優於 FIXED；INCART 同 readout +.186（10/10）；MCM ≈ FIXED | P3、確認 |
| P3 adapter（C1=R4@.75） | DEV-A 99 條／59 組 +.006 [−.007,+.019]；UCR top-1 −.056 | S4_ADAPT |
| 全域 whitening（M-G1 型） | UCR-linked 上 W12 也大部分有效（E5 UCR .506→.696）；外部 INCART W .235、MCM .495（皆低於 raw） | E5、確認 |
| 只做每位置置中（PC） | PROTO 不穩（紋理型大傷）；INCART .343（高於 PCW .238）、MCM .197（崩潰） | E3、確認 |
| 中間層 | PCW 下 layer 9 ≈ 12（.730 vs .731） | E8 |
| 數值 m=4 | UCR 差；MCM 最佳 | Stage 3、確認 |
| 全量 DEV 對照表 | S4_BENCH 進行中（900 條唯一序列、所有臂含比例稀有度） | `agents/S4_BENCH/` |

## 5. 子代理獨立研究假說

| 代理 | 盲測？ | 提出的假說／方法 | 結果 |
|---|---|---|---|
| S4_BLINDT | 是 | 多視窗創新分數、前綴相位殘差模板、rank-2 百分位融合 | 都沒有勝過 anchor；rank-2 在 UCR 明顯差（.277 vs .444） |
| S4_BLINDV | 是 | 三種瓶頸：跨位置配對遺失局部形狀、折線圖對斜率／曲率的編碼、稀疏折線對週期關係的編碼；RGB level/slope/curvature、3×3 context、recurrence plot | 三者 VUS-PR 相對 OEWK-LMP 的 CI 都含 0；recurrence plot +.007 [−.061,+.073]，UCR top-1 12/17 vs 8/17（+.235 [.059,.471]） |
| S4_MECH | 否 | NWP 降低 halo？ | 否定：CONF2 上增加遠端 halo、降低弱事件排序；toy 呈型態交互 |
| S4_LEARN | 否 | 跨序列無標註對比學習投影能否超越 PCW | 否定（DEV-B：L2−PCW 非 UCR −.120） |
| S4_ADAPT | 否 | P3 真實資料轉移 | 整體正向轉移未獲支持 |
| S4_ONLINE | 否 | Owner 建議：RareCLIP 記憶庫＋MemStream 寫入閘門與淡出（M1–M3） | 否定：M1–M3 效應 ≤ ±.03、CI 含 0；M3 從未觸發（§8.5） |
| S4_SELECT | 否 | 以目標序列上的合成注入做每序列度量選擇 | 否定：比最佳固定設定差 −.051（§8.6） |

## 6. 最新文獻與新穎性

完整：[`agents/S4_LIT/`](agents/S4_LIT/)（三輪，`sources.csv` 42 筆）。
- 不可主張：視覺 TSAD（ViT4TS、ITF-TAD、VISTA、VAN-AD）、ACF 選窗（STAN）、周期折疊（VETime）、同序列 patch 自參照（ViT4TS）、凍結特徵＋最近鄰（PatchCore、AnomalyDINO、MuSc）。
- 幾何：RASA、DVT、INSID3（ViT 位置去偏）；PaDiM、PNI（位置條件正常性）；BERT-whitening、Mahalanobis++、WDiscOOD、DCC（白化／正規化）；ACR（zero-shot AD 測試批適應性置中）。
- 稀有度：**MuSc（ICLR 2024）§3.2 的 interval average 預設即 30%，幾乎就是本輪的比例式稀有度**；RareCLIP（ICCV 2025）為線上版本。
- 線上記憶：MemStream（β 閘門、FIFO）、FOADS、LeMO、Online-InReaCh、AnDri、VAE4AS；「新常態 vs 反覆異常」沒有通用的無標籤判準。
- 【推論】Stage 4 可描述的特定差異只是「時序折線圖中，每條測試序列先逐 patch 位置置中、再以共用收縮共變異數白化，配合不重疊視窗的跨位置檢索」——對 ViT4TS 的適配，不是新機制。

## 7. 候選方法與理論動機

**PCW-OEWK**：對序列的 n 個視窗、15×15 位置 p 的 layer-12 token z_{w,p}：(1) z̃ = z − 每位置平均；(2) ZCA：Σ_s = .9Σ + .1·tr(Σ)/896·I，u = Σ_s^{−1/2}(z̃ − mean)；(3) OEWK（每參考視窗跨位置最小 cosine 距離 → 第 3 小，排除時間重疊）→ readout → stitch。0 額外 encode、0 訓練（但有共變異數估計與特徵分解的計算成本）。

**PCW-x30**：第 (3) 步改為「最小 ⌈.30·m⌉ 個參考視窗距離的平均」（RareCLIP／MuSc 式）。

**動機與其可信度**：
- 【事實】layer-12 token 全域置中後，每位置平均可解釋 36–57% 的變異，前 8 個主成分占 52–65%。
- 【假說】細微的周期形態差異落在低變異方向，在原始 cosine 下被主導方向的正常變異蓋住；白化以序列自身的變異為尺度放大它，但同時削弱落在高變異方向的尖峰差異。E17 的 ρ(δ)=(δᵀΣ⁻¹δ/‖δ‖²)(trΣ/D) 在**逐序列**層級與 UCR 增益有相關（Spearman .27），但**組級**只剩 .069 [−.40,.54]，而且白化後還有 L2 正規化與近鄰重選，ρ 不能直接決定排序——這只是標註輔助的假說生成，沒有穩健支持；依此理論設計的光譜分割（E18）也失敗。
- 【假說】PCW 讓同類重複異常彼此更像，k=3 就把它們互相解釋掉；比例統計需要更大比例的歷史才算正常。E15 的交互作用支持方向，但 k3→x30 同時改變近鄰數與「階次→平均」，未用等近鄰數對照辨識。
- 【事實】PCW 是一個整體：只做全域白化 W 已拿到大部分增益（E5 UCR：PCW − W +.035 [−.019,+.099]）；只做每位置置中不穩定。不能主張位置去偏是主因。

## 8. 實驗、消融與反例

E 系列腳本、CSV 與日誌在 [`agents/S4_MAIN/`](agents/S4_MAIN/)；時間序與決策在 [`MAIN_LOG.md`](agents/S4_MAIN/MAIN_LOG.md)。實驗台慣例：本機 MPS、P-only i96 readout、R ≤ 400 均勻參考、VUS sw=100；正式結果用官方 harness（TSB-AD find_length 視窗、≤1,500 視窗全參考）。兩者不是同一數值契約（R1 §4）。

### 8.1 PCW 在開發資料（group 層級 paired bootstrap，10,000 次）

| 資料 | 序列／組 | raw k3 | PCW k3 | PCW − raw | 備註 |
|---|---|---:|---:|---|---|
| DEV-A UCR-linked（E12，T ≤ 40,000） | 76／18 | .433 | .658 | **+.226 [.153,.306]** 18/0 | AUC-PR +.259；top-1 .574→.881 |
| DEV-B UCR-linked（E13） | 76／13 | .453 | .638 | **+.185 [.119,.255]** 13/0 | 排除 PROTO 4 組：+.166 [.096,.239] 9/9 |
| 正式 harness（同 11 組 DEV-A） | 11／11 | .483 | .695 | +.211 [.110,.314]（P-only） | LMP +.165 [.051,.302] 9/2；Yahoo id_65 P-only .608 vs .931 |
| DEV-A 非 UCR 分層（E5） | 39／39 | .686 | .692 | +.006 [−.032,.045] | AUC-PR −.040 |
| DEV-B 非 UCR（E13） | 37／37 | .725 | .734 | +.010 [−.033,.059] | |
| DEV-A 多事件（E15） | 194／185 | .763 | .678 | **−.085 [−.108,−.063]** 40/145 | 去 Yahoo（89 組）−.138 |

對 MatrixProfile：E12 PCW − MP +.328 [.189,.468]、E13 +.207 [.021,.389]；逐序列取 max(PCW, MP) 再組平均 E12 .689（缺口 +.030 [.012,.053]）、E13 .703（+.064 [.008,.149]）→ 互補缺口**縮小**，沒有補起。

### 8.2 近鄰統計（E15、E16；修正案 A1 的依據）

| 清單 | raw k3 | raw x30 | PCW k3 | PCW x30 | PCW x30 − raw x30 | 交互作用 |
|---|---:|---:|---:|---:|---|---|
| 多事件（185 組） | .763 | .793 | .678 | .769 | −.024 [−.041,−.008] | +.060 [.044,.079] |
| UCR-linked（18 組） | .433 | .315 | .658 | .573 | +.257 [.171,.350] | +.032 [−.052,.102] |
| 非 UCR 分層（39 組） | .686 | .702 | .692 | .745 | +.043 [−.004,.091] | +.037 [−.010,.083] |

X=.30 以事先寫下的規則在 DEV-A 聯集（222 組）上選定（x05 .701、x10 .727、x30 .753、k3 .680）；規則寫下時已看過部分中間結果。

### 8.3 消融與反例

| 實驗 | 結論 |
|---|---|
| E2／E3（PROTO-12） | 原始 .628｜全域置中 .659｜ABT8 .685｜只做每位置置中 .580｜W .767｜PCW .787 |
| E6／E7／E9 視圖干擾白化 NWP | PROTO-12 .827，但非 UCR .568（Yahoo .897→.192）；Σ_N 不通用；插值無益 → 負結果 |
| E8 | k3 ≥ k1；λ ∈ [.01,.1] 穩定；layer 9 ≈ 12；共享共變異數、無檢索的 Mahalanobis norm .327（這個特定對照較弱，不代表 PaDiM） |
| E10 部分白化／雙通道 | 不單調、稀釋 UCR 增益 |
| E11 截斷秩 | 所有 r 都較差 |
| E14b 預訓練必要性（完整重設的隨機 ViT，兩個 seed） | CLIP＋PW .658 vs 隨機 ViT＋PW .122／.125，+.535 [.421,.639] 18/0；像素＋PW .088。只能說「同架構隨機對照明顯較弱」，不能說 CLIP 特有（未測其他 backbone） |
| E17 光譜位置理論 | 逐序列 UCR .27；組級 .069（無穩健支持） |
| E18 光譜分割 | 三類清單皆較差 |
| S4_MECH（CONF2，合成） | PCW：WS VUS .551→.513、weak local AP .471→.333、SHIFT128 inner64 .620→.999、point FAR .020→.096 |
| S4_LEARN | 跨序列對比學習投影不勝 PCW |
| 原 E14（作廢） | 隨機 ViT 保留了預訓練 Q/K/V（open_clip Attention 只在 `_reset_parameters()` 初始化 in_proj）→ 以 E14b 取代 |

### 8.4 因果化（只用過去視窗）

E15 的「因果」只限制參考時間，仍用整段 `Own`／PCW 統計量：raw k3 .763→.608、PCW .678→.337。這不是真正的線上成本，只顯示「只看過去」的參考集會讓後來的正常樣態被當成異常。

### 8.5 線上記憶（S4_ONLINE，Owner 建議的 M1–M3）——負結果

設計（分數計算前凍結於 [`agents/S4_ONLINE/preregistration.md`](agents/S4_ONLINE/preregistration.md)）：DEV-A 多事件 59 條／59 組＋單事件 UCR 20 條／13 組（合併 71 個唯一來源組）。記憶庫只用過去視窗；PCW 由記憶庫視窗估計、每 16 個新視窗更新；稀有度 X=.30。M1＝半衰期 200 視窗的時間衰減；M2＝視窗稀有度超過歷史 99 百分位就隔離、不寫入記憶；M3＝最近 8 視窗有 6 個被擋時，視為新常態而接納隔離區。27,874 forwards。

| 比較（VUS-PR，組級） | 全部 71 組 | 多事件 59 組 | 單事件 UCR 13 組 |
|---|---|---|---|
| ON_FULL（M1＋M2＋M3）− ON_K1（最近 200 窗等權） | +.005 [−.001,+.012] | +.004 [.000,+.008] | +.016 [−.017,+.066] |
| ON_M1（衰減）− ON_K1 | +.006 [−.001,+.015] | +.003 | +.029 [−.011,+.096] |
| ON_M23（閘門＋接納）− ON_K1 | +.001 [−.002,+.003] | +.003 | **−.007 [−.012,−.003]** |
| 離線 PCW-x30 − ON_FULL | **+.105 [.057,.156]** | +.126 | +.011 |

- 【事實】M1–M3 的效應都在 ±.03 以內，全體 CI 含 0；排除前綴含異常標籤的來源組後（55 條／49 組）ON_FULL − ON_K1 +.003 [−.003,+.009]。M3 在 PCW 主臂上 0 次接納（236 窗被擋、235 窗到期），也就是「新常態」機制實際上沒有啟動。
- 【事實】線上版本重現了離線的「幾何 × 型態」交互作用：raw-x30（ON_K1_raw）在多事件 .705 vs PCW-x30 .598；在單事件 UCR .333 vs .549。
- 【事實】正常前綴 q99 門檻（事後補充，57 條／50 組）：PCW 線上臂事件召回只有 4–5%（FAR 0.3–0.8%），raw 臂 67%（FAR 4.7%）。【推論】PCW 的白化每 16 窗更新一次，分數尺度隨時間漂移，前綴校準的門檻因此失效——這是 PCW 線上化的實際障礙，排序指標看不到。
- 【事實】資料品質：22/59 條多事件序列的 `_tr_` 前綴含異常標籤（TSB-AD-U 的 train 前綴不保證乾淨）。
- 判讀：Owner 建議的時間衰減、稀有度閘門與隔離觀察，在此設定下沒有可測的改善；主要差異仍來自 token 幾何與近鄰統計本身，而不是記憶策略。報告：[`agents/S4_ONLINE/S4_ONLINE_REPORT.md`](agents/S4_ONLINE/S4_ONLINE_REPORT.md)。

### 8.6 每序列度量選擇（S4_SELECT）——負結果

在每條序列自己的資料上注入 6 種合成異常（尖峰、水準偏移、雜訊爆發、周期時間伸縮、振幅縮放、平坦段；限制在原值域內），以注入區間的 AUC-PR 為代理，從 raw／PCW × k3／x30 四個設定中選一個（參考 Goswami et al., ICLR 2023；本 pilot 改為逐序列選擇與 AUC-PR，差異列於報告）。DEV-A 153 條／93 組：選擇器 .665，最佳固定設定 PCW-x30 .716，差 **−.051 [−.082,−.023]**；逐序列 oracle .763。UCR 與非 UCR 都低於各自最佳固定設定。→ 適應性選擇有空間（oracle − 最佳固定 ≈ .047），但合成注入代理選不準。報告：[`agents/S4_SELECT/S4_SELECT_REPORT.md`](agents/S4_SELECT/S4_SELECT_REPORT.md)。

### 8.7 Recurrence plot × PCW × 近鄰統計（E19）——負結果，但交互作用在第二種表示上重現

動機：盲測代理 S4_BLINDV 獨立提出 soft recurrence plot（R_ij = 1 − exp(−|z_i − z_j|/.10)），把周期／狀態關係轉成密集紋理；PCW 的假說是「細微形態差異落在低變異方向」，兩者可能互補。設計：E18 同一份清單（DEV-A 153 條／93 組：UCR 76、非 UCR 39、多事件 38），同凍結 CLIP layer-12、同 OEWK 距離，只換輸入影像（RP）與 readout（列／行平均）。

| 對比（VUS-PR，組級） | 全部 93 組 | UCR 18 組 | 多事件 38 組 | 非 UCR 39 組 |
|---|---|---|---|---|
| RP-raw-k3 − 折線圖 raw-k3 | −.044 [−.080,−.009] | +.069 [−.005,+.155] | −.025 | **−.112** |
| RP-PCW-k3 − 折線圖 PCW-k3 | **−.128 [−.173,−.085]** | −.080 [−.155,−.016] | −.089 | −.176 |
| RP-PCW-x30 − 折線圖 PCW-x30 | **−.168 [−.215,−.123]** | −.108 | −.136 | −.219 |
| **RP 內部**：PCW-k3 − raw-k3 | −.064 | **+.077 [.035,.121]** | **−.134 [−.217,−.059]** | −.058 [−.105,−.015] |
| **RP 內部**：PCW-x30 − PCW-k3 | +.019 | **−.114 [−.162,−.071]** | **+.088 [.024,.158]** | +.009 |

- 【事實】RP 與 PCW 的結合沒有互補增益，所有分層都輸給折線圖 PCW；RP 只在 raw 幾何、UCR 上略優（CI 觸 0）。
- 【事實】**PCW 與近鄰統計的效應方向在 RP 上和折線圖完全一致**：PCW 幫助 UCR 類單一形態異常、傷害多事件與非 UCR；x30 對 k3 在 UCR 不利、在多事件有利。【推論】這兩個交互作用不是折線圖渲染特有的現象，而是「凍結 ViT token 幾何 × 近鄰統計 × 異常型態」層級的性質——這是本輪最具一般性的探索發現（仍限於同一份已曝光 DEV 清單）。

## 9. 外部確認（INCART、MCM）

登記：[`PREREG_S4.md`](PREREG_S4.md)（commit `485bf77`，早於任何確認 encode）、修正案 [`PREREG_S4_A1.md`](PREREG_S4_A1.md)（commit `a7b7908`，晚於含 x 臂的 label-free runner 啟動 12 分鐘，早於解封與任何確認指標）；評估器 commit `9d51c05` 早於解封。偏差：[`CONF4_DEVIATIONS.md`](CONF4_DEVIATIONS.md)。結果：[`results/confirm_v1/`](results/confirm_v1/)。反方審查 R2 從逐序列 CSV 重算 638 個對比，最大差 1.4e−16。

| 假說 | 比較（官方 VUS-PR，P-only） | 資料（記錄／組） | Δ [95% CI]；正／負 | 判定 |
|---|---|---|---|---|
| **H1（主要）** | PCW-k3 − raw-k3 | INCART 12／10 | **−.043 [−.128,+.039]**；4/6 | **未達** |
| H2 | PCW-k3 − FIXED（LMP） | INCART | +.120 [−.026,+.290]；7/3 | 未達 |
| H3 | PCW-k3 − MatrixProfile | INCART | **+.177 [.063,.318]**；9/1 | 達標（次要、未校正；不能歸因於 PCW——raw-k3 對 MP 差更大） |
| H4 | PCW-k3 − raw-k3（點估計 ≥ −.02） | MCM 50／8 | −.078 [−.124,−.028]；2/6 | 未達 |
| H6（A1） | PCW-x30 − raw-k3 | INCART | +.067 [−.001,+.146]；6/4 | 未達 |
| H7（A1） | PCW-x30 − PCW-k3 | INCART | +.109 [−.038,+.273] | 未達 |
| H8（A1） | PCW-x30 − raw-k3（≥ −.02） | MCM | −.053 [−.102,−.002] | 未達 |

描述性（R2 重算）：

| 對比 | INCART | MCM |
|---|---|---|
| raw-k3 − FIXED（同 readout P-only／LMP） | +.186 [.054,.364]／+.181 [.037,.377]，皆 10/0 | −.066／−.012（CI 含 0） |
| raw-k3 − MatrixProfile | +.220 [.082,.384] | +.371 [.203,.534] |
| raw-x30 − raw-k3 | +.037 [−.033,.124] | +.029 [−.012,.088] |
| PCW-x30 − raw-x30 | +.030 [−.001,.069] | **−.082 [−.141,−.024]** |
| 最佳點估計 | PCW-x30 LMP .355（test-only VUS 則為 raw-x10 LMP .382） | NUM_knn1_m4 .659 |

INCART 前綴 99.5% 門檻操作點（全序列分數的前綴校準診斷，不是因果）：事件召回 FIXED .543｜raw-k3 .699｜PCW-k3 .541｜PCW-x30 .764；point FAR .012｜.046｜.037｜.067。raw-k3 − FIXED 的 FAR +.034 [.011,.061]；PCW-k3 − raw-k3 召回 −.158 [−.313,−.023]。

【推論】可寫成：「在 ≤40,000 點的 UCR-linked 開發 cohort，PCW-k3 相對同 readout 的 OEWK 改善排序；在限定正常前綴、有後段正例的 INCART lead II 子集，未確認同一增益；在 MCM 有標註異常的 KPI 子集，兩個 PCW 臂低於登記容許點差。」不能寫成已驗證的單一形態異常增益、證實所有 ECG 重複異常受害或證明是 KPI 尖峰造成——INCART 的選樣（只剩首分鐘正常、異常負荷低的記錄）改變了估計對象，MCM 的 CSV 也不辨識異常形態。

## 10. 正向與負向結果

**正向（附範圍）**
1. 開發資料：PCW 對 UCR-linked 序列的排序改善（DEV-A、DEV-B、去 PROTO 敏感度、正式 harness 四種估計同向）。
2. 近鄰統計與幾何有可測的交互作用（E15）。
3. OEWK 相對原始 ViT4TS 的排序優勢在外部 INCART 子集同方向（描述性；FAR 代價）。
4. 預訓練表徵在同架構隨機對照下明顯較強（E14b）。
5. 完整的資料基礎建設：來源分組、曝光登記、DEV-A／DEV-B、label-blind 外部取得、可重放 harness、預登記與兩輪反方審查。

**負向**
1. 主假說 H1（INCART）、H4（MCM）與 A1 的 H6–H8 未達。
2. PCW 在多事件序列有害；PCW-x30 不勝原始 x30。
3. NWP、部分白化、融合、截斷秩、光譜分割、Σ 插值、跨序列自監督度量學習、P3 adapter 轉移皆不成立。
4. 盲測代理的六個候選沒有一個在 VUS-PR 上確立增益。
5. 光譜位置理論在組級沒有穩健支持。
6. 協定設計失誤：INCART 前綴排除規則使 75→12 筆，且改變了評估對象。

## 11. 主模型反方審查（含兩輪獨立審查）

審查：[`reviews/S4_REVIEW_R1.md`](reviews/S4_REVIEW_R1.md)、[`reviews/S4_REVIEW_R2.md`](reviews/S4_REVIEW_R2.md)（`openai/gpt-6.2-sol#high`）。全部採用，主要修正：

| 問題 | 處理 |
|---|---|
| PROTO-12 含 DEV-B 4 組，DEV-B 曾進入選模 | 撤回「DEV-B 未用於選方法」；報告排除這 4 組的敏感度 |
| E12b oracle 用了組級取大 | 改為逐序列取大（.689），「幾乎補起」改為「縮小」 |
| E14 隨機 ViT 保留預訓練 Q/K/V | E14b 完整重設、兩個 seed 重做 |
| E17 只報逐序列相關 | 補組級（.069），降級為假說生成 |
| 「PCW-x30 三類都不輸」 | 只對 raw-k3 的點估計成立；對 raw-x30 在多事件上較差 |
| A1 時間點 | 寫明「解封前、label-free 評分啟動後」 |
| 「0 成本」 | 改為「0 額外 encode、0 訓練」 |
| 比例稀有度新穎性 | 明寫 MuSc 先例 |
| INCART 的限制 | 寫成選樣改變估計對象，不只是樣本小 |

主模型自己的反方檢查：
- 是否在 H1 失敗後用次要結果替代？否：H1 是唯一主要判準，報告首句即為 H1 未達；H3 達標但無法歸因於 PCW。
- 是否在確認後改變方法或判準？否：判準不變；x05／x10 的確認結果不用來換主對比。
- 最可能的拒稿理由：已知運算子的適配、主要外部假說失敗、正結果來自已曝光且部分參與選模的開發資料。

## 12. 最值得繼續的方向

1. **來源互斥、事前依異常型態分層的外部重驗（最優先）**：固定 raw-k3／PCW-k3／raw-x30／PCW-x30 四臂及 W、PC、FIXED、MP、多尺度 discord、強非視覺基線；主要對比為「單次形態異常層」的 PCW-k3 − raw-k3；**排序評估不以首分鐘正常為入選條件**，正常校準段另找。R2 以本次病患差 SD .139 粗估：Δ=.05、80% power 約需 61 個有效獨立組。INCART 其餘 25 分鐘（同病患、未讀標註）只能作為較弱的補充，不能當獨立確認。 資料盤點（[`agents/S4_DATA/S4_DATA_SCOUT.md`](agents/S4_DATA/S4_DATA_SCOUT.md)，13 個公開候選，只看文件與檔案清單）：**目前沒有任何方案已證明同時滿足來源互斥、≥61 個獨立組與事前形態分層**。European ST-T（79 位受試者、ST/T 形態事件逐拍標註、ODC-By）是條件式首選，但它與 QTDB、LTSTDB 有血緣，而 UCR 已含 `qtdbSel*`、`ltstdbs*` stems，必須先完成逐病患 crosswalk；CAP Sleep（108 筆 PSG）可作分開報告的 EEG 次要 cohort；PTB-XL、睡眠呼吸類大型 cohort 的標籤粒度不合。
2. **「token 幾何 × 近鄰統計 × 表示」的診斷框架**：把 raw／PCW × k3／x30 的 2×2，加上 S4_BLINDV 的 recurrence plot 表示（UCR top-1 訊號），在事前標記異常型態的資料上做分層效應估計；用等近鄰數的平均／階次對照辨識交互作用；S4_SELECT 的每序列選擇結果決定是否值得做 label-free 路由。
3. **記憶策略（Owner 建議的 M1–M3）**：視 S4_ONLINE 結果而定。若線上衰減與稀有度閘門在 DEV 上縮小與離線的差距，再以真正因果的統計量（不使用整段 `Own`／PCW）重新設計並確認。

不建議：在 UCR 或任何單一族群上繼續調白化變體；把比例稀有度包裝成新算子；在 INCART／MCM（已曝光）上再選模。

## 13. 可重現性與運算紀錄

| 內容 | 位置 |
|---|---|
| 共用規則 | `STAGE4_BRIEF.md` |
| 正式 harness | `harness/`（`s4_vit4ts.py`、`s4_nuisance.py`、`s4_confirm_run.py`、`s4_metrics.py`、`s4_baselines.py`、`s4_data.py`、`HARNESS_API.md`） |
| 主模型實驗台與 E1–E18、E14b | `agents/S4_MAIN/`（`lab.py`、`e*.py`、`e*.csv`、`s4_confirm_eval.py`、`MAIN_LOG.md`） |
| 資料 manifest、解封腳本 | `data_manifests/`、`agents/S4_DATA/` |
| 登記與偏差 | `PREREG_S4.md`（`485bf77`）、`PREREG_S4_A1.md`（`a7b7908`）、`CONF4_DEVIATIONS.md` |
| 確認結果 | `results/confirm_v1/`（遠端 `~/core2612/S4_MAIN/confirm_eval_v1/`；分數 `~/core2612/S4_BENCH/out/confirm_prereg_plus_rarity_v1/`） |
| 子代理報告 | `agents/S4_*/` |
| 審查 | `reviews/S4_REVIEW_R1.md`、`S4_REVIEW_R2.md` |
| ledger | `ledger/stage4_ledger.jsonl`（遠端 `~/core2612/S4_LEDGER/`）；確認 run 99,686 forwards、92,273 GPU 秒；DEV 全量規劃 630,493 forwards（進行中） |

運算環境：遠端 DGX Spark GB10（Owner 先後保留 20／30 GB，之後釋放 vLLM）；本機 Apple M5 Pro MPS（與 CUDA token cosine ≥ 0.9999997）。0 個模型訓練用於主方法；S4_LEARN 訓練 35 GPU 秒。

## 14. 論文可行性判斷

- **新偵測器論文：目前不可行。** 主外部假說未過，運算子層級有直接先例。
- **實證診斷論文：可行，但需要第 12 節方向 1 的外部重驗才夠強。** 現有材料足以支撐：(i) 視覺 TSAD 的方法排序依資料的異常型態組成而反轉（合成 CONF2、UCR-linked、多事件、ECG、KPI 各自不同）；(ii) 同一架構下 token 幾何與近鄰統計造成的大幅排序變化與其交互作用；(iii) 一次誠實的預登記外部負結果，以及協定設計（前綴排除）如何改變估計對象的教訓。暫定標題：*When Token Geometry and Neighbor Aggregation Matter in Offline Visual Time-Series Anomaly Detection*。
- 投稿前必須補：方向 1 的外部重驗、等近鄰數的交互作用對照、全量 DEV 官方對照表（S4_BENCH 進行中）、至少一個非 CLIP 預訓練表示的對照（若要宣稱表示性質；本輪依 Owner 指示未換 backbone）。
