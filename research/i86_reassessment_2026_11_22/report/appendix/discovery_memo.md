# Issue #86 獨立機會探索備忘（問題先行）

- 日期：2026-11-22　　角色：Issue #86 子切片「獨立、問題先行的機會探索」
- 讀取基準：`main` @ `ce7dcf7`（`/branches/main`）；PR #62 @ `83ff131e`、#76 @ `ef9785b4`、#77 @ `ef74fb01`、#78 @ `3a687353`、#80 @ `f235b9f5`、#81 @ `c8538d61`、#82 @ `8ff0965d`、#83 @ `af4bfd85`、#85 @ `b8603508`；分支 `research/discovery-2026-11-10` @ `173c4e6`。
- **硬規則遵守聲明**：只透過 GitHub REST API 唯讀讀取；0 push／comment／issue／PR 操作；0 個以標籤計算的指標（本備忘中所有數字都是我讀到的已提交檔案中的逐字數值，不是我重算的）；0 運算工作；0 資料下載。
- **引用格式**：`[PR#N@sha 路徑 §節]`。標「（二手）」表示我沒有開啟該來源本身，只讀到另一份已開啟文件對它的引述；標「（未開啟）」表示我沒有讀過。記憶傾印（496 筆）只當線索，不當出處。
- **證據標記**：`CONF`＝有事前封存、在當時未讀資料上執行；`EXPL`＝已曝光資料上的探索性結果；`SYN`＝合成 fixture；`POSTHOC`＝事後分析；`LEAD`＝僅線索、未對一手來源核實。

---

## 0. 結論先行

1. **沒有合格的方法型候選。** 我檢查了 ViT4TS 內部（適配器／LoRA／KAN／CfC／跨層殘差／選擇性 Zoom／融合／置中／密度／讀出）與「轉向原生 TSAD」兩條路，在 repo 已讀證據與近期先例下，沒有一條同時滿足「機制可辨識」「相對先例有實質差異」「能打贏簡單數值基線」。
2. **仍有三個值得做的『問題』，但都是分析型。** 它們共同的核心是：repo 目前所有「視覺／窗口式 OEWK 有價值」的結論，都是在「某個指標＋某種資訊資格＋某個資料族」的條件下成立；這些條件有沒有在製造結論，**尚未被分開**。
   - **Q1（排名第一）**：VUS-PR／AP 上的優勢有多少是「分數形狀（平台化的覆蓋）＋容忍度」而不是「偵測／定位能力」？repo 自己的資料已三處出現這個分離（Q-B、Q-BF、E-CAUSE、Stage 2）。純 CPU、可在已存分數向量上封存後執行。
   - **Q2（排名第二，條件式）**：CLIP 的「獨立表徵價值」與「任何預訓練 Transformer 的窗口脈絡」從未被分離：現有對照只有原始值、像素、隨機 ViT，沒有預訓練的**數值**編碼器。
   - **Q3（折入 Q1／Q2 當必要控制）**：所有勝利都是離線 transductive（整序列正規化＋未來窗口當記憶）；與因果的預測殘差並排時資訊資格不對等。
3. **不建議再開 ViT4TS 方法改造，也不建議把「轉向原生 TSAD」當作新方法主線**：後者是擁擠領域（MMPAD、TimeRep、TimeRCD、Anlu、TS-Router），repo 沒有原生專屬的洞見；原生堆疊的價值是當作公平基線與歸因對照。
4. **建議的方向是『重新定義研究問題』**：從「改進 ViT4TS」改為「**在固定記憶契約下，渲染／視覺表徵究竟買到了什麼、在哪個指標與資訊資格下才買得到**」，以分析型論文收束；先做 Q1（CPU、分鐘級），再依結果決定是否做 Q2。
5. **對 Q-BF 決策的一處不同意見**：不應把唯一乾淨來源（Microsoft Cloud Monitoring，9 個 domain 群集，事件長度未知）優先用於「INC vs A240_RAW」確認；在已曝光資料上先做 Q1／Q2，可以在**不消耗乾淨來源**的情況下證偽（見 §6）。

---

## 1. 機制帳目：哪些懂了、哪些是條件表象、哪些未解

### 1A. 已被相當程度理解（機制層級；附成熟度）

| # | 結論 | 證據與範圍 | 成熟度 |
|---|---|---|---|
| U1 | **記憶規則是最穩的槓桿**：median-prototype（M0）→ 逐窗口 all-pairs、第 k 近鄰、排除時間重疊（OEWK）。 | UCR：OEWK−M0 +0.2901，97.5% CI [+0.2177, +0.3650]，73/6/3（封存 `ba37afc`；[main@ce7dcf7 research/paper/EVIDENCE_MAP.md §1 列 5]）；TELCO 12/12 KPI +0.2874（[PR#62@83ff131e research/vlm4ts_o1_temporal_scale/ppm/telco/PPM_TELCO_RESULT.md]）；paper-11 +0.0681 但幾乎全在 NAB／NASA，Yahoo ≈ 0（[discovery@173c4e6 RESEARCH_DISCOVERY_REPORT.md §A.1]）。**但**：對 Matrix Profile 在 UCR 只 +0.0875、97.5% CI 含 0（EVIDENCE_MAP 列 5）；且 OEWK 三成分皆有先例（MuSc／k-NN 順序統計量／MP 排除區，MMPAD 已合併；[discovery §C]）。 | `CONF`（UCR 家族內）＋`EXPL`；**已知、非新** |
| U2 | **點異常增益的主因是 patch 時間跨度（每 token 涵蓋幾點），不是像素密度或窗口長度。** | 合成 fixture、封存協定 `92a1b3c`、凍結 `a5c75cd`、獨立種子 CONFIRM：跨度 +0.450 [+0.429, +0.472]、密度 −0.012 [−0.031, +0.007]（[PR#78@3a687353 research/ecause_2026_11_14/ECAUSE_REPORT.md §3.2]）。 | `SYN`＋`CONF`（僅 fixture）；真實資料未驗證 |
| U3 | **局部資訊在渲染時序的 CLIP 內部沒有被『抹除』；增量的差異來自距離幾何（逐序列置中）。** | 真實 DEV：R²(Final→B6) 0.75–0.84 且可跨 benchmark 遷移；殘差相對最佳零訓練對照（置中 Final）+0.0053 [−0.035, +0.049]（[PR#81@c8538d61 research/crosslayer_transform_review_2026_11_21/clp1/CLP1_RESULT.md §2–3]，封存 `d58ad76`）；置中在非 Yahoo +0.053、Yahoo −0.031（同檔 §5）。 | `EXPL`，事前封存；**已閉合** |
| U4 | **讀出算子（列最大值／重疊最小值／ink 加權）、渲染邊框、末段注意力手術都不是瓶頸。** | E-READ HOLD：列最大值 −0.005、重疊最小值 +0.004（GUARD −0.052）、PENULT −0.001、ID3 −0.028；E-FRAME ALL11 +0.007 [−0.005, +0.020]（[PR#77@ef74fb01 research/independent_review_2026_11_14/INDEPENDENT_REVIEW.md §5.1, §5.3]）。 | `EXPL`＋事前封存；**已閉合**（為 ViT4TS 內部的負結果） |
| U5 | **z-normalization 在這批資料上系統性有害**（異常以振幅為主）。 | ZN−RAW 在全部 6 個 m／線組合的 VUS 上顯著為負（−0.125 至 −0.241）；AMP 事件 n=90 全部顯著負（[PR#83@af4bfd85 research/qb_numeric_baseline_2026_11_21/QB_RESULT.md §2.5]）。 | `EXPL`（DEV 非 Yahoo 65 條） |
| U6 | **固定的「局部 16＋窗口 240」排名平均融合不能複製 INC。** 只否證這一個運算子。 | MIX−INC：VUS −0.1429 [−0.2202, −0.0715]；EVT −0.0345；AP −0.1308；MIX 的 VUS 0.429 低於兩臂算術平均 0.477（[PR#85@b8603508 research/qbf_numeric_fusion_2026_11_22/FUSION_RESULT.md §2, §4]）。 | `EXPL`，事前封存 `af066c1` |
| U7 | **訓練 CLIP 目前不被證據支持**（是決策，不是證明）。 | `TRAINING_NOT_JUSTIFIED`；Reviewer 更正：不得由「conv1 單射」推論訓練無效，且未執行任何訓練（[PR#82@8ff0965d research/clip_adaptation_necessity_2026_11_21/06_RESEARCH_DECISION.md §0；APPENDIX_R1_REVIEWER_CORRECTIONS.md C1, C5]）。 | 決策層級 |

### 1B. 實驗條件造成的表象（結論被「條件」而非「機制」決定）

| # | 表象 | 為何是條件的產物 | 來源 |
|---|---|---|---|
| A1 | 「視覺擅長長事件、數值擅長點事件」 | 事件長度層與資料來源幾乎重合：POINT 282/282 為 Yahoo；LONG 121 條中 116 條為 NAB／NASA。Yahoo A2–A4 為合成資料。 | [discovery@173c4e6 §A.2 第 4 點]；[main@ce7dcf7 PAPER11_THREE_TRACKS_SYNTHESIS.md §3.2 第 4、7 點]；[PR#76@ef9785b4 research/next_round_2026_11_13/real_baselines/RESULT.md]（「Yahoo A3 is a synthetic benchmark」） |
| A2 | 「密度／置中／淺層／記憶污染」各自的正負號 | 同一旋鈕在 Yahoo 與 NAB／NASA 符號相反：密度 +0.155／−0.099／−0.120（PXD-1）；置中 −0.031／+0.053（CLP-1）；中層視角 TARGET +0.160／GUARD −0.066（E-READ）。因為族＝來源＝事件長度＝指標敏感點，無法歸因。 | [discovery §E.2]；[PR#81 CLP1_RESULT.md §5]；[PR#77 INDEPENDENT_REVIEW.md §5.1] |
| A3 | 「INC 的 VUS／AP 優勢」 | 事後最佳數值臂 A240_RAW 在 VUS 追平 INC（0.568 vs 0.572，差 +0.004 [−0.060, +0.063]）；而 DIFF／Chronos 事件層級 EVT 0.993（INC 0.979）卻 VUS 只有 0.150／0.205。A240_RAW 的分數中位數有 **98.3% 平手**（60 點區塊常數）。 | [PR#83 QB_RESULT.md §2.2–2.3]；[PR#85 FUSION_RESULT.md §3；GATE0_AUDIT.md §3] |
| A4 | 「INC 定位較佳」（0.780 vs A240_RAW 0.541） | 定位以窗內 argmax、**平手取第一個索引**判定；A240_RAW 的區塊高原讓 argmax 落在區塊起點（17–60 點事件 LOCERR 中位 41）。這部分是平手規則的產物。 | [PR#85 ADVERSARIAL_REVIEW.md §D 第 11 點] |
| A5 | 「tile／高密度在點異常大幅改善」 | 容忍型指標下增益幾乎消失：R_PT 的 AP +0.332，但 EVT +0.040、APT +0.046（DEV 上 CI 含 0）；改善主要是「定位變銳」而不是「偵測到更多事件」。 | [PR#78 ECAUSE_REPORT.md §3.5] |
| A6 | 「Stage 1 分數改善＝候選區間改善」 | i38：w28 raw AP +0.1828 但事件命中 −13；A3 w240 FIXED+causal 命中 280→273、FP 28→44（二手：main EVIDENCE_MAP.md §1 列 13）。 | [main@ce7dcf7 EVIDENCE_MAP.md §1 列 13]（二手；我沒開啟 I38_RESULT.md） |
| A7 | 「11 組等權」的判定 | 匯總目標會翻號：SP −0.0119 vs 序列加權 +0.0283；C +0.0174 vs −0.0288；密度 −0.010 vs +0.094。NAB 五組共 44 條占等權 45%。 | [PAPER11_THREE_TRACKS_SYNTHESIS.md §3.2 第 5、7 點]；[discovery §E.2] |
| A8 | E-READ 的 TARGET（A3+A4）是「點異常」的證據 | TARGET 是在已讀標籤上定義的，不是合法預先指定；HOLD 不是盲測（封存提交已含 HOLD 的現行基準與 DIFF 逐序列 VUS）。 | [PR#78 ECAUSE_REPORT.md §1 必須更正第 1、2 點] |
| A9 | 「VUS 勝出」 | 本批 DEV 的 109 個事件全部 ≥ 17 點（17–60：23；61–240：47；>240：39），**完全沒有點／短事件**。 | [PR#83 QB_RESULT.md §2.1] |

### 1C. 真正未解（有可被否證的問題形式）

| # | 問題 | 為何未解 |
|---|---|---|
| X1 | 排除「分數平台化＋容忍度＋平手規則」後，視覺／窗口式分數還剩什麼偵測或定位優勢？ | Q-B 只給 VUS／AP／EVT／單一定位比例；沒有事前封存的警報預算、延遲、平手感知定位。→ **Q1** |
| X2 | CLIP 的增量是「視覺」還是「預訓練 Transformer 的窗口脈絡」？ | Q-B §2.4 自己指出可能是窗口脈絡；對照臂缺少預訓練數值編碼器。→ **Q2** |
| X3 | OEWK 的優勢在因果／線上資訊資格下是否存活？ | 我在已開啟的檔案中沒有找到 past-only 記憶的 OEWK 實驗；重現與記憶皆整序列。（記憶線索：2026-10-25 條目稱「結論為 offline/transductive」，LEAD。）→ **Q3** |
| X4 | 事件長度×密度的交互作用在真實資料上是否成立？ | E-CAUSE 只在合成；真實資料上「密度與跨度從未被分開」（ECAUSE_REPORT §4 第 1 點）。價值低（見 §3 Q5 備註）。 |
| X5 | 有沒有任何無標籤的「regime」訊號，優於資料集身分？ | E-HYB：只有 dataset-identity router 處處獲勝；H-DIL 被來源混淆；#79 的 location 層級 router 訊號「ROUTING_SIGNAL_UNTESTED」。→ **Q4（NO-GO）** |
| X6 | 乾淨來源 | repo 帳本沒有乾淨來源；唯一在帳本零提及者為 Microsoft Cloud Monitoring，**有條件合格**（60 個 CSV、9 個 domain 群集、事件長度未知、標籤與數值同檔、預訓練曝光無法排除）（[PR#78 audits/SOURCE_ELIGIBILITY.md §0, §3]；我只讀到該檔前 9,000 字元）。 |

---

## 2. 實驗條件六軸檢查表（資料族／事件長度／標籤慣例／指標／資訊資格／曝光）

| 軸 | repo 內證據 | 受影響的結論 | 本備忘的處理 |
|---|---|---|---|
| 資料族 | NAB 5 組同源、Yahoo A2–A4 合成、4 組重複序列；Q-B DEV 僅 NAB＋NASA（7 群、65 條，SMAP 27／MSL 14） | U1、A1、A2、A7 | 任何新分析都同時報序列層級與 benchmark 群集層級 CI；LOBO |
| 事件長度 | Q-B DEV 無 ≤16 點事件；POINT 層＝Yahoo | A1、A9、U2 的外推 | 不把任何 DEV 結論外推到點事件 |
| 標籤慣例 | NAB 為寬容忍標註，「不能支持細定位」（PR#76 real_baselines/RESULT.md）；SMD 為 `interpretation_label` 代理標籤＋依標籤存在預篩（REVIEW_DECISION IR7） | 定位類主張 | Q1 以兩種定位定義並列；NAB 定位只當描述 |
| 指標 | VUS-PR（有緩衝）、point AP（零容忍）、EVT（接近天花板 ~0.98）、定位（平手取首）、F1（α 固定）方向不一致（REVIEW_DECISION IR4） | A3–A6 | **Q1 的主題** |
| 資訊資格 | OEWK 以同序列其他窗口（含未來）當記憶；渲染器整序列 detrend＋MinMax；DIFF／Chronos 為因果；real_baselines 的季節基線「transductive，非 online causal」 | 與預測殘差的比較；U1 的可部署性 | **Q3**；結論一律標示資訊資格 |
| 曝光 | Yahoo／NAB／NASA／TSB-AD-U Eva／Tuning／X／Z、UCR／WSD、TELCO、SMD 大部分皆已讀；HOLD 非盲測 | 所有「確認」語言 | 新分析一律 `EXPL`，除非用 Microsoft Cloud Monitoring（且有條件） |

---

## 3. 候選研究問題

### Q1. 視覺／窗口式分數的優勢，有多少來自「分數形狀＋容忍度」而不是偵測／定位能力？（評估條件分解）

**(1) 具體失效情境與關心者**
- 情境：長事件遙測（NAB／NASA 型）。DIFF 與 Chronos 殘差的事件層級 EVT-AUC 是 0.993（INC 為 0.979；INC−DIFF −0.014 [−0.024, −0.007]），但 VUS-PR 只有 0.150／0.205，INC 0.572；而一個 0.2 CPU 秒（65 條）的窗口級原始值 kNN（A240_RAW）VUS 追平 INC（0.568），但事件偵測（EVT 0.881）與定位（0.541）落後。[PR#83 QB_RESULT.md §2.2–2.3；PR#85 FUSION_RESULT.md §3]
- 關心者：挑選警報偵測器的維運團隊（關心「第一次警報／預算內召回」，不是覆蓋面）；benchmark 與論文審稿人（VUS-PR 作為標題指標時，這種分離會改變排名的解讀）；本論文自己（它決定「INC 的範圍化價值」到底是什麼）。

**(2) repo 證據（motivation）**
- [PR#83@af4bfd85 QB_RESULT.md §2.2–2.3]：VUS 優勢 vs 事件偵測不輸；A240_RAW 事後追平。
- [PR#85@b8603508 GATE0_AUDIT.md §3]：s240 平手比例中位數 98.3%（s16 0.8%、MIX 19.5%）；[FUSION_RESULT.md §4]：MIX 的 VUS 0.429 比兩臂平均 0.477 還低；[ADVERSARIAL_REVIEW.md §D 第 11–12 點]：平手取首、高原 vs 尖峰在 VUS 上的方向相反。
- [PR#78@3a687353 ECAUSE_REPORT.md §3.5]：同一個 tile 增益在 AP／EVT／APT 下是 +0.332／+0.040／+0.046。
- [main@ce7dcf7 EVIDENCE_MAP.md §1 列 13（二手）]：i38 的 AP 增益未轉成事件命中。
- [main@ce7dcf7 research/paper/REVIEW_DECISION.md IR4]：VUS 小正、固定 α 的 F1 小負。

**(3) 最接近的先例與真正不同處**
- 先例（以下僅讀到摘要／檢索片段，未讀全文）：point-adjust 批評（Kim et al. 2022）、range-based P/R（Tatbul et al.）、VUS（Paparrizos et al. 2022）、TSB-AD 把 VUS-PR 當標題指標（Liu & Paparrizos 2024）、以及 arXiv 2607.11969（Lyu，後-PA 指標對抗式壓力測試；摘要稱「VUS-PR 在 NAB 上仍可被 no-skill 偵測器玩弄」，並提出「forgiveness frontier」）。
- 不同處：這些工作量的是**指標對 no-skill 偵測器的脆弱度**；Q1 在**固定記憶契約、成對表徵切換**下，把「偵測／定位／覆蓋」三個能力分開，並檢驗 repo 中「各旋鈕符號隨資料族翻轉」是否由被移動的指標成分決定。**新穎性：低到中**；價值主要是對本專案結論的有效性，而非新方法。我沒有找到把這類分解套在「渲染時序＋transductive 記憶」上的先例，但這是有界檢索（`NOT_VERIFIED`）。

**(4) 最簡單、最有殺傷力的反例與公平基線**
- 反例 CE1：**平手感知的定位**（取平手高原中心或期望排名）使 A240_RAW 的定位追上 INC → INC 的定位優勢只是平手規則（Q-BF 自審已指出機制，但沒有被量化）。
- 反例 CE2：對所有臂（INC、A16_RAW、A240_RAW、DIFF、Chronos）施以**同一個事前固定、無標籤**的移動最大值（寬度 60，不搜尋）後，原本 VUS 低的臂追到 INC −0.02 以內 → 優勢是覆蓋形狀，不是表徵。
- 反例 CE3：在警報預算度量下，長事件層 DIFF／Chronos ≥ INC → ViT 的價值只存在於覆蓋型指標。
- 基線：A16_RAW、A240_RAW、B240_RAW、RAW_APk3_ovl、DIFF、Chronos-Bolt 殘差（均為 Q-B／Q-BF 已存向量）；另外補一個「kNN＋排除區＋移動平均」型基線（MMPAD 的流程包含移動平均後處理；arXiv 2604.02445，檢索片段）與 Sub-PCA、MP／discord（repo 已有 MP、SubPCA 數值，見 PR#83 §2.6）。

**(5) 最便宜的證偽測試；資料需求**
- 做法：在 **已存分數向量**上重新評分，不重新編碼。Q-B 的 13 個數值臂 65 條向量（`qb_scores_npz.tar.gz`，sha256 `e99c58b5…`；65/65 與 kuo 相同）、Q-BF 的 MIX／Q16／Q240 向量（PR#85 `run/qbf_new_vectors_npz.tar.gz`）、INC 向量（E-READ，記錄於 `eread_npz_sha`）（來源：[PR#85 GATE0_AUDIT.md §1]；[PR#83 QB_RESULT.md §5]）。
- 事前封存（在計算任何標籤指標之前）：(a) 警報預算召回（每序列 1／2／5 個警報槽，非極大值抑制半徑 240）；(b) 首次偵測延遲；(c) 平手感知定位；(d) 單一固定的移動最大值寬度 60 變換；(e) VUS 緩衝掃描（沿用評估器，不新增）。決策規則、δ = 0.02、CI 型式（序列層級＋benchmark 群集＋LOBO）全部封存。
- 另加**無標籤合成評估器 fixture**（CPU）：在已知事件長度 ℓ∈{1,4,16,64,256}下，量 VUS-PR 對「平台寬度 g 的分數」與「尖峰分數」的反應，仿 Gate 0 的排名不變性 fixture（PR#85 GATE0_AUDIT.md §4）。
- **資料資格**：全部是已曝光 DEV（65 條非 Yahoo；Yahoo 需 E-READ 向量，位於 kuo `~/eread_20261114/`，我**未驗證**其仍存在）。因為問題問的是「既有分數的排名是否隨指標改變」，**不需要未曝光來源**即可證偽；任何「誰是贏家」的確認仍需未曝光來源，本問題不主張確認。

**(6) GO / NO-GO**
- GO（寫成分析章）：至少一個事前命名的替代度量使「INC−A240_RAW」或「INC−DIFF」的符號與 VUS-PR 相反，且序列層級 95% CI 與 LOBO 皆排除 0 → 主張「表徵價值依指標而定」。
- NO-GO（關閉本問題）：所有成對排序在 δ = 0.02 內保持 → 退休「指標人為性」假說，INC 的範圍化主張維持；寫成一段穩健性說明即可。
- 停止規則：看到結果後不增加臂、變換、度量或寬度。

**(7) 論文類型**：分析型（評估方法學／歸因）。**無方法貢獻。**

---

### Q2. CLIP 的「獨立表徵價值」能否與「預訓練 Transformer 的窗口脈絡」分開？（預訓練數值編碼器的歸因對照）

**(1) 失效情境與關心者**
- 情境：要決定是否為時序渲染成影像並付出編碼成本的團隊。視覺端上界參考為 GB10 上 492 條／24,057 窗含多層 hook 共 1,752.6 s，對比數值臂 0.2–291 CPU 秒（65 條、單執行緒；A240_RAW 0.2、B16_RAW 291）（[PR#83 QB_RESULT.md §2.6]；兩者不可直接相除）。
- 未解：Q-B 自己寫「FP 同時拿到局部偵測與窗口級覆蓋」「增量很可能來自窗口脈絡，不一定來自視覺」（§2.4）；DX-1 的「CLIP > 原始表徵 +0.17–0.27」用的是 16 點原始值片段或像素 patch，並非窗口級原始值 kNN（[discovery §E.1]）；而窗口級原始值 kNN 是事後才發現的（Q-B §2.3）。**預訓練數值編碼器從未在同一記憶契約下被比較。**

**(2) repo 證據**
- [PR#83 QB_RESULT.md §2.3–2.4, §3 Q1]、[discovery §E.1 DX-1]、[main@ce7dcf7 EVIDENCE_MAP.md §2.1 E-ENC：CLIP−PIX +0.140 [0.042, 0.282]，RVIT ≈ PIX，對 SubPCA −0.028（CI 含 0）]（二手）、[PR#62 PPM_TELCO_RESULT.md：CLIP-token OEWK − 原始值 RAW_APk3_ovl +0.2043，11/1；強週期家族 P=288，n=12]。
- 文件內不一致（我已讀到兩處不同描述）：PR#82 06 §Q7 把 `RAW_APk3_ovl` 描述為「原始值 240 點窗口」，而 PAPER11 綜整 §5 Q-B 描述為「16／32／48 點片段、harmonic 回投」，且 PR#83 §4 說明它的 k 聚合是「前 3 小平均」非 OEWK 的第 3 小。**我沒有開啟程式碼，無法裁決**；TELCO 的 +0.204 到底對的是哪種原始值臂，應在封存前釐清。

**(3) 先例與真正不同處**
- 先例（摘要／片段層級）：TimeRep（arXiv 2509.12650；MOMENT-Large 中間層 token＋核心集記憶庫＋測試時自適應，UCR 250 條）；MOMEMTO（2509.18751，TSB-AD-U）；TimeRCD（2509.21190）；Anlu（2610.06180：凍結 TSFM＋參考記憶＋門控適配器，TSB-AD-U Eva 350 條 VUS-PR 0.542→0.607）；視覺線：ViT4TS／VLM4TS（2506.06836）、VETime（2602.16681）、VisAnomReasoner（2605.30344）。
- 不同處：**不是新方法**，而是在同一個 transductive OEWK 契約、相同窗口與覆蓋下，只換 token 來源（CLIP vs 一個預先命名的預訓練數值編碼器 vs 其隨機初始化版本 vs A240_RAW／A16_RAW），做歸因。TimeRep 已經是「TSFM token＋記憶庫」，所以**方法新穎性為零**；價值在於回答 CLIP 是否有 TSFM 沒有的東西。

**(4) 反例與公平基線**
- 反例：TSFM 編碼器 token＋OEWK 在 DEV 非 Yahoo 的 VUS、EVT、定位上與 INC 的差 CI 下界 ≥ −0.01（沿用 PR#82 06 §Q7 的停止條件）→ ViT4TS 沒有獨立價值。
- 基線：A240_RAW、A16_RAW、B240_RAW、同架構隨機初始化、TimeRep 式核心集記憶（僅作敘述性對照）、MMPAD 式 kNN＋排除＋移動平均、Sub-PCA、Chronos 殘差。
- **混淆（必須預先宣告）**：(i) token 時間跨度不同（E-CAUSE 顯示跨度是點異常的主因；本 DEV 無 ≤16 點事件，影響較小但不為零）；(ii) TSFM 預訓練語料可能含 NAB／NASA 類資料（污染風險，文獻討論見 arXiv 2609.10357、2605.26161 的摘要片段；我沒有逐模型核實）——這會偏向 TSFM，因此「CLIP 勝」是保守結論，「TSFM 勝」需要污染稽核或未曝光來源。

**(5) 最便宜的證偽測試；資料需求**
- 一個預先命名的 TSFM 編碼器（建議：有 patch-token 介面者；挑選須在封存時一次定死），在 DEV 非 Yahoo 65 條（約 1 萬級窗口）上做一次凍結前向（量級與 CLP-1 相近：249 條 12,294 窗 score 階段 584.7 s，[PR#81 CLP1_RESULT.md §1]）；其餘契約（窗口 240／步長 60、|i−j|>3、k=3、L/M/P 對應的跨度或明列差異、同評估器）完全沿用 Q-B。
- 資料：已曝光 DEV → 結果只能是 `EXPL`。它能**證偽**「CLIP 必要」（若 TSFM ≥ CLIP）；要**確認**「CLIP 有獨立價值」需要未曝光來源，且只應在 Q1 顯示 INC 優勢在替代度量下存活之後才花。

**(6) GO / NO-GO**
- GO（做 Q2）：Q1 的結果為 `METRIC_ROBUST`（INC 優勢在替代度量下維持），且 Owner 授權一次 GPU／CPU 前向。
- 若 Q2 中 TSFM 編碼器 ≥ CLIP（下界 ≥ −0.01）：停止 ViT4TS 的表徵主張；論文改寫為「記憶修復＋適用邊界＋歸因：渲染非必要」。
- 若 CLIP 在 VUS 與 EVT 上都 > TSFM 編碼器（CI 下界 > +0.02，序列與群集層級皆然）：才考慮花一次 Microsoft Cloud Monitoring 做單一預先命名對比；仍標「範圍內、有條件」。
- 若 Q1 為 `METRIC_CONDITIONAL`：Q2 的主指標需改寫為 Q1 的多度量集合，並重新封存。

**(7) 論文類型**：分析型（歸因）。無方法貢獻；對方法型論文價值為「排除一個替代解釋」。

---

### Q3. OEWK／窗口式優勢在因果（past-only）資訊資格下是否存活？（資訊資格稽核）

**(1) 失效情境**：要上線的串流偵測（記憶只能用過去、正規化只能用前綴）。現有比較把「整序列 detrend＋MinMax＋未來窗口當記憶」的 transductive 分數，與因果的預測殘差（Chronos、DIFF）並列。關心者：AIOps 實務、以及把結論寫成「可部署」的論文。

**(2) repo 證據**：渲染器對整條序列 detrend＋MinMax（EVIDENCE_MAP.md §1 列 2，二手）；PR#76 real_baselines/RESULT.md 明言其季節基線為 transductive「非 online causal」；E-CONFIRM 中 FIXED 修補在 A4 的 raw 層為 +0.0210，但因果 EWMA 告警路徑 M2 為 −0.0199（EVIDENCE_MAP.md 列 1，二手；這是 FIXED 而非 OEWK 的結果，只說明因果路徑下結論可能反號）；CLP-1 §7 明言逐序列置中「與 streaming 部署不相容」；Chronos 前 50 點填常數、ViT 臂尾端外插而數值基線為真分數（PR#77 F9）。記憶線索（LEAD）：2026-10-25「結論為 offline/transductive」。我在已開啟的檔案中沒有找到 past-only 記憶版 OEWK 的結果。

**(3) 先例**：DAMP／left-matrix-profile 類的串流 discord 是先例（本次檢索未驗證；來自我的背景知識，標 `NOT_VERIFIED`）；MMPAD（2604.02445）為 self-join。不同處：只有「CLIP token 在 past-only 契約下是否仍勝過數值 kNN」這個歸因問題。新穎性：低。

**(4) 反例與基線**：INC-left 對 A240_RAW-left 的優勢消失或反號；起始段（冷啟動）導致大部分序列前段無記憶。基線：A16／A240_RAW-left、Chronos（本來就因果）、DIFF、MMPAD-left。

**(5) 測試**：數值臂為 CPU；INC-left 需要一次凍結前向（token 未落地，CLP-1 的 19 GB 暫存已刪除）。已曝光 DEV → `EXPL`。**建議不單獨立案，而是作為 Q1／Q2 的資訊資格軸**，以避免多重比較家族膨脹。

**(6) GO／NO-GO**：INC-left 對 numeric-left 的 VUS 差下界 > 0 且不為單一來源 → 保留「可部署」措辭；否則論文必須寫「僅離線」。

**(7) 論文類型**：分析型（穩健性軸）；單獨成篇價值低。

---

### Q4. 無標籤的 regime 識別（第三個 router）— **無合格候選，NO-GO**

**(1) 情境**：Yahoo 點異常 Chronos 0.790／DIFF 0.701 勝 FULL 0.523；NAB／NASA FULL 0.491／0.639 勝 Chronos 0.168／0.321（[discovery §E.1；PAPER11 綜整 §3.3]）。若能無標籤預測「這條序列屬哪個 regime」，可得到處處不輸。
**(2) 證據**：E-HYB Stage A `NO_NONINFERIOR_CANDIDATE`，spike gate κ 方向錯（A3 中位 1.71 vs SMD 7.79），「只有 dataset-identity router 處處獲勝」（EVIDENCE_MAP.md 列 11，二手）；H-DIL `DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED`；#79 `P0_PRIOR_ART_SUBSUMED`，Zoom 效益幾乎由資料族決定，location router 必須先勝過族群判別而 repo 找不到無標籤的族群判別（[PR#80@f235b9f5 research/i79_crosslayer_selective_zoom_p0/GO_NO_GO.md §3 第 4 點]）。
**(3) 先例**：TS-Router（arXiv 2610.00978，檢索摘要：用預訓練時序表徵估計 specialists 的相對勝任度並選擇，使用帶標籤模擬提供軟路由監督）已把這個框架做成方法；model selection 文獻（MSAD 等）為我背景知識、未驗證。
**(4) 反例**：任何以來源辨識即可達成的 router（E-HYB 已出現）。**(5) 最便宜測試**：在已曝光資料上跑 leave-one-source-out 只有 3 個來源（Yahoo／NAB／NASA），無法分辨「regime 訊號」與「來源指紋」；需要多來源且已有逐序列多方法 VUS 的資料（TSB-AD 公開排行榜），但那會把問題變成 TS-Router 的主場。
**(6) 判定**：NO-GO。把「來源＝regime，且尚無無標籤替代」寫成分析章的一個發現即可。**(7)**：無。

### Q5. 保留振幅、多尺度、重疊排除的原生數值子序列 kNN 作為方法主線 — **無新穎性，NO-GO（僅作基線套件）**

**(1) 情境**：Q-B §3 Q6 建議的「若轉向」方向。**(2) 證據**：A16_RAW（局部偵測）與 A240_RAW（窗口覆蓋）互補；ZN 有害；成本低（PR#83 §2.3、§2.5、§2.6）；E-CAUSE：長度匹配的數值 kNN 在 14 類事件中 13 類勝或不輸（ECAUSE_REPORT §3.7）。
**(3) 先例**：MMPAD（2604.02445：kNN＋排除區＋移動平均，檢索片段稱在 TSB-AD 上仍具競爭力；TSB-AD-U 表中 VUS-PR 0.440，取自 HieraNTP 2611.00945 的表格片段）；MERLIN／MADRID／pan-MP 的多長度 discord（引自 ECAUSE_REPORT §5，我沒有逐篇開啟）；TimeRep、Anlu、TimeRCD。repo 內沒有任何原生專屬的、先例沒有的機制。
**(4) 最強反例**：MMPAD 型基線本身。**(5)** Q-BF 自審列出的未測運算子（以 A240 區塊為閘、區塊內以 s16 細分；排名取 max；振幅標準化後相加）依 Issue #84 邊界不能在此 DEV 上搜尋。**(6) 判定**：NO-GO 作為新方法；**GO 作為 Q1／Q2 的公平基線套件**。**(7)**：無（方法）；分析型的基線章。

> **備註（X4）**：把 PXD-1／E-CAUSE 的「token 時間跨度×事件長度」在真實資料上重現（如 E-CAUSE §8 第 1 步：U vs T60），在已讀資料、分鐘級 GPU 即可完成；但結果只會決定敘事措辭（「密度」→「token 時間跨度」），機制已有 tiling／事件長度匹配先例並被標 `NOVELTY_INSUFFICIENT`（ECAUSE_REPORT §5）。我不把它列為研究問題，只列為論文寫作前的可選補強。

---

## 4. 我的排序

| 排名 | 問題 | 判定 | 成本 | 資料 | 若失敗 |
|---|---|---|---|---|---|
| 1 | Q1 評估條件分解 | **GO**（分析型） | CPU 分鐘級；0 編碼 | 已曝光 DEV＋已存向量；封存後執行 | 退休「指標人為性」，寫一段穩健性說明 |
| 2 | Q2 預訓練數值編碼器歸因 | **條件式 GO**（取決於 Q1 與授權） | 一次凍結前向（量級與 CLP-1 相近） | 已曝光 DEV（證偽）；確認才需未曝光來源 | 若 TSFM ≥ CLIP：停止表徵主張 |
| 3 | Q3 資訊資格軸 | 折入 Q1／Q2，不單獨立案 | CPU＋一次前向 | 已曝光 DEV | 論文寫「僅離線」 |
| 4 | Q4 無標籤 router | **NO-GO** | — | — | 已閉合 |
| 5 | Q5 原生數值方法主線 | **NO-GO（僅基線）** | — | — | — |

**能做到的最大論文類型**：分析型（OEWK 作為既有成分的適配＋評估條件分解＋歸因）；**沒有任何候選能支撐方法型論文**。這與 PR#77、#82、#83 的方向一致，我另外主張：分析章的主軸應是「評估條件如何決定了本專案幾乎所有的正負號」，而不是再收集一個正結果。

---

## 5. ViT4TS 工作是否該停止？（坦率版）

- **方法層級：停止。** 所有可辨識的內部改造都已被簡單基線、先例或自己的封存負結果關閉：G1A、G2（fixture 無鑑別力且 MSL_P-10 輸入退化，但固定評分器 NO-GO 成立）、PPM／PXE（TELCO 外部負）、CPD、#79 selective zoom、E-LAYER 替換、末段注意力手術、讀出算子、邊框、融合（Q-BF）、跨層殘差（CLP-1 `CROSSLAYER_RESIDUAL_CLOSED`）、適配器／LoRA（`TRAINING_NOT_JUSTIFIED`、`PRIOR_ART_SUBSUMED`）。繼續投入只會增加 forking paths。
- **表徵價值的主張：暫不下結論，但不該再擴張。** 證據是矛盾的：TELCO（+0.204，n=12，強週期單一家族）與 NAB／NASA 上 CLIP > 原始 16 點片段／像素，對上 A240_RAW 在 VUS 追平、EVT 與定位較差但有平手規則的混淆。依我的解讀，Q-B 的事前規則（最佳數值臂不劣於 OEWK 的 CI 下界 ≥ −0.01 則停止；OEWK 下界 > +0.02 則以範圍化主張繼續）**兩邊都沒有被觸發**：六個事前臂全輸，事後 A240_RAW 落在規則未定義的區間（差 +0.004 [−0.060, +0.063]；對 B240_RAW 的群集 CI [−0.022, +0.207] 跨 0）（[PR#82 06 §Q7；PR#83 §1–2.3]）。這正是 Q1／Q2 要處理的灰區。
- **「轉向原生 TSAD」**：不當作新方法主線（§3 Q5）；但**以原生數值堆疊作為基線與歸因對照是必要的**。
- **建議路徑**：(i) 先完成論文可交付的分析結構（記憶修復 → 評估條件分解 → 失敗範圍 → 負結果附錄）；(ii) 在 Owner 授權下做 Q1（CPU）；(iii) 視 Q1 結果決定是否做 Q2；(iv) 兩者都對 ViT4TS 不利時，把論文改寫為「渲染非必要＋記憶修復＋適用邊界」的負結果分析，**不是**轉往新方法；(v) 不啟動任何新的未曝光來源，直到 Q1 顯示值得。

---

## 6. 與既有 Owner／Reviewer 偏好的分歧（及理由）

1. **Q-BF 決策（PR#85 RESEARCH_DECISION.md §3）建議把未曝光來源用於 INC vs A240_RAW／A16_RAW／B240_RAW 的單一配對族確認。** 我不同意**先**這樣做：(a) A240_RAW 是事後選出的對照；(b) 定位差距部分是平手規則（ADVERSARIAL_REVIEW §D 第 11 點）；(c) 該來源只有 9 個 domain 群集、事件長度未知，功效很低，且是唯一一份；(d) Q1／Q2 可在不消耗乾淨來源的前提下證偽。
2. **2026-11-10 discovery 的 `CONTINUE_VIT4TS_WITH_SCOPED_OEWK`（RESEARCH_DISCOVERY_REPORT.md §H）** 已被後續證據削弱：其中「CLIP 在 NAB／NASA 比原始表徵高 0.17–0.27」用的是 16 點原始值／像素 patch 臂，缺少窗口級數值對照；Q-B 之後這個缺口出現（A240_RAW）。該報告「不建議轉離視覺管線」的理由之一（「沒有任何非視覺臂全面勝出」）仍成立，但已不足以支持「繼續」。
3. **PR#82 06 的第一名建議（同契約數值子序列比較）已由 Q-B 執行**；下一步應是 Q2（預訓練數值編碼器），而不是更多原始值臂。
4. **同意之處**：Q-BF 的「數值融合現在停止」；PR#82 的「不訓練 CLIP」（但依 APPENDIX_R1 它是決策不是證明）；PR#81 的「停止跨層方法、保留跨層分析」；PR#77／#78 對 HOLD 非盲測、TARGET 非合法預先指定的更正。

---

## 7. 我沒做、沒開啟、以及限制（誠信聲明）

- **未做**：任何標籤指標計算、任何運算工作、任何資料下載、任何 GitHub 寫入；未對遠端 kuo 檔案做存在性驗證。
- **未開啟**（因此不據以立論，或只作二手引用）：PR#76 `STATUS.md`、`g2/RESULT.md`、`waveform_probe/`；PR#77 的 `audits/`、`eread/`、`eframe/` 各檔；PR#80 的 `F0_RESULT.md`、`RED_TEAM_REVIEW.md`、`ROUTER_SIGNAL_AUDIT.md`；PR#81 的 01–04 與附錄先例檔；PR#82 的 01–05、`APPENDIX` 先例檔；PR#85 的 `FUSION_PROTOCOL.md`、`run/`；main 的 `CLAIM_EVIDENCE_GAPS.md`、`TRADEOFF_AND_BASELINES.md`、`THESIS_OUTLINE_AND_POSITIONING.md`、`appendix/*.csv`；E-LAYER／E-HYB／E-CTX／MM-3 P3 的結果檔本身（只讀到 EVIDENCE_MAP 的引述，標二手）；Stage 2（PR#39／41／43／45／47／49）結果檔本身（同上）；DX-1／PXD-1 的 CSV（只讀到 discovery 報告的表）；`SOURCE_ELIGIBILITY.md` 只讀前 9,000／11,787 字元；`PAPER11_THREE_TRACKS_SYNTHESIS.md` 只讀前 14,000／16,246 字元（未讀 §5 Q-A 的後半與 §6 建議）。
- **文獻**：只用 `web_search` 的摘要／片段，未用 alphaXiv、未讀全文；凡「未找到先例」皆為有界檢索。DAMP、MSAD、Kim et al. 2022、Tatbul et al.、Paparrizos et al. 2022 等引用部分來自背景知識或其他論文的引述，已標 `NOT_VERIFIED` 或「片段」。
- **記憶線索**：496 筆記憶僅用於找檔案與線索；其中一條（TSB-AD-U 公開表上 TimesFM／Chronos 在 Yahoo 點異常勝出、NAB 上子空間／discord 勝出）**我沒有對一手來源核實，未用於任何判定**（`LEAD`）。
- **文件內不一致（已讀到、未裁決）**：`RAW_APk3_ovl` 的描述（PR#82 06 §Q7 vs PAPER11 綜整 §5 vs PR#83 §4）；PR#85 的 `SOURCE_SENSITIVE` 修飾語在一致損害下被誤觸發（作者已自揭，ADVERSARIAL_REVIEW §C 第 8 點）；EVIDENCE_MAP §3 資料曝光帳過時（未列 TELCO、MSL_P-10；PR#77 F11、PR#78 SOURCE_ELIGIBILITY §1）。
- **所有數字**皆為我讀到的已提交檔案逐字數值，未自行重算；本備忘中沒有任何 repo 以外的實驗數字。
