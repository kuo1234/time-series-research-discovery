# 獨立研究探索報告：時序異常偵測（ViT4TS／VLM4TS 及其替代方向）

日期：2026-11-10　基準：repo `kuo1234/time-series-research-discovery` @ `c317488`（PR #70 head；堆疊含 PR #66／#68）加未合併分支 ppm `2cfeeb6`、ram `78a99e9`、cpd `7c3c8bd`；上游 VLM4TS @ `0be0fc5`。

> **怎麼讀這份報告**
> - 主代理親自完成綜整與決策。五個子代理（模型 `claude-sonnet-5-5`）的報告是附錄，不是結論來源。
> - 本輪新跑了四組實驗（DX-1、PXD-1、DX-2、DX-3），都在 ssh:kuo 上，只用既有快取加約 2.6 萬張新渲染與對應的 encode，0 訓練。
> - **paper-11 的標籤先前都已讀過。本報告的每個數字都是探索性結果，沒有任何一項是獨立確認。**
> - 文獻部分的閱讀深度有限（見 §C 開頭），「沒找到」一律不等於「沒人做過」。

## 0. 結論摘要

**最終決策：`CONTINUE_VIT4TS_WITH_SCOPED_OEWK`**，但論文核心要改寫（見 §H）。

1. **方法層級沒有找到可辯護的新穎性。** OEWK 的三個成分都有直接先例：MuSc 的逐單位最小距離、k 近鄰順序統計量、Matrix Profile 的排除區；MMPAD 已在 transductive 設定下把後兩者合在一起。本輪測的兩個新機制候選（雙密度渲染、近鄰互不重疊）也都撐不起方法主張。
2. **可辯護的是測量與分析。** 本輪第一次在 paper-11 上，用同一條管線把表徵、memory、像素密度、encoder 上下文分開量測，得到四個先前沒有的事實（§E）。這是論文最有辨識度的一章。
3. **不建議轉離視覺管線。** 在相同 memory 規則與讀出下，CLIP token 在 NAB／NASA 上比原始像素與原始值高 0.17–0.27 VUS（CI 不含 0）。這個優勢是真的，但只在這兩個家族。
4. **Yahoo 點異常的劣勢現在有了分解。** 主因是管線的時間粒度（1 px／點、16 點一個 token、讀出擴散），所有表徵共同承受；次因是 CLIP token 在 Yahoo 四組的 column 層級都不如原始值。memory 污染不是約束條件。
5. **提高像素密度是一個取捨，不是免費的修復。** 4 px／點讓 Yahoo 的 VUS +0.155，但 NAB −0.099、NASA −0.120。把 encoder 上下文補回 240 點救回的很少，而且隨位置編碼的處理方式變號。我先前提出的 Q-A 假說（寬畫布能兩全）大致被推翻。

## A. Research Evidence Audit（證據重審）

### A.1 最可辯護的既有正向結果及其真實範圍

| 結果 | 數字 | 真實範圍 |
|---|---|---|
| OEWK 取代 median-prototype memory（M0） | UCR +0.2901（97.5% CI [+0.2177, +0.3650]，封存、當時未讀）；TELCO +0.2874（12/12）；paper-11 +0.0681 [+0.0475, +0.0902] | paper-11 的增量幾乎全在 NAB（+0.1085）與 NASA（+0.1017），**Yahoo 約為 0（+0.0007）**。對照的是自己較弱的基準：UCR 上 M0 0.192 低於 Matrix Profile 0.395；OEWK 對 MP 只 +0.0875（97.5% CI 含 0） |
| FIXED 程式修正（`idx+1` 錯位） | A4 raw AP +0.0210 [0.0110, 0.0313]（封存）；paper-11 +0.0235 | 增量幾乎全在 Yahoo（+0.0635），NAB −0.0005。與 OEWK 作用在互補的家族 |
| CLIP 優於原始像素／隨機 ViT | E-ENC +0.140 [0.042, 0.282]（當時未讀） | 對照臂是弱對照；對 SubPCA 為 −0.028（CI 含 0） |

以上三列的家族分解由稽核子代理重算，我從逐序列 CSV 複核一致。

### A.2 比文件所述更弱的內部結論

1. 「+0.0681 可重現增量」：實際是 NAB／NASA 現象。
2. 「FUSION_BASELINE_RETAINED」：逐 benchmark 在四個視覺臂中取最佳比 FULL 高 +0.0443；FULL 只是折衷。
3. 「k 不是關鍵參數」：paper-11 上 k1 對 k3 約為 0，但 UCR 上 k1 較好（+0.0328）、WSD 上 k3 較好（+0.0457）。k 只測過 {1, 3}。
4. 「視覺擅長長事件、原始值擅長點事件」：事件長度層與資料來源幾乎重合（POINT 282/282 為 Yahoo；LONG 116/121 為 NAB／NASA），無法因果解讀。反例：NAB Art 上 MP 0.720 高於 FULL 0.680；A2 上 FULL 0.845 高於 DIFF 0.656。
5. 簡單基線被低報：NAB 的 AdEx／AWS／Traffic 上 POLY 只落後 FULL 0.019–0.030。逐 benchmark 取 max(FULL, 最佳簡單基線) 的 11 組平均是 0.633，FULL 是 0.530（用了標籤，只是上界）。
6. VUS 與固定門檻 F1 方向不一致：OEWK 在 A3 的 F1（α = 0.01）從 0.435 降到 0.412。

### A.3 Known／Unknown／Contradicted 矩陣（14 個面向，含本輪更新）

完整 72 列矩陣見附錄 [EVIDENCE_AUDIT_matrix.md](subagent_reports/EVIDENCE_AUDIT_matrix.md)。下表是我的綜整，**粗體為本輪新證據改變的判定**。

| # | 面向 | 判定 | 依據 |
|---|---|---|---|
| 1 | 渲染（detrend、全域 min-max、線型） | UNEXPLORED | 沒有任何改動它的執行結果。上游 CLI 的 marker 大小是 0.1（RAM 分支文件誤寫為 2；本輪渲染閘門重現此差異） |
| 2 | 像素密度／視窗上下文 | **SUPPORTED_WITHIN_SCOPE（取捨，非修復）** | PXD-1：密度 ×4 → Yahoo +0.155、NAB −0.099、NASA −0.120。**「寬畫布兩全」CONTRADICTED（所測兩種位置編碼下）** |
| 3 | CLIP encoder 與層 | **SUPPORTED_WITHIN_SCOPE** | DX-1：同 memory 下 CLIP − 像素：NAB +0.267、NASA +0.244、Yahoo +0.033。其他 encoder UNEXPLORED；淺層只測 2 層且與 `ln_post` 混淆 |
| 4 | token 表示（中心化、白化） | INCONCLUSIVE／CONTRADICTED（C 在新 5 組有害） | Paper11-C；M-G1 |
| 5 | memory 建構 | SUPPORTED_WITHIN_SCOPE；PRIOR_ART_SUBSUMED（新穎性） | OEWK；LIT_B 的等價性分析 |
| 6 | 相似度與聚合 | **ENGINEERING_ONLY（近鄰互不重疊）**；k 的校準 INCONCLUSIVE | DX-2：+0.008 [−0.001, +0.018] |
| 7 | 局部／全域上下文 | **INCONCLUSIVE（encoder 上下文的效果小且不穩定）** | PXD-1：內插版 NASA +0.056、平鋪版 NASA −0.080。兩種位置編碼都超出預訓練分布，不能讀成「上下文不重要」 |
| 8 | L/M/P 多尺度 | SUPPORTED_WITHIN_SCOPE（FULL 為折衷）；H-DIL NOT_IDENTIFIABLE | Scale-P0 |
| 9 | 異常分數／融合 | **SUPPORTED_WITHIN_SCOPE（大贏小輸）；「處處不輸的 label-free 規則」仍 CONTRADICTED** | DX-2／DX-3 |
| 10 | 視窗到點的讀出 | SUPPORTED_WITHIN_SCOPE（粒度上限）；替代 operator 只測過 1 個 | P0-C；DX-1 |
| 11 | 點／短／長異常 | NOT_IDENTIFIABLE（層 ≡ 來源） | 需受控注入實驗（§G.1） |
| 12 | 適配／訓練／記憶更新 | UNEXPLORED | repo 從未訓練任何 ViT4TS 元件 |
| 13 | VLM–ViT 協作（Stage 2） | INCONCLUSIVE | 12 條序列、替代 VLM |
| 14 | 資料集／評估器 | CONTRADICTED（11 組非獨立母體；無乾淨資料） | NAB 5 組共 44 條卻占等權 45%；Yahoo／NAB／NASA 是文獻批評的基準 |

**憑單一變體就關閉、不應視為整體否證的方向**（稽核子代理整理，我同意）：讀出替換（只測 GIR）、相位記憶（只測硬 mask 與兩種 score 層補救）、淺層（2 層）、label-free 路由（2 個訊號）、k（2 個值）。

## B. Research Gap Map（問題地圖與依賴關係）

```
點異常劣勢（Yahoo：FULL 0.523、DIFF 0.701、Chronos 0.790）
 ├─ G1 時間粒度：1 px/點 × 16 px patch ＋ 讀出擴散        ← 所有表徵共同承受（DX-1）
 │    └─ 提高像素密度可買回（PXD-1）──┐
 ├─ G2 表徵：CLIP token 在 Yahoo 的 column AP 低於原始值   ← 四組都成立（DX-1）
 │    └─ 需要適配或換表徵（未測）      │
 └─ G3 memory 污染：不是約束條件（DX-1 oracle；A3/A4 有回退的保留）
                                        ▼
長／情境異常優勢（NAB/NASA：CLIP 比原始值高 0.17–0.27）
 └─ G4 提高密度會損失這個優勢（NAB −0.099、NASA −0.120）
      ├─ 不是 encoder 上下文變短所致（補回後只救回一小部分，且不穩定）
      └─ 候選原因：被比較單位的時間跨度一起縮小（P/L/M 從 16/32/48 點變成 4/8/12 點）、
         tile 邊界、memory 單位改變 ── 這幾項在 PXD-1 中沒有分開
                                        ▼
G5 跨密度／跨表徵的 label-free 融合：只能做到大贏小輸；處處不輸的規則仍未找到
G6 以上所有「點 vs 長」的說法都與資料來源混淆 ── 需要同底序列的受控注入才能辨識
G7 沒有乾淨的未讀資料 ── 任何方法主張目前都無法確認
```

依賴關係：G6 是 G1、G2、G4 的前提（先辨識，才能主張機制）；G7 是任何方法主張的前提；G5 依賴 G4 的原因。

## C. Prior-art Matrix

**閱讀深度聲明（子代理自述，跟著結論走）：** 兩個文獻子代理共列 80 列，但只有 VLM4TS 一篇達到全文閱讀；約 40 篇讀到方法或消融段落，其餘只到摘要或搜尋片段。反方審查的文獻只到搜尋片段。完整矩陣見 [LIT_A](subagent_reports/LIT_A_vision_tsfm_prior_art.md)、[LIT_B](subagent_reports/LIT_B_memory_patch_prior_art.md)。

| 候選方向 | 最接近的先前工作 | 它們做了什麼 | 與本候選的差異 | 是否只是移植 |
|---|---|---|---|---|
| OEWK（memory 聚合） | MuSc（2401.16753）；AnomalyDINO 批次零樣本（2405.14529）；Yeh 等的 MP k 近鄰（2409.09298）；MMPAD（2604.02445）；VLM4TS 論文的 all-pairs 公式 | 逐單位最小距離再取低尾統計量；transductive self-join 加排除區加第 k 近鄰，且 k > 1 在無監督設定較好 | 只剩「用在 CLIP patch token 的渲染折線圖上」；另有「以個數而非比例定 k」與「近鄰間的非重疊」兩個細節，後者本輪實測無實質影響 | **是**。不可主張新演算法 |
| 像素密度／畫布幾何 | VLM4TS（方形畫布、以兩階段解 resolution–context dilemma）；ViTs（2510.04710，縮放 index 軸，訓練式 VLM）；VETime（2602.16681，fold，訓練式）；PRISM（2608.03926，把解析度列為未來工作）；VisAnomReasoner（2605.30344，微調後 VLM 的渲染敏感度） | 都沒有在免訓練 patch 比對下系統性變動 px／點並分別報告點與區間異常（**在本次檢索範圍內未找到**） | 本輪 PXD-1 就是這個量測 | 量測是新的；「多尺度集成」的概念本身很舊（MADRID／MERLIN 的多長度 discord，未讀原文） |
| 輕量適配 CLIP 於折線圖 | KALEIDO（2610.04786，只訓練 LayerNorm，但做預測）；AA-CLIP／AF-CLIP／AdaCLIP（自然影像的 adapter）；CLIP-ADA（2403.09493，凍結 CLIP 加合成擾動，反方審查找到，未讀方法）；DRAEM | 影像 AD 中是成熟做法 | 「針對渲染折線圖做異常偵測適配」在本次檢索範圍內未找到 | 方法是移植；價值取決於能否勝過原始值基線 |
| 讀出／特徵上採樣 | PatchCore、AnomalyDINO（雙線性加高斯）；FeatUp／JAFAR／AnyUp（以高解析影像引導）；VETime 的 patch–時間對齊（訓練式） | 引導訊號都是 RGB 影像 | 以原始 1D 序列引導未見先例；但一旦引入原始序列，就等同與原始值偵測器融合 | 是（且會退化成融合） |
| TSFM／記憶庫 TSAD（轉向） | TimeRep（2509.12650，TSFM 中間層 token 加記憶庫）；TimeRCD；MMPAD；PaAno | 已有完整方法與基準結果 | 碩論在這裡更難有新意 | — |

**文獻側的兩個背景事實：**
- VLM4TS 全文沒有引用 MuSc、PatchCore、TSB-AD、VUS、Matrix Profile（文獻子代理 grep 全文皆 0 次）。原論文設定是 224×224、step 56，repo 用的是 240／60。
- 已讀的視覺式 TSAD 論文各用不同指標（contextual F1-max、Affiliation-F1、VUS-PR、UCR Top-1），彼此不能直接比較。

## D. Candidate Research Ideas（候選評估）

| 候選 | 問題 | 本輪證據 | 新穎性 | 主要風險 | 判定 |
|---|---|---|---|---|---|
| C3 範圍限定的 OEWK ＋ 受控分解 | ViT4TS 的 memory 修補何時有效、為何在點異常無效 | 既有封存結果 ＋ DX-1／PXD-1 | 方法無；量測有 | 被一句「就是 MuSc 加排除區」否定方法章 | **保留（論文主線）** |
| C1 雙密度渲染與融合 | 點與長事件需要不同的 token 時間跨度 | PXD-1、DX-2、DX-3 | 量測未見先例；方法是「兩視圖融合」 | 增益只在 Yahoo，而 DIFF／Chronos 在那裡仍更好；效果符號隨來源分裂 | **保留為條件式候選（§G.2）** |
| C2 輕量適配 CLIP | CLIP token 丟失點事件資訊 | DX-1 column AP | 應用未見先例 | 需要訓練；無乾淨資料；必須先勝過原始值基線 | 否決（§F） |
| C4 轉離視覺 | — | DX-1 | 無 | 沒有任何非視覺臂全面勝出 | 否決 |
| C5 讀出重設計 | 讀出擴散 | 粒度上限 | 低 | 引入 1D 訊號即成為融合 | 否決（併入 C1 的分析） |
| C6 與原始值偵測器融合 | regime 互補 | E-HYB、DX-1 | 低 | 已有負面結果 | 否決（留作負面結果） |

## E. Experimental Findings（本輪實驗）

### E.0 共同設定與可重現紀錄

| 項目 | 內容 |
|---|---|
| 資料 | paper-11：NAB 5 組、NASA MSL／SMAP、Yahoo A1–A4；492 條，488 條有標籤。**標籤全部已讀** |
| 指標 | VUS-PR（TSB-AD，與先前各輪相同的 evaluator）；M1 = 零容忍點級 AP |
| 匯總 | 11 組等權（「P1」）與家族內等權；CI 為 benchmark 內重抽序列的 bootstrap（探索用，非封存） |
| 執行 | ssh:kuo，GB10。DX-1 job `01fc239a`；PXD-1 job `c0608753`；DX-2 job `cf05a43c`；DX-3 job `17540af9` |
| 程式 | [dx1.py](experiments/dx1.py)、[pxd1.py](experiments/pxd1.py)、[dx2.py](experiments/dx2.py)、[dx3.py](experiments/dx3.py) |
| 逐序列結果 | [dx1](experiments/results/dx1_per_series_arm.csv)、[pxd1](experiments/results/pxd1_per_series_arm.csv)、[dx2](experiments/results/dx2_per_series_arm.csv)、[dx3](experiments/results/dx3_per_series_arm.csv) |
| 對比與 CI | [dx1](experiments/results/dx1_contrasts_ci.csv)、[pxd1](experiments/results/pxd1_contrasts_ci.csv)、[dx2](experiments/results/dx2_contrasts_ci.csv)、[dx3](experiments/results/dx3_contrasts_ci.csv) |
| 閘門 | DX-1：CLIP／OEWK／FULL 對已存 Paper11 OEWK 逐序列最大差 0.0（492/492）。PXD-1：渲染包裝在 w240 對快取影像 0.0；自寫 ViT forward 對 open_clip 0.0；讀出聚合對已存 OEWK 4e-17 |
| 失敗紀錄（保留） | PXD-1 第一次：渲染閘門失敗（我誤用 marker 大小 2，上游 CLI 是 0.1），在 smoke 階段停止。第二次：閘門通過後平行渲染死鎖（fork 與 torch 衝突），跑到 2 小時上限被終止，無輸出。第三次改用 spawn 後成功 |

### E.1 DX-1：同一條管線，只換 token 與 memory

**設計。** 固定 FIXED harmonic、(L+M+P)/3 融合、雙線性讀出、k3 與 |i − j| > 3。變動：
- 表徵：CLIP token（快取）／同一張圖的 16×16×3 原始像素 patch（PIX）／16 點原始值片段（RAWV）／16 點 |一階差分| 片段、歐氏距離（RAWD）。
- memory：一般（OEWK）／oracle 乾淨（剔除含標籤事件的參考窗口；不足 3 個時回退）。
- 另量讀出前的 column 層級 AP（P 尺度，每個 column 16 點）。

**結果 1：VUS-PR（家族內 benchmark 等權）**

| 臂 | NAB | NASA | Yahoo | P1 |
|---|---|---|---|---|
| CLIP（= 現行 OEWK FULL） | **0.491** | **0.639** | 0.523 | **0.530** |
| 原始像素 PIX | 0.225 | 0.395 | 0.490 | 0.352 |
| 原始值 RAWV | 0.283 | 0.394 | 0.570 | 0.408 |
| \|差分\| RAWD（走同一管線） | 0.318 | 0.442 | 0.629 | 0.454 |
| DIFF（獨立偵測器，不經管線） | 0.154 | 0.141 | 0.701 | 0.350 |
| Chronos | 0.168 | 0.321 | **0.790** | 0.422 |

- CLIP − PIX：NAB +0.267 [0.189, 0.345]、NASA +0.244 [0.183, 0.309]、Yahoo +0.033 [0.005, 0.062]。
- CLIP − RAWD：NAB +0.173、NASA +0.196、**Yahoo −0.106 [−0.125, −0.087]**。
- 這是 paper-11 上第一次有「同協定、只換表徵」的對照，方向與 TELCO（+0.204）一致，但只在 NAB／NASA。

**結果 2：讀出前的 column 層級 AP（P 尺度）**

![同一 memory 規則下四種 token 的 column 層級 AP](figures/fig_dx1_column_ap.png)

| benchmark | CLIP | PIX | RAWV | RAWD |
|---|---|---|---|---|
| A1 | 0.616 | 0.209 | 0.694 | 0.762 |
| A2 | 0.757 | 0.191 | 0.842 | 0.966 |
| A3 | 0.550 | 0.711 | 0.992 | 0.990 |
| A4 | 0.400 | 0.545 | 0.635 | 0.790 |
| NAB Art | 0.403 | 0.161 | 0.193 | 0.224 |
| SMAP | 0.511 | 0.277 | 0.251 | 0.280 |

- Yahoo 四組的 column AP 都是 CLIP < 原始值（RAWD）。A3 上原始值幾乎完美（0.99），CLIP 只有 0.55。
- 「像素 > CLIP」只在 A3、A4 成立（反方審查指出，我同意）。所以不能說 CLIP 普遍丟失細線資訊；能說的是：在 Yahoo 上，CLIP token 經這個 memory 規則後，column 層級的可分性低於原始值。
- NAB／NASA 相反：CLIP 高於所有原始表徵。

**結果 3：管線粒度是共同上限。** Yahoo 的零容忍點 AP：CLIP 0.197、RAWD 走同一管線 0.229、DIFF 不經管線 0.448。即使 token 在 column 層級幾乎完美（A3 的 RAWD 0.99），經讀出後點 AP 也只有 0.17。
- 保留：column AP 與點 AP 的粒度不同，0.99 → 0.17 不能全算作「讀出損失」。反方審查的模擬顯示，分數在 g 點內為常數時，點 AP 上限約為 g = 4 時 0.355、g = 16 時 0.118。**在零容忍指標下，這近乎粒度恆等式，不是需要發現的機制。**
- VUS（有容忍）下仍有差距：RAWD 走管線 − DIFF 在 Yahoo 為 −0.049 [−0.073, −0.026]。

**結果 4：memory 污染不是 Yahoo 的約束條件。** oracle 乾淨 memory − 一般 memory（CLIP，FULL）：Yahoo −0.007 [−0.018, +0.004]、NAB −0.017 [−0.027, −0.007]、NASA **+0.039 [+0.011, +0.070]**。
- 保留：A3 有 29.4%、A4 有 27.2% 的查詢因乾淨參考不足而回退；乾淨 memory 也讓參考數變少。所以 A3／A4 上這個 oracle 的檢驗力有限。
- 獨立於 oracle 的佐證：RAWD 在**含污染**的一般 memory 下，A3 的 column AP 仍有 0.99。重複尖峰並沒有阻止近乎完美的 column 偵測。
- NASA 的 +0.039 表示污染在長事件家族可能有小幅代價，這與「污染無關」的說法不同，需分開陳述。

### E.2 PXD-1：像素密度 vs encoder 上下文

**設計。** 把序列切成不重疊的 60 點 tile，每個 tile 畫在 240×240 畫布（4 px／點），沿用上游渲染函式與全域正規化。四個臂：
- `W240_1V`：快取的 1 px／點 token，每個時間點只讀出一個版本（與 tile 臂的讀出方式相同）。
- `T60`：每個 tile 單獨 encode（上下文 60 點）。
- `WIDE_interp`／`WIDE_tile`：四個 tile 橫向拼成 240×960 一次 encode（上下文 240 點），位置編碼分別用雙三次內插與橫向重複。像素與 `T60` 完全相同，只差 encoder 上下文。
- memory 規則（k3、|i − j| > 3）與讀出在各臂相同。

![像素密度與 encoder 上下文的效果](figures/fig_pxd1_density_context.png)

| 對比（VUS，FULL 融合） | Yahoo | NAB | NASA | P1 |
|---|---|---|---|---|
| 密度：T60 − W240_1V | **+0.155** [0.138, 0.174] | **−0.099** [−0.141, −0.055] | **−0.120** [−0.171, −0.070] | −0.010 [−0.032, +0.012] |
| 上下文：WIDE_interp − T60 | −0.070 [−0.092, −0.050] | +0.023 [−0.012, +0.064] | +0.056 [+0.018, +0.096] | −0.005 |
| 上下文：WIDE_tile − T60 | −0.019 [−0.034, −0.002] | +0.059 [+0.014, +0.108] | −0.080 [−0.124, −0.034] | +0.006 |

- **密度有效，但效果的符號完全依資料來源分裂。** 逐 benchmark：A1 +0.056、A2 +0.111、A3 +0.269、A4 +0.185；NAB 五組 −0.041 至 −0.186；MSL −0.112、SMAP −0.127。
- **Yahoo 零容忍點 AP（P-only）：0.129 → 0.388**；A2 為 0.12 → 0.74（Chronos 0.82）。依上面的粒度論證，這大部分是買回粒度。
- **4 px／點的 CLIP 在 Yahoo 追上原始值管線：** T60 P-only 的 VUS 0.658，對 RAWD 走 1 px 管線 0.652（差 +0.006 [−0.015, +0.026]），仍低於 DIFF 0.701（−0.043 [−0.074, −0.015]）與 Chronos 0.790。
- **補回上下文救回很少，且不穩定。** NAB 損失 0.099，補回後只救回 0.023（內插）或 0.059（平鋪）；NASA 則是內插 +0.056、平鋪 −0.080，方向相反。兩種位置編碼都超出 CLIP 的預訓練分布，所以結論只能是「這兩種做法都沒有穩定救回」，不能讀成「encoder 上下文不重要」。
- **重疊版本平均本身值 +0.053 VUS**（標準 4 版本 − 1 版本；Yahoo +0.047、NAB +0.062、NASA +0.045）。所以單獨跑 w60 比現行管線差：T60 − 標準 OEWK FULL 的 P1 為 −0.063（NAB −0.160、NASA −0.164、Yahoo +0.109）。

**沒有被這個設計分開的因素**（反方審查的設計批判，我同意）：
- tile 臂的 L／M 尺度時間跨度也一起縮成 1/4；
- tile 邊界 token 的比例是原來的 4 倍，拼接處線段中斷；
- memory 的單位從重疊窗口變成不重疊 tile；
- 線條斜率與筆畫寬度的像素幾何一併改變。

因此「被比較 token 的時間跨度是主控變數」目前是**假說**，不是已辨識的機制。

**匯總方式的敏感度：** 密度效應在 11 組等權下是 −0.010，序列加權下是 +0.094（Yahoo 占 75% 的序列）。

**同一來源內的唯一線索（A1，n = 64）：** 密度效應在 POINT 層 +0.152（15 條）、MIXED +0.070（28 條）、LONG +0.035（5 條）、SHORT −0.052（16 條）。樣本太小，只能當假說來源。

### E.3 DX-2／DX-3：固定無標籤融合，以及同密度對照

**設計。** A = 標準 1 px／點的 OEWK FULL 分數；B = 另一個視圖的分數。融合規則事前固定兩種：每條序列各自做穩健 z 分數後取平均（ZMEAN）或取最大（ZMAX）。

| 融合臂（ZMEAN，VUS） | NAB | NASA | Yahoo | P1 |
|---|---|---|---|---|
| 現行 OEWK FULL（不融合） | 0.491 | 0.639 | 0.523 | 0.530 |
| ＋ 同密度對照（1 px／點、1 版本、P-only） | 0.455 | 0.623 | 0.526 | 0.512 |
| ＋ T60 P-only | 0.437 | 0.600 | 0.638 | 0.540 |
| ＋ WIDE_interp P-only | 0.456 | 0.612 | 0.634 | 0.549 |
| ＋ WIDE_tile P-only | 0.479 | 0.577 | 0.662 | 0.563 |

- ＋ WIDE_interp P-only 對現行：P1 +0.020 [+0.011, +0.029]；Yahoo +0.111、NAB −0.035、NASA −0.027。零容忍點 AP 的 P1 由 0.395 升到 0.442。
- **多重比較揭露：** DX-2 一共算了 8 個融合變體（2 規則 × 4 個視圖），P1 範圍 0.531–0.563，全部不低於現行的 0.530。上面引用的是其中較好的幾個，屬事後挑選。
- **同密度對照（DX-3）：** 與同為 1 px／點的視圖融合，P1 反而下降（−0.018 [−0.024, −0.012]）。扣除對照後，4 px／點視圖的貢獻為 +0.019 至 +0.052（CI 不含 0），全部來自 Yahoo。保留：對照視圖是標準分數自身版本的子集，不是獨立視圖，所以它只排除「多一個視圖本身就有幫助」這個解釋。
- **融合後 Yahoo 仍輸簡單基線：** 0.634–0.662，對 DIFF 0.701、Chronos 0.790。依家族用標籤挑最佳（NAB／NASA 用 CLIP、Yahoo 用 Chronos）的 P1 是 0.627，高於任何融合結果；這個上界不可部署。
- 判讀：這是「大贏小輸」，符合 Owner 在 Issue #58 接受的政策，但**不是**處處不輸，也沒有改變「Yahoo 上簡單方法更好」的事實。

**近鄰互不重疊（OEWK_NT）。** 文獻子代理指出 OEWK 的前 3 近鄰可能彼此重疊，Matrix Profile 系會排除。實測：缺陷確實普遍（P 尺度有 26–87% 的 token 其前 3 近鄰含重疊窗口；NAB Art 例外，約 15%），但修正後 P1 只 +0.008 [−0.001, +0.018]。

### E.4 本輪對先前兩個候選問題的回答

- **Q-B（Yahoo 的劣勢屬 memory 協定還是視覺管線）：** 兩者都不是完整答案。主因是兩者共享的時間粒度與讀出；其次是表徵（Yahoo 上 CLIP − RAWD 為 −0.106）；memory 污染不是約束條件。
- **Q-A（固定 240 點上下文、提高像素密度，能否得到點異常增益而不付 NAB 的代價）：** 增益成立，「不付代價」不成立。代價主要不來自 encoder 上下文。

## F. Rejected Ideas（否決的方向與理由）

| 方向 | 理由 | 什麼證據會讓它復活 |
|---|---|---|
| 以 OEWK 作為新演算法主張 | 三個成分都有直接先例；MMPAD 是 transductive 的全向量版本 | 無（只能當修補與應用） |
| 近鄰互不重疊的 kNN | +0.008，CI 含 0 | 無 |
| 抗污染 memory（針對點異常） | oracle 乾淨 memory 在 Yahoo −0.007；原始值在污染 memory 下 column AP 0.99 | NASA 的 +0.039 若在新資料重現，可作為長事件家族的小型研究 |
| 寬畫布作為「兩全」的修復 | PXD-1：救回少且隨位置編碼變號 | 原生支援可變解析度的 encoder（如 DINOv2 加 registers）上重做，且在受控注入資料上顯示穩定救回 |
| 輕量適配 CLIP（LoRA／LayerNorm） | 需要訓練與驗證切分，但所有標籤都已讀；Yahoo 上必須先勝過 RAWD 0.629、DIFF 0.701、Chronos 0.790；「CLIP 丟失細線」只在 A3／A4 對像素成立 | 零訓練上限檢查先過：在受控注入資料上，CLIP 的 column AP 明顯低於像素 CNN 探針，且這個差距不能靠像素密度消除 |
| 只換讀出 operator | 零容忍下是粒度恆等式；引入原始 1D 訊號即成為與 DIFF 融合 | 無（併入密度分析） |
| 與原始值偵測器融合／路由 | E-HYB 已無 label-free 非劣規則；本輪兩個密度的融合也只能大贏小輸 | 在未讀資料上通過單一預註冊規則 |
| 轉向 TSFM／Matrix Profile／原始值 memory | 沒有非視覺臂全面勝出（RAWD 的 P1 0.454、Chronos 0.422、MP 0.326，都低於 CLIP 0.530）；該領域已有成熟方法，碩論更難有新意 | 新資料上 OEWK 不高於同協定的原始值 kNN |
| 兩兩尺度組合、再調 k／中心化／白化 | 先前各輪與 Reviewer 的理由仍成立；本輪沒有新證據支持 | — |

## G. Top 2 Research Proposals

### G.1 提案一（主線）：ViT4TS 的適用邊界與受控分解

- **Research Gap：** 視覺式 patch-memory TSAD 何時有效、為什麼在點異常失效，目前所有說法都與資料來源混淆（§B 的 G6）。在本次檢索範圍內，沒有工作在免訓練 patch 比對下，把表徵、memory、像素密度、上下文放在同一條管線分開量測。
- **與先前工作的實質區別：** 不主張新演算法。主張的是 (a) 對已發表方法的可重現修補（FIXED、OEWK，來源標明）；(b) 一組受控分解量測；(c) 明確的失敗範圍。
- **具體設計（缺的那一塊）：受控注入因子實驗。**
  - 底序列：不使用任何已讀標籤的「異常」資訊。候選是合成生成器（沿用 P0-C、SYN-1 的生成器）加 label-free 的真實正常段。底序列的來源需在協定中先固定。
  - 注入：事件長度 ℓ ∈ {1, 4, 16, 64, 256} 點，幅度以雜訊標準差的倍數固定數個水準，每條序列的事件數固定。
  - 因子：像素密度 {1, 2, 4} px／點 × 重疊版本數 {1, 4} × 表徵 {CLIP, RAWD} × memory 固定為 OEWK。上下文因子只在可原生變解析度的 encoder 可用時加入。
  - 指標：VUS-PR、零容忍 AP、column 層級 AP。
  - **數學假說（可推翻）：** 令 e = 一個 token 涵蓋的點數。對長度 ℓ 的事件，存在最適 e*(ℓ)，且 e* 隨 ℓ 單調不減。操作化：在同一批底序列上，「密度 × 事件長度」的交互作用顯著，且方向為短事件偏好高密度、長事件偏好低密度。
  - **反例：** 同底序列上沒有交互作用，或方向相反。那麼 PXD-1 中依來源分裂的符號就是資料集差異，不是事件長度；「時間跨度」敘事撤回，論文只保留描述性的適用邊界。
- **預期可改善的範圍：** 不追求分數改善。交付的是可辨識的機制陳述，以及「何時該用視覺管線」的判準。
- **最重要的失敗風險：** 合成注入不代表真實異常；口試委員認為這只是分析而沒有方法。緩解：方法章誠實定位為修補，並以 UCR 封存結果為錨。
- **Go／No-Go：**
  - Go：協定先審查並封存；注入實驗一次執行。無論交互作用是否成立，都寫進論文（成立則為機制章，不成立則為否證章）。
  - No-Go：若底序列的選擇無法做到不依賴已讀標籤，就只用純合成底序列，並在限制章說明。
- **成本：** 只需渲染與 encode，量級與 PXD-1 相同（約 16 分鐘 GPU）。

### G.2 提案二（條件式方法候選）：雙密度 ViT4TS

- **Research Gap：** 現行 L／M／P 三尺度的時間跨度只涵蓋 16–48 點；點事件需要更小的跨度。PXD-1 與 DX-2／DX-3 顯示 4 px／點的視圖帶來的資訊不是同密度視圖能提供的。
- **與先前工作的實質區別：** ViT4TS 用 token 池化做多尺度（只能變粗）；本候選用重新渲染做更細的尺度。在本次檢索範圍內，未見在免訓練 patch 比對下的對應工作。但概念上屬「多尺度集成」，新意有限。
- **具體方法：** 單一固定規則，不再挑選：標準 1 px／點 OEWK FULL 與 4 px／點視圖（P-only）各自做每序列穩健 z 分數後取平均。4 px／點視圖應補上 4 個重疊版本（本輪只有 1 個版本，這對它不利）。
- **最小實驗與反例：**
  1. 必須先通過 G.1 的注入實驗：交互作用成立，才有機制依據。
  2. 預註冊單一融合變體，對照同密度集成與「標準分數加第二個 1 px 視圖」。
  3. 必須與 DIFF、Chronos、MP k 近鄰並列，並報告 NAB／NASA 的損失。
  4. 反例：預註冊變體不高於同密度集成對照；或 NAB／NASA 的損失超過事前邊界。
- **預期可改善的範圍：** 點與短事件；探索性結果是 Yahoo +0.11、P1 +0.02。
- **最重要的失敗風險：** 增益只在 Yahoo，而那裡簡單基線更好、基準品質有爭議；審稿人可用「這只是尺度調整加兩視圖融合」否定；沒有未讀資料可確認。
- **Go／No-Go：**
  - Go 的條件（全部成立）：G.1 的交互作用成立；Owner 能提供或同意取得一個含點／短事件、非 Yahoo 的新來源；預註冊變體在該資料上高於同密度對照。
  - 否則 No-Go，雙密度只作為 G.1 的分析結果寫入。

## H. Final Research Decision

**`CONTINUE_VIT4TS_WITH_SCOPED_OEWK`**

**理由：**
1. 唯一有封存、當時未讀資料支持的正向結果是 OEWK 對 M0 的修補（UCR）；本輪新增的同協定對照顯示視覺 token 在 NAB／NASA 確實優於原始表徵。這符合專案原本的定位：改進一篇近期論文的一個核心機制，不要求打敗 SOTA。
2. 沒有選 `CONTINUE_VIT4TS_WITH_NEW_MECHANISM`：本輪的兩個機制候選，一個實測無效（近鄰互不重疊），一個只有來源分裂的取捨與事後挑選的融合（雙密度），機制尚未辨識，也無法確認。
3. 沒有選 `PIVOT_TO_ANOTHER_TSAD_ARCHITECTURE`：沒有任何非視覺臂在 11 組等權下勝過 CLIP；轉向後的領域已有成熟方法。
4. 沒有選 `NO_DEFENSIBLE_NOVELTY_FOUND`：方法層級確實沒有；但受控分解量測是可辯護的分析貢獻，且論文規格不要求方法新穎性。**若口試標準要求新演算法，這個決策就應改為 `NO_DEFENSIBLE_NOVELTY_FOUND`。**

**論文核心必須改寫的地方：**
- 題目與摘要不寫「新的 memory 聚合方法」，改寫為「ViT4TS 的 memory 修補、適用邊界與受控分解」。
- OEWK 明確標為 MuSc 與 Matrix Profile 既有做法在渲染時序上的應用。
- +0.0681 一律附註「NAB／NASA；Yahoo 約為 0」。
- 新增一章：DX-1／PXD-1 的分解，加上 G.1 的注入實驗。

**反駁自己的選擇：**
- 範圍限定的 OEWK 沒有新機制，其 paper-11 增量可能只是對弱基準的修復。視覺管線在 11 組等權下的 0.530，離依家族挑最佳的 0.627 有明顯差距。
- 若 Owner 認為點異常是重要場景，雙密度在序列加權下有 +0.078，比 OEWK 更像一個方法；我壓低它的評價，是因為 Yahoo 的基準品質、效果依來源分裂與事後挑選。這三點若被 G.1 與新資料推翻，決策應升級為 `CONTINUE_VIT4TS_WITH_NEW_MECHANISM`。

**需要 Owner 決定的事（不影響本報告的結論）：**
1. 口試或投稿的標準是否要求方法新穎性。這決定上面第 4 點。
2. 是否授權 G.1 的注入實驗（需先寫協定）。
3. 是否能取得一個含點／短事件、非 Yahoo 的新來源。這決定 G.2 是否啟動。

## 附錄：子代理報告與其自述的偏離

| 報告 | 內容 | 自述的主要偏離 |
|---|---|---|
| [LIT_A_vision_tsfm_prior_art.md](subagent_reports/LIT_A_vision_tsfm_prior_art.md) | 視覺式／基礎模型 TSAD，41 列 | 只有 VLM4TS 全文閱讀；約 30 篇部分閱讀；未讀圖 |
| [LIT_B_memory_patch_prior_art.md](subagent_reports/LIT_B_memory_patch_prior_art.md) | memory／patch AD、discord，39 列；OEWK 等價性分析 | 無全文閱讀；約 25 篇讀到方法或消融；等價性未做數值驗證 |
| [ARCH_dataflow_and_bottlenecks.md](subagent_reports/ARCH_dataflow_and_bottlenecks.md) | 逐階段 dataflow（含 file:line）、未測設計選擇 | 未讀論文；無真實資料；未載入模型 |
| [EVIDENCE_AUDIT_matrix.md](subagent_reports/EVIDENCE_AUDIT_matrix.md) | 72 列 Known／Unknown 矩陣與重算 | 只重算 6 個逐序列 CSV；其餘為引用 |
| [ADVERSARIAL_REVIEW.md](subagent_reports/ADVERSARIAL_REVIEW.md) | 對 C1–C6 的反方審查與獨立重算 | 文獻只到搜尋片段；設計批判為靜態讀程式 |

**我與子代理不一致之處：**
- 反方審查把「乾淨 memory 的回退比例」標為未驗證，並懷疑超過 50%。實際是 A3 29.4%、A4 27.2%，其餘接近 0（`dx1_score_info.json`）。
- 反方審查建議的同密度集成對照，我已補跑（DX-3）。
- 架構子代理把讀出排為第一優先的未測項。DX-1 之後我認為讀出與粒度應合併看待：零容忍下是恆等式，有容忍下的剩餘差距約 0.05 VUS。
- 稽核子代理用分數身分只找到 3 對重複序列，repo 文件記載 4 組（以數值欄 sha 判定）。兩者判定方法不同；去重不改變結論。
