# Stage 7 元件目錄：以 ViT4TS 為基底的方法整合（COMPONENT_CATALOG）

日期：2026-12-09｜範圍：`research/core_synthesis_2026_12_02/`（路徑皆以此為根）｜性質：文獻與既有證據彙整＋實作規格，**未執行任何模型、未產生任何新結果**｜依據：`stage7/STAGE7_BRIEF.md`（Owner 2026-12-09 指示：以 ViT4TS 為基底，結合各論文優點，不再追求全新機制）。

## 0. 讀取範圍、核實程度與數字規則

- **已讀**：`paper/CLAIMS_LEDGER.md`、`stage4/STAGE4_REPORT.md`、`stage4/agents/S4_BENCH/S4_BENCH_DEV_TABLE.md`、`stage5/STAGE5_LOG.md`、`stage6/STAGE6_PLAN_DRAFT.md`、`stage6/agents/S6_LIT/S6_LIT_REPORT.md`、`stage5/agents/S5_LIT/S5_LIT_REPORT.md`、`stage4/agents/S4_NIPS/*`、`S4_ROBUST`／`S4_MUSC`／`S4_WINCLIP`／`S4_GRAPH`／`S4_INTERNAL`／`S4_WHY`／`S4_POP`／`S4_TRANS` 報告、`stage4/agents/S4_MAIN/lab.py` 與 `MAIN_LOG.md` 部分段落、`stage5/agents/S5_P4/S5_P4_REPORT.md` 的 FUSE 表。
- **未讀（依規則）**：`stage5/agents/S5_P5/results/`、`S5_P5_REPORT.md`、`stage6/agents/S6_W0/` 及任何 P5、Stage 6 結果檔。凡涉及 P5／Stage 6 的臂（TD-k3、LBO-k3、EGR-RR、W2-Q、W2-R、W3-mini 等），本目錄只引**預登記文字或計畫**，一律視為「結果未知」。
- **數字**：repo 內數字逐字抄自來源並附路徑；除標示【推導】者外不重算。【推導】都只是兩個已列數字的加減，並註明。
- **官方程式碼與授權**：2026-12-09 以 GitHub API 與 LICENSE 原檔核對。「無授權」＝repo 沒有 LICENSE，預設保留所有權利：可讀、可據論文重新實作，但**不應把程式碼複製進我們的 repo 或發表**，需要時向作者請求授權。
- **未能核實**：HYDRA 全文 PDF（抓取失敗，只讀到 README 與摘要，因此**超參數預設值只有 README 範例層級**）；DAMP／MERLIN 官方碼位置與授權；Anlu、TRACE 的程式碼（以 GitHub 搜尋未找到，**不等於不存在**）；AF-CLIP／AA-CLIP 授權（沿用 S5_LIT，未重查）；ClearCLIP／SCLIP／NACLIP 的細節沿用 S6_LIT 的摘要層級。所有查詢未含專案名稱或個人資訊。

### 0.1 先讀這五個證據導向的事實（它們決定了後面的排序）

1. **F1 在 x30 之上的剩餘空間很小。** S4_ROBUST：參考去污 SP-REF 在 MULTI 的 k3 +.082（q10）／+.095（q20），但在 x30 只有 +.0084 [−.0009,+.0175]（CI 跨 0）；E21 的 label-free 路由在 DEV-B 的理論 oracle 缺口僅 .016。→ `S4_ROBUST_REPORT.md:66-92`；`STAGE4_REPORT.md:243`。
2. **UCR 與 MULTI 對近鄰統計的偏好相反，且 label-free 路由已失敗。** 官方 bench：DEV-A UCR PCW_k3 .5331 > PCW_x30 .4046（DEV-B .4846 > .4171）；DEV-A MULTI PCW_x30 .6379 > PCW_k3 .4575（DEV-B .6814 > .5271）。E21 的 RR 路由退化為固定 PCW-x30（AUROC .463／.590）。→ `S4_BENCH_DEV_TABLE.md:121-127`；`STAGE4_REPORT.md:241-242`。**因此值得找的是「消除衝突的元件」，不是「在兩個設定間選的路由」。**
3. **mini-lab 與官方 harness 在 MULTI 的 PCW_x30 − RAW_x30 方向不同。** lab E15 185 組 −.024 [−.041,−.008]；官方 bench DEV-A MULTI +.0227 [−.0034,+.0491]、DEV-B MULTI +.0562 [+.0162,+.0995]（契約不同：參考數、VUS 視窗、尾端處理）。→ `STAGE4_REPORT.md:132,152`；`S4_BENCH_DEV_TABLE.md:88,108`。**組合的最終判定必須在官方 harness 上做，lab 只做篩選。**
4. **改變渲染或分數語意的零樣本嘗試幾乎全部失敗**（recurrence plot、依周期重取樣視窗、RGB 斜率／曲率通道、CLIP 文字塔、跨層軌跡／attention／高範數訊號、圖連通性、反事實意外度）。成功或相對穩的都集中在**不動渲染的參考側統計**（x30、PCW、SP-REF）。→ §4。
5. **有監督讀出在 MULTI 短事件有可觀增益、但在 UCR 與跨域受傷。** P1：M4 − PCW_x30 MULTI 短事件 +.136 [.112,.159]（`STAGE5_LOG.md:7` 未標指標；帳本 F01 同分層的 AP 為 +.075307 [.052588,.097010]），UCR −.173；P4：R4 在 INCART-S −.108（HARMFUL），EGR-v2 − PCW_x30 +.076 [−.008,+.159]（CI 跨 0，次要）。→ `STAGE5_LOG.md:5-8,50-56`。

---

## 1. 元件總表（31 個候選）

記號：**F**＝對應的失效模式（F1 自參照副本遮蔽、F2 halo、F3 週期形態、F4 資料族異質性、F5 短弱事件定位、F6 跨領域轉移）；**模式**＝零樣本（Z）／需訓練（T）；**證據**＝我們自己的資料對該元件的支持：＋支持、○無或不足、−負面、±混合；**授權**：A2＝Apache-2.0、MIT、BSD3、NC＝非商用、無＝無授權檔；**新 encode**＝相對於現有 layer-12 cache 的額外前向（DEV 全池約 10⁵ 視窗：Stage 6 計畫估 102,000 視窗約 15 分鐘 GPU，實測速率隨 slot 差 6 倍，見 §1.4）。

| ID | 元件 | 側 | F | 模式 | 新 encode | 證據 | 授權（官方碼） | 第一批？ |
|---|---|---|---|---|---|---|---|---|
| R1 | 時間去重 kNN（擴大排除帶／block-min） | 參考 | F1(F3,F4) | Z | 0 | ＋（相關）；P5 預登記診斷臂 TD-k3，結果未知 | 自行實作 | **是** |
| R2 | SP-REF 視窗級參考去污（含軟權重版） | 參考 | F1 | Z | 0 | ±（MULTI k3 ＋，UCR −，x30 ○） | 自有實作；SoftPatch 無授權 | **是（與 R1 二選一）** |
| R3 | SoftPatch 式 patch 級去噪＋軟分數 | 參考 | F1 | Z | 0 | ○ | 無 | 否（R2 的 patch 版） |
| R4 | HYDRA 階層參考（token 版） | 參考 | F1,F4 | Z | 0 | ○ | A2 | 否 |
| R5 | DAMP／MERLIN 左（因果）參照 | 參考 | F1 | Z | 0 | **−** | 未核實；stumpy BSD3 | 否 |
| R6 | PatchCore 式貪婪 coreset 去冗餘 | 參考 | F1 | Z | 0 | ○ | A2 | 否 |
| R7 | median 記憶（上游 FIXED M0） | 參考 | — | Z | 0 | **−**（OEWK 較佳） | VLM4TS 無授權 | 否（已取代） |
| R8 | 比例稀有度 x30（MuSc／RareCLIP） | 參考 | F1 | Z | 0 | ＋（已採用） | MuSc MIT；RareCLIP 無 | 基線 |
| R9 | 獨立正常參考（TRACE 式記憶、COMET prototype、PREF／POP） | 參考 | F1,F6 | Z | 0～數千 | **−** | COMET MIT；TRACE 碼未找到 | 否 |
| T1 | ClearCLIP 末層修改 | 表徵 | F2 | Z | ≈1× | ○（合成機制＋） | 無 | **是（單因子探針）** |
| T2 | SCLIP／NACLIP／SC-CLIP 注意力替換 | 表徵 | F2 | Z | ≈1× | ○ | MIT／MIT／MIT | 否（T1 的備選） |
| T3 | Test-time registers | 表徵 | F2(F4) | Z | ≈1× | ○ | 無 | 否 |
| T4 | 多層 token（中層，TiViT／InCTRL／PaDiM 式） | 表徵 | F3,F5 | Z | 40 條 pilot ≈10⁴；全池 ≈1×（目前僅有 layer-12 cache） | ○／± | 自行實作 | 備選 |
| T5 | 骨幹替換（DINOv2／DINO／MAE／SigLIP） | 表徵 | F3,F4,F6 | Z | ≈1×／骨幹 | ○（TRACE 與 VETime 方向相反） | DINOv2 A2；DINO A2；MAE **NC** | 否（先量測再議） |
| T6 | 局部時間放大／多視窗長度 | 表徵 | F5 | Z | ≈2×（W=120） | ○（設計存在、無執行紀錄） | 自行實作 | **是（單因子探針）** |
| T7 | VLM4TS 特徵層多尺度池化（k×k） | 表徵 | F3,F5 | Z | 0 | ○ | 無（VLM4TS） | **是** |
| T8 | PCW 位置置中＋白化（已內建）／家族旗標 | 表徵 | F3,F4 | Z | 0 | ± | 自有 | 基線 |
| T9 | patch 位置對齊（pos／nbr；VETime PTA） | 表徵 | F3 | Z | 0 | **−** | VETime A2 | 否 |
| T10 | 渲染前處理的穩健縮放（工程候選） | 表徵 | F5,F2 | Z | ≈1× | ○ | 無來源 | 否 |
| H1 | 週期 discord／MP 互補專家（固定權重＋週期閘） | 讀出 | F3 | Z | 0 | ±（oracle 缺口 ＋，融合史 −） | stumpy BSD3；TSB-AD A2 | **是（先量測）** |
| H2 | HYDRA 數值專家（先量測、後融合） | 讀出 | F1,F3 | Z | 0 | ○ | A2 | **是（先量測）** |
| H3 | 頻率／週期折疊特徵（VETime 渲染、#99 adapter） | 讀出 | F3 | T／Z | ≥1× | **−**（#99 真實 +.006） | VETime A2 | 否 |
| H4 | VETime 推論專家＋動態融合 | 讀出 | F3,F5,F6 | Z（外部模型） | 0 | ○ | A2，權重在 HF | 備選 |
| H5 | 監督式 EGR 欄級 gated 讀出（P1–P4） | 讀出 | F5,F4 | T | 0（用現有 cache） | ±（MULTI ＋、UCR／跨域 −） | 自有 | 讀出層候選（P5 後） |
| H6 | InCTRL 式 q−r 殘差（W2-R 的 A／B／C） | 讀出 | F1 | T | 0 | ○（W2-R 結果未知） | A2 | 否（待 Stage 6） |
| H7 | 反事實配對訓練（Anlu／CAPS） | 訓練 | F1,F4 | T | ≈1× | ○ | CAPS 無；Anlu 碼未找到 | 否 |
| H8 | 選擇性一致性（Co-TSFA／Veitch／W2-Q 三項約束） | 訓練 | F2 | T | ≈1×（layer 4/8/12） | ○（S2F 失敗 −） | Co-TSFA MIT（預測任務） | 否（待 W1 分流） |
| H9 | VisualAD／AF-CLIP／AA-CLIP 時間欄 adapter | 訓練 | F5 | T | 0～≈1× | −（VisualAD 式 M2）／○ | VisualAD 無 | 否 |
| H10 | Conformal 校準（window-p、split／jackknife） | 後處理 | 操作點 | Z | 0 | ±（不改排序） | 自行實作 | **是（獨立軌道）** |
| H11 | 分數層 pooled-tail 校準（取代每序列 robust-z） | 後處理 | F2 | Z | 0 | ○（僅合成） | 自行實作 | 否 |
| H12 | 路由／選模（RAMSAD、MetaOD、RR-MoA、E21、P3／P4 router） | 路由 | F4,F6 | T／Z | 0 | **−** | 各自 | 否 |

### 1.1 失效模式 × 元件覆蓋圖

| F | 有證據支持的元件 | 只有文獻動機（○） | 已被我們的資料否定（−） |
|---|---|---|---|
| F1 副本遮蔽 | R8（已採用）、R2（MULTI k3）、R1（機制相關） | R3、R4、R6、H2、H6、H7 | R5、R7、R9、H12 |
| F2 halo | —（真實資料上 halo 的重要性仍**未被檢驗**，H02 已撤回） | T1、T2、T3、H8、H11 | 視圖排除／內插（C02）、token 修正器 S2F（C07） |
| F3 週期形態 | T8（已內建）、H1（oracle 缺口） | T4、T5、T7、H2、H3、H4 | recurrence plot、周期重取樣、T9 |
| F4 族群異質性 | —（無任何零樣本元件被證實） | R4、T5 | 雙通道／部分白化、H12 |
| F5 短弱事件 | H5（監督式，MULTI 短事件） | T6、T7、H9 | NUM 融合（H14 撤回） |
| F6 跨領域 | —（唯一正向訊號是 EGR-v2，CI 跨 0） | H4、T5 | R9（P4 路由器 HARMFUL，F05） |

**F2、F4、F6 目前沒有任何零樣本元件有自己資料的支持**；這是第一批只能保守的原因。

### 1.2 成本單位換算

- **新 encode**欄：「≈1×」＝對 DEV 全池（523 條；Stage 6 計畫估 102,000 視窗）重新前向一次；40 條分層 pilot 約 9,000–11,000 視窗（S4_INTERNAL pilot 9,541 forwards；S4_POP 5,853）。
- **GPU 時間**：量級，非預測。S5 P4 外部準備 53,349 forwards／288 GPU 秒（≈185 視窗／秒）；Stage 6 計畫估 102,000 視窗約 15 分鐘；E20 遠端 45,412 forwards／1,627 GPU 秒（≈28 視窗／秒）。故 10⁵ 視窗＝**約 10 分鐘～1 小時**，取決於 slot 與 CPU 限制；**每次 encode 都要寫 ledger，且遵守 slot／記憶體規則**（STAGE7_BRIEF）。
- **cache 儲存**：layer-12 cache 每視窗 225×896 fp16 ≈ 0.40 MB，10⁵ 視窗 ≈ 40 GB；若要保留 layer-11 殘差流（T1／T2／T3 可由它離線重算多種末層變體）每視窗含 CLS 約 0.41 MB，量級相同。
- **kNN 成本**：參考側元件（R1–R4、R6）都重用既有 cache，只重算近鄰；S4_ROBUST 在 289 條全清單上跑完多臂共 4,556 GPU 秒（`S4_ROBUST_REPORT.md:127`）可作單臂量級的上界參照。

---

## 2. 元件卡

每張卡的欄位：來源／優點／F／實作（改哪一步、模式、超參數與預設）／碼與授權／成本／既有證據／風險。「超參數預設」欄會誠實標示**沒有事前可辯護的預設**之處。

### 2.1 參考側

#### R1　時間去重 kNN（擴大排除帶／block-min）
- **來源**：概念來自 twin-freak 的處理譜系（MERLIN 以第 k 近鄰、DAMP 以左參照；見 S6_LIT §2）與 Disk-Aware Discord 的互相接近異常群討論（`STAGE4_REPORT.md:95`）；**我們自己的 P5 預登記有免訓練診斷臂 TD-k3**（CLAIMS_LEDGER I05；`stage5/PREREG_S5_P5.md:136-141` 經帳本引用；AUDIT M5 稱該臂「未接線」，**我未讀任何 P5 結果，不知道是否有數字**）。
- **核心優點**：k 個近鄰必須來自 k 個**時間上獨立的區塊**，使一個長事件（跨多個不重疊視窗）只算一個參考單位，不能靠自己的延伸部分把自己解釋掉。
- **F**：F1，並嘗試化解 F3／F4 的衝突（UCR 要 k3 的銳利，MULTI 要避免長事件自我解釋）。依據：事件**中位長度**與 x30−k3 的相關 +.539、事件**數**幾乎無關 +.057（B01）；k3→x30 的增益來自「近鄰數×聚合」交互作用（B02）。
- **實作**：改 `knn_grid` 的 `excl` 遮罩與近鄰選取（`lab.py:105-125,167-170`）。
  - **R1a 擴大排除帶**：`overlap_excl(st, W, gap=g·W)`（函式已有 `gap` 參數），g∈{1（現行）, 2, 4}。零樣本、一行改動。
  - **R1b block-min**：把參考視窗依起點分成寬 B 的時間區塊，每個區塊對每個 query patch 取最小距離，再對「區塊」做 k3 或 x30。
  - **超參數預設**：**沒有事前可辯護的唯一值。** 建議事前固定 g=2、B=4W（960 點，對齊 Stage 6 halo 剖面的遠端分界 > 960；`STAGE6_PLAN_DRAFT.md:55-58`），並把 {2,4}×{480,960,1920} 當**敏感度報告，不當選模空間**。序列太短、參考視窗數 < 3 時退回 g=1（事前規定）。
- **碼與授權**：自行實作（無外部碼）。
- **成本**：0 新 encode、0 訓練；每個臂約一次 E20 單臂的 kNN 成本。
- **既有證據**：B01、B02（`S4_WHY_REPORT.md:74-82`；`STAGE4_REPORT.md:162-174`）；B04 前綴參考翻轉相關但同時改了參考數與時間範圍；E22 短前綴使 x30 平均只有約 2 個近鄰（`STAGE4_REPORT.md:254`）→ **這提醒：去重後可用參考數會縮水，MULTI 中位只有數個非重疊視窗，可能比 E22 更糟**。
- **預期風險**：(1) 只擋「**相鄰**副本」，擋不了分散在時間軸各處的重複異常（那正是 x30 才處理的）；(2) 週期正常資料的合法近鄰常在時間上很近，排除帶可能傷 UCR 的 k3 優勢；(3) 與 R2、R4、R6 同屬 F1，不可疊加（§3）。

#### R2　SP-REF 視窗級參考去污（含軟權重版）
- **來源**：SoftPatch（NeurIPS 2022，arXiv:2403.14233；程式碼 `TencentYoutuResearch/AnomalyDetection-SoftPatch`，**無授權檔**）；本地實作為 S4_ROBUST 的 SP-REF。
- **優點**：先用既有排序分數把參考池中離群度最高的 q% 視窗移出，降低異常副本當參考的機會。
- **F**：F1。
- **實作**：改參考候選池：以 raw-x30 逐窗分數排序，移除最高 q%（S4_ROBUST 的做法；`S4_ROBUST_REPORT.md:35-42`）。**軟權重版**（新）：不移除，改以 SoftPatch 式權重 `w_j = 1 − rank_j/N` 讓離群參考貢獻較小。零樣本。**超參數：q∈{5,10,20}%，沒有事前可辯護的預設**；S4_ROBUST 的 q20 是事後最佳。若要用，**事前固定 q=10%**（中間值、且 prereg 已含），不要選 q20。
- **碼與授權**：本地 S4_ROBUST 的 `robust_runner.py` 可重用（自有）；SoftPatch 原碼無授權，只據論文實作。
- **成本**：0 新 encode；已有 289 條 DEV-A 的 cache 與 runner（4,556 GPU 秒含全部臂）。
- **既有證據**：MULTI k3 +.062／+.082／+.095（q5／q10／q20，185 組）；UCR q20 −.158 [−.257,−.069]；NONUCR +.076 [−.028,+.209]；x30 最佳 q10 僅 +.0084 [−.0009,+.0175]（`S4_ROBUST_REPORT.md:86-92`）。與 Σ 去污合併反而變差（聯合 −.064 vs SP-REF）。
- **風險**：(1) 對 x30 幾乎無增益（**因此 R2 只是在補 k3 的洞，而我們的基線已是 x30**）；(2) 傷 UCR（刪掉罕見但合法的正常型態）；(3) 以 raw-x30 排序去污，會連合法的少見狀態一起刪；(4) 全部數字來自 DEV-A 與事後 q。

#### R3　SoftPatch 式 patch 級去噪＋軟分數
- **來源**：同 R2，但在 **patch** 層：每個參考 patch 依自身的 kNN 離群分數去除最高 10%（Stage 6 S6-A1 的 DENOISE-k3；`STAGE6_PLAN_DRAFT.md:279-286`）。
- **優點**：保留窗內的正常 patch，只丟掉疑似異常 patch，避免 R2 整窗刪除的過度。
- **F**：F1。
- **實作**：在 `knn_grid` 的參考端對 `zr` 預先算「每 patch 對其他參考 patch 的 kNN 距離」，去除最高 10% 後再算 query 近鄰；零樣本。超參數 10% 為 S6-A1 的設定（無原論文依據）。
- **碼與授權**：無授權；自行實作。
- **成本**：0 encode；參考 patch 自身 kNN 是 (m·225)² 級，需分塊，比 R2 貴一個量級。
- **既有證據**：無（Stage 6 計畫列為探針臂，結果未知）。
- **風險**：自身 patch kNN 在高度重疊視窗上被時間重疊拉近，離群分數失真；須排除重疊（`overlap_excl`）；與 R2、R1 重疊。

#### R4　HYDRA 階層參考（token 版）
- **來源**：Huang, Liu, Boniol, Paparrizos. *HYDRA*, SIGMOD 2026, PACMMOD 4(3) Art.197, DOI [10.1145/3802074](https://dl.acm.org/doi/10.1145/3802074)；程式碼 [thedatumorg/HYDRA](https://github.com/thedatumorg/HYDRA)。
- **優點**：用近似近鄰＋圖式選擇挑代表性子序列，逐層建立越來越粗的參考集並以階層式集成融合，對重複異常與參考污染較穩，並降低對 z-score 的依賴。
- **F**：F1、F4（對正規化的依賴）。
- **實作**：在視窗（而非子序列）層做代表選取：level 0＝全部非重疊參考視窗；level l＝以窗級平均 token 的 farthest-first／k-center 選出 ½^l 比例的代表；每層算 OEWK 分數；跨層以 max-pool 或平均融合（README 範例用 `ensemble_maxpool_windows`）。零樣本。**超參數：層數、保留比例、融合方式——我只讀到 README 範例（`winsize=30, mode='approx'`），原文預設未核實**；本專案的版本屬重新詮釋，不是 HYDRA 複現。
- **碼與授權**：Apache-2.0（核對）。
- **成本**：0 encode；每層一次 kNN。
- **既有證據**：無。與 x30（比例統計）功能高度重疊；HYDRA 的「層層保守濾掉異常代表」與 SP-REF 同類（R2：x30 上無增益）。
- **風險**：新穎性已被 S6_LIT 標為審稿人必問；**第一批只做它的外部基準量測（H2），不做 token 版**。

#### R5　DAMP／MERLIN 左（因果）參照
- **來源**：DAMP（Lu, Wu, Mueen, Zuluaga, Keogh，KDD 2022，長版 `cs.ucr.edu/~eamonn/DAMP_long_version.pdf`）；MERLIN（ICDM 2020）；`stumpy`（BSD-3-Clause，LICENSE.txt 核對）提供左近鄰索引。
- **優點**：只與過去比，只標記第一次出現；天然避開後來的副本。
- **F**：F1。
- **實作**：`excl` 另加「參考起點 ≥ query 起點」排除；零樣本；無超參數。
- **碼與授權**：DAMP 官方碼位置與授權**未核實**；本專案自行實作。
- **成本**：0 encode。
- **既有證據（負）**：E15「因果化」（只限制參考時間，仍用整段 Own／PCW 統計）：raw k3 .763 → .608、PCW .678 → .337（`STAGE4_REPORT.md:192-194`）；歸因未隔離（不足 3 個參考時填 0、參考數減少、整段正規化都可能參與）。
- **風險**：第一次出現的異常之前的所有正常新型態都被當異常；Stage 6 已把 LEFT-k3 列為**對照臂**，目的是檢驗「增益是否只是重新學出左參照」，不是候選。

#### R6　PatchCore 式貪婪 coreset 去冗餘
- **來源**：Roth et al., *PatchCore*, CVPR 2022，arXiv [2106.08265](https://arxiv.org/abs/2106.08265)；[amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection)（Apache-2.0，核對）。
- **優點**：k-center 貪婪抽樣讓近乎相同的 patch 只留一個代表；異常副本因此只佔一個名額。
- **F**：F1。
- **實作**：把參考 patch bank 做 coreset（比例 1–10%）後再算 k3；零樣本。**預設比例：PatchCore 慣用 1%／10%，但它是影像記憶庫，對時間序列沒有預設的依據。**
- **成本**：0 encode；coreset 本身 O(m·225·ratio) 次距離。
- **既有證據**：無。
- **風險**：coreset 同時丟掉**密度資訊**，而 x30 依賴密度（「最小 30% 的平均」）；與 R1 同功能。僅列為候補。

#### R7　median 記憶（上游 FIXED M0）
- **來源**：VLM4TS（arXiv [2506.06836](https://arxiv.org/abs/2506.06836)；程式碼 `ZLHe0/VLM4TS`，**無授權**）：主實驗採「中位數參考」的省記憶體變體。
- **證據（負）**：同 readout 下 OEWK 優於 FIXED：全 DEV RAW_k3 − FIXED_PONLY +0.0825 [0.0518,0.1120]（`S4_BENCH_DEV_TABLE.md:70`）；INCART 同方向（+.186 [.054,.364]，10/0），MCM 沒有。FIXED 的形態型失敗「大部分來自 M0 memory」（E1）。**不建議回退。**

#### R8　比例稀有度 x30（MuSc／RareCLIP）— 已內建於基線
- **來源**：MuSc（ICLR 2024，interval average 預設 30%；[xrli-U/MuSc](https://github.com/xrli-U/MuSc)，MIT）；RareCLIP（ICCV 2025；`hjf02/RareCLIP`，無授權）。
- **證據**：官方 Eva 350 PCW_x30 .6508（對 RAW_k3 +.082 [.062,.102]）；E20 把 k3→x30 的增益定位在「近鄰數×聚合」；UCR 上 x30 反而傷（PCW x30−k3 −.086 [−.148,−.036]）。X=.30 是在 DEV-A 以「事先寫下的規則」選定（x05 .701、x10 .727、x30 .753、k3 .680），規則寫下時已看過部分中間結果（`STAGE4_REPORT.md:156`）。
- **用途**：本目錄的**基線 B0**（PCW_x30），所有元件相對它計分。

#### R9　獨立正常參考（TRACE 式記憶、COMET prototype、PREF／POP）
- **來源**：TRACE（arXiv [2612.10987](https://arxiv.org/abs/2612.10987)，AAAI 2027 接受；多變量、凍結 CLIP ViT-L/14、**外部乾淨正常記憶庫**、依賴感知軌跡渲染；TSB-AD-M VUS-PR .436；**未找到官方碼**）；COMET（NeurIPS 2026，arXiv 2602.01635，[JINU6497/COMET](https://github.com/JINU6497/COMET)，MIT）。
- **優點**：切斷「測試序列自身含異常卻當參考」的路徑。
- **F**：F1，F6。
- **實作**：把 reference 換成獨立 split 的 presumed-normal token（零樣本）；須有可辯護的乾淨正常資料。
- **證據（負）**：E22 PREF_RAW_k3 − SELF_PCWs_x30 在 DEV-B −.021 [−.048,+.005]（UCR −.137、NONUCR −.125、MULTI +.006）；E22 的 P1、P3 預測與結果相反（`STAGE4_REPORT.md:250-253`）；S4_POP 同家族跨組前綴 MULTI −.0271 [−.0607,−.0029]、UCR PCW −.6607（`S4_POP_REPORT.md:9-10`）；前綴多半很短（MULTI 中位 5 窗）且 22/59 條多事件前綴含異常標籤。
- **結論**：TRACE 的前提（外部乾淨正常資料）在 TSB-AD-U 的 `_tr_` 前綴上不成立。**不建議；若 Owner 取得外部乾淨正常資料，才重新評估。**

### 2.2 表徵側

#### T1　ClearCLIP 末層修改
- **來源**：Lan et al., *ClearCLIP*, ECCV 2024，arXiv [2407.12442](https://arxiv.org/abs/2407.12442)；[mc-lan/ClearCLIP](https://github.com/mc-lan/ClearCLIP)（**無授權檔**）。
- **優點**：免訓練；去掉最後一層的殘差連接、改用 self-self attention、捨棄 FFN，使 patch token 更局部、較少被全域 attention 拉動。
- **F**：F2（halo；key-block 介入使像素不變 token 位移縮減 71.8%，halo 配對效應縮減 86.0%，A02）。
- **實作**：改 `tokens()` 的 encoder 前向（`lab.py:82-102`）：以修改後的最後 block 取代原 layer-12 輸出，其餘不變。需對 open_clip ViT-B-16-plus-240 的最後 block 做 monkey-patch；**無超參數**（ClearCLIP 本身沒有調參旋鈕）。零樣本。
- **碼與授權**：無授權；據論文自行實作（只有一個 block 的改寫，量小）。
- **成本**：**≈1× 新 encode**（所有視窗用修改後的 block 重算）。若第一次 encode 順便存 layer-11 殘差流（≈40 GB／10⁵ 視窗），T1、T2、T3 的多種變體可離線重算而不再 encode。
- **既有證據**：只有合成：A02（oracle footprint，6 個 base）、A05 的 identity attention（末 3 層，Yahoo）VUS −0.028；**真實資料上 halo 的重要性沒被檢驗**（H02 撤回）。Stage 6 W1a／S6-A1 把 CLEAR-k3 列為探針臂，結果未知。
- **風險**：(1) 去掉全域 attention 同時去掉**有用 context**（A07：形狀／振幅不合上下文的異常，視覺通道有數值通道沒有的證據）——F3 週期形態可能因此受傷；(2) ClearCLIP 針對文字對齊的語意分割調過，對折線圖未驗證；(3) 效果與 PCW 的共變異數（以修改後 token 重估）交互。

#### T2　SCLIP／NACLIP／SC-CLIP 注意力替換
- **來源**：SCLIP（Wang et al., ECCV 2024，arXiv [2312.01597](https://arxiv.org/abs/2312.01597)，[wangf3014/SCLIP](https://github.com/wangf3014/SCLIP)，MIT）；NACLIP（arXiv 2404.08181，[sinahmr/NACLIP](https://github.com/sinahmr/NACLIP)，MIT；以鄰近性先驗的 attention——**arXiv 編號為我記憶所得，未開啟核對**）；SC-CLIP（arXiv [2411.15869](https://arxiv.org/abs/2411.15869)，[SuleBai/SC-CLIP](https://github.com/SuleBai/SC-CLIP)，MIT）。
- **優點**：同 T1，只改最後一層 attention；NACLIP 的**局部性先驗**特別貼合「時間欄鄰近」的結構。
- **F**：F2。實作與成本同 T1；超參數：NACLIP 的高斯核寬度（原文預設，我未核對值）。與 T1 **互為替代**，只選一個。
- **證據／風險**：同 T1；2026-11 有一篇比較這幾種免訓練方法的論文（arXiv 2611.28966，我只讀到標題與摘要節錄，未核實結論），**但屬語意分割**，與異常偵測無關。

#### T3　Test-time registers
- **來源**：Jiang et al., *Vision Transformers Don't Need Trained Registers*, NeurIPS 2025，arXiv [2506.08010](https://arxiv.org/abs/2506.08010)；[nickjiang2378/test-time-registers](https://github.com/nickjiang2378/test-time-registers)（**無授權檔**）；背景 Darcet et al.，arXiv 2309.16588。
- **優點**：免訓練，把高範數 outlier 激活轉移到額外 token，去除 patch 特徵圖的偽影。
- **F**：F2（以及 PCW 白化對高範數 token 的敏感，F4）。
- **實作**：需先在目標骨幹上找「register neurons」（要一批校準影像）；對折線圖是否存在這類 neuron **未驗證**。**超參數：neuron 數、選取閾值，沒有可辯護的預設。**
- **成本**：≈1× encode＋一次校準。
- **既有證據**：S4_INTERNAL 的「高範數 patch 當分數」−.492（`S4_INTERNAL_REPORT.md`），**這否定的是把它當異常分數，不是把它當偽影去除**。
- **風險**：不確定 ViT-B/16+（LAION）是否有此現象；優先度低。

#### T4　多層 token（中層；TiViT／InCTRL／PaDiM 式）
- **來源**：TiViT（arXiv [2506.08641](https://arxiv.org/abs/2506.08641)：中間層最有效）；InCTRL 的多層 patch 殘差（arXiv [2403.06495](https://arxiv.org/abs/2403.06495)；[mala-lab/InCTRL](https://github.com/mala-lab/InCTRL)，Apache-2.0）；PaDiM。
- **優點**：中層保留更多局部形態，降低末層的全域化。
- **F**：F3、F5。
- **實作**：近鄰距離改為 layer-8 與 layer-12 token 的（z-標準化後）距離加權和或串接；零樣本。**權重預設：等權（事前固定）**；沒有調參依據。
- **成本**：全池需 ≈1× encode（取 layer 4／8／12；Stage 6 W2-Q 本來就要）。**目前只有 layer-12 cache**（`STAGE6_PLAN_DRAFT.md:83`）；S4_INTERNAL 當時前向過 layer 4／8／12（40 條 pilot，9,541 forwards），但報告未說明 token 是否保留，**我未核實遠端是否仍有，不能假設成本為 0**。若沒有，40 條 pilot 約需 ≈10⁴ 視窗的 encode。
- **既有證據**：E8：PCW 下 layer 9 ≈ 12（.730 vs .731；`STAGE4_REPORT.md:182`）；S4_INTERNAL 的跨層**軌跡曲率**、attention entropy 當分數均為負（−.359／−.334），這與「中層特徵加入距離」不同，未被否定。
- **風險**：證據薄；若 layer 9 ≈ 12，增益空間小。

#### T5　骨幹替換（DINOv2／DINO v1／MAE／SigLIP）
- **來源**：DINOv2（arXiv [2304.07193](https://arxiv.org/abs/2304.07193)，[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)，Apache-2.0）；DINO v1（Apache-2.0，已封存）；MAE（[facebookresearch/mae](https://github.com/facebookresearch/mae)，**CC-BY-NC 4.0**，已封存）。
- **優點**：預訓練目標不同；影像 AD 慣用 DINOv2（BoundarySupport、AnomalyDINO）。
- **F**：F3、F4、F6（不同骨幹的異質性可能較小）。
- **實作**：換 `ForkEncoder`；輸入需對齊 15×15 網格（DINO v1 B/16 於 240；DINOv2 B/14 於 210，`STAGE6_PLAN_DRAFT.md:288-291`）；PCW 重估。**所有下游超參數須重新確認，這是最大的自由度膨脹來源。**
- **成本**：≈1×／骨幹；Stage 6 W3-mini 計畫已排。
- **既有證據**：D04：CLIP 對同架構隨機 ViT 大幅領先（+.535 [.421,.639]，18/0）；文獻方向互相衝突：TRACE CLIP .436／OpenCLIP B/16 .424／DINOv2 .380；VETime CLIP-Base 與 MAE-Base VUS-PR 32.72 vs 32.98（NAB）、30.90 vs 33.85（WSD）、86.12 vs 88.61（YAHOO；**訓練式，不可直接比**）。W3-mini 結果**未知**。
- **風險**：換骨幹 ＝ 重新來過；MAE 為非商用授權。**不放第一批**；W3-mini 與探針有結果後再決定。

#### T6　局部時間放大／多視窗長度
- **來源**：S4_NIPS_B §4B 的設計（TimeFT／EntroPE 的動機：patch 截斷稀釋局部資訊）；GDFlex（KDD 2025，DOI 10.1145/3711896.3736977）的多長度 discord；HYDRA 的多解析度。
- **優點**：較短的 raw window 拉伸到同一 240×240，使短尖峰佔更多 CLIP token。
- **F**：F5（短弱事件）。
- **實作**：raw window W∈{240, 120, 60}，皆渲染到 240×240；**局部 crop 沿用整序列固定 y 軸範圍，不得每 crop 重新 min-max**（否則同時放大振幅，S4_NIPS_B 的明確要求）；固定重疊比例（stride 60／30／15）；多尺度分數以調和平均（VLM4TS）或百分位平均融合（事前固定）。零樣本。**預設：W=120 加一個尺度、融合用調和平均**——這是 VLM4TS 的融合方式，有出處但未在本專案驗證。
- **成本**：W=120 約 2× 視窗數（≈2× encode，全池 ≈2×10⁵）；kNN 隨視窗數平方成長。
- **既有證據**：**repo 中沒有執行紀錄**（S4_NIPS_B 只是設計）。相關負證據：E1「依周期縮放視窗」（線性重取樣）.53 vs .628，且吃掉單點尖峰（id_137 .644→.017），但那是**縮小**而非放大。MULTI 短事件上監督式讀出有 +.136（指標見 §0.1-5 的註記），顯示此處**有空間**但不等於視覺放大能拿到。
- **風險**：視窗變短＝context 變短，F3 週期形態與長形態退化；須分層報（短事件／長形態）。

#### T7　VLM4TS 特徵層多尺度池化（k×k）
- **來源**：VLM4TS／ViT4TS（arXiv 2506.06836）：倒數第二層 patch 特徵＋k×k 平均池化形成多尺度；多尺度圖以調和平均融合。
- **優點**：0 encode 取得「較粗的 patch」，對較長的形狀與位置抖動較不敏感。
- **F**：F3（較長形狀）、F5。
- **實作**：對 cached 15×15 token 做 k×k 平均池化（k∈{1,3}，S4_GRAPH 已有 5×5 的實作可參考）後再 L2 normalize、算 OEWK；各尺度分數以調和平均融合。PCW 在池化前或後估計？**事前固定：池化後估（池化改變共變異數）**。**預設 k∈{1,3}**（原文以 k×k 為多尺度旋鈕，我未核對其預設集合）。
- **碼與授權**：VLM4TS 無授權；自行實作（量極小）。
- **成本**：0 encode；kNN ×(尺度數)。
- **既有證據**：**實驗台 `knn_grid` 只用 15×15 原生網格，OEWK 沒有池化消融（我未在 repo 找到）**；上游 FIXED 內含，但 FIXED 同時有 median 記憶與其他差異，無法分離。
- **風險**：證據空白；與 T6 同屬尺度互補，疊加時要注意重複計算短尺度。

#### T8　PCW 位置置中＋白化（已內建）／家族旗標
- **來源**：BERT-whitening、ZCA、位置去偏（RASA、DVT、INSID3）等（`STAGE4_REPORT.md:93`）。
- **證據**：D01–D02、E01：UCR-linked +.226／+.185，非 UCR 約持平，多事件 PCW-k3 −.085，外部 H1／H4 未達；官方 bench 全 DEV PCW_x30 − RAW_x30 +.0566 [.0362,.0776]，但 INCART-S 病人等權 RAW_x30 .685 > PCW_x30 .628。
- **用途**：基線元件。**不建議再加白化變體**（部分白化、NWP、截斷秩、Σ 插值皆負，§4）。「家族旗標」（依資料來源切換 raw／PCW）在跨域不可部署，屬 H12。

#### T9　patch 位置對齊（pos／nbr；VETime PTA）
- **來源**：VETime 的 Patch-level Temporal Alignment（arXiv [2602.16681](https://arxiv.org/abs/2602.16681)；訓練式）；本地 `knn_grid` 的 `mode='pos'`（同位置）、`'nbr'`（±1 欄）。
- **證據（負）**：相位對齊的位置記憶 .43–.45，低於 OEWK 的跨位置 min .628（PROTO-12，E1；`MAIN_LOG.md:14`）。**OEWK 的跨位置 min 就是在容忍相位變化。**不建議。

#### T10　渲染前處理的穩健縮放（工程候選，無論文來源）
- **想法**：現行 `own()` 為 detrend＋全序列 min-max（`lab.py:44-49`）；一個強尖峰會壓縮其餘所有振幅（halo 的尺度通道，A03：MAD 為 N0 的 1.50 倍）。改以分位裁切（如 1–99%）。
- **F**：F5、F2。**成本**：≈1× encode（渲染改變）。**證據**：○；**風險**：高——振幅絕對值是 ViT4TS 相對 z-normalized MP 的優勢來源（`STAGE4_REPORT.md:58`），裁切可能直接削掉要偵測的尖峰；且屬「改渲染語意」，§0.1 第 4 點的失敗家族。**不建議。**

### 2.3 讀出／融合／訓練側

#### H1　週期 discord／MP 互補專家（固定權重＋週期閘）
- **來源**：Matrix Profile／discord；`stumpy`（BSD-3-Clause）；TSB-AD（Apache-2.0，含 MatrixProfile、Sub-PCA、discord_multiscale 等 baseline）；GDFlex、MERLIN 的多長度 discord。
- **優點**：周期尺度 discord 擅長「準週期訊號中單一周期的形態改變」，與 ViT4TS 在紋理／尖峰上互補（PROTO-12 觀察）。
- **F**：F3（UCR 主要瓶頸）。
- **實作**：每序列在 label-free 週期 m（`lab.period_acf`，`lab.py:186-199`）下算 MP；與視覺分數做**序列內百分位秩加權平均**，權重事前固定；**週期閘**：僅當 ACF(P) ≥ .5 時融合（沿用 Stage 6 W1b 的事前規則，`STAGE6_PLAN_DRAFT.md:104-107`）。零樣本。**超參數：權重（預設 .5，無依據）、m（ACF 峰）、閘門 .5。**
- **成本**：0 encode；MP 為 CPU，O(n²)（長序列需 `stumpi`／分段）。
- **既有證據**：(＋) 完整長度 UCR 82 條 OEWK .483、MP .395、逐序列 Pearson .39、逐序列取佳者 oracle .587（`MAIN_LOG.md:10-12`）；E12b：PCW − MP +.328／+.207，逐序列取 max 的缺口 +.030／+.064（互補**縮小**，沒有補起；`STAGE4_REPORT.md:146`）；UCR top-1：MP／discord 11/17 vs OEWK 10/17（S4_BLINDT）。(−) NUM_knn1_m4 融合：ZFUSE_NUM UCR .420 < 原始 ViT4TS .617（C01、H14 撤回）；WinCLIP 融合 −.370（但那是壞的訊號）；官方 Eva 上 Sub_PCA .4234／discord_multiscale .3662／MP .3496 遠低於 PCW_x30 .6508。
- **風險**：MULTI／尖峰型序列被拖累（MP 在 MULTI 只有 .285–.333）；**週期閘是新的路由**，E21／S4_SELECT 的路由教訓要警惕；融合權重是研究者自由度。**因此只在「量測互補性之後」才決定要不要融合**（§3）。

#### H2　HYDRA 數值專家（先量測，後融合）
- 來源與授權同 R4。以官方碼在 Eva 350／UCR 上直接跑（README 範例 `winsize=30, mode='approx'`，`compress_and_score_multi` → `ensemble_maxpool_windows`）。
- **作用**：(1) 取得一個**文獻中 TSB-AD 排名第一**的非視覺基準（作者自報 40 個方法排第一），放進最終官方表；(2) 量測它與 PCW_x30 的逐序列相關、oracle 缺口；(3) 之後才決定是否與 H1 二選一做融合。
- **F**：F1（它專為重複異常設計）、F3。
- **成本**：0 encode、CPU；README 稱可擴展到超長序列。
- **證據**：無；S6-A1 計畫把它當探針的非視覺基準，結果未知。
- **風險**：我只讀到 README 層級，**預設值未核實**；HYDRA 論文自報的 TSB-AD 排名與我們的官方 harness 設定可能不同（Eva／Tuning 切分、VUS 視窗），不可直接比，須自己重跑。

#### H3　頻率／週期折疊特徵（VETime 渲染、#99 adapter）
- **來源**：VETime 的可逆影像轉換（趨勢／殘差／原始三通道、週期折疊；arXiv 2602.16681）；本專案 #99 的頻率 adapter。
- **證據（負）**：P3 adapter 真實 DEV-A 99 條／59 組 +.006 [−.007,+.019]；週期／頻率候選 29 條 +.006（`STAGE4_REPORT.md:32,66`）；合成 FREQ 增量不外推。RGB 斜率／曲率通道（S4_BLINDV）CI 含 0。
- **結論**：不建議；若要吸收 VETime 的好處，用 H4（外部專家）而非自己重做渲染。

#### H4　VETime 推論專家＋動態融合
- **來源**：Yang et al., *VETime*, NeurIPS 2026，arXiv [2602.16681](https://arxiv.org/abs/2602.16681)；[yyyangcoder/VETime](https://github.com/yyyangcoder/VETime)（LICENSE 檔為 Apache-2.0，API 標 NOASSERTION；權重 HF `yyyang0/VETime-checkpoints`）。
- **優點**：視覺（凍結 MAE-Base）與時序編碼器的 patch 級對齊＋動態權重路由；0.5B 點合成預訓練，零樣本評估 TSB-AD。
- **F**：F3、F5、F6（預訓練涵蓋多領域）。
- **實作**：把 VETime 當**外部黑箱專家**推論，與 PCW_x30 做序列內百分位秩融合（固定 .5）。零樣本（對我們而言）。
- **成本**：0 encode；GPU 推論，量級未測（W0 profiler 才知）。
- **既有證據**：無。S6-A1 列為「可行時加入」的探針。
- **風險**：(1) 論文自報 TSB-AD 零樣本，**我們的 DEV 含 TSB-AD Eva**，評估污染風險不在我們這邊但比較時要明寫；(2) 融合 NUM 的歷史（ZFUSE_NUM、FUSE 在 INCART-S 只有 .5587）顯示固定融合可能稀釋；(3) 是「用別人的系統」，貢獻定位弱——但 Owner 已接受「結合其他論文的優點」。

#### H5　監督式 EGR 欄級 gated 讀出（P1–P4）
- **來源**：本專案 Stage 5（欄級 soft-BCE、gated 專家；VisualAD／MoE／InCTRL 的啟發）。
- **優點**：直接學「外觀型證據」（尖峰、斷裂）→ MULTI 短事件大增。
- **F**：F5；對 F4 是雙面刃。
- **實作**：沿用 `stage5/agents/S5_P4`（EGR-v2）與 P5 的 EGR-RR／EGR-old（**結果未知，STAGE7_BRIEF 已列為讀出層候選**）。需訓練；用現有 cache，0 新 encode。
- **成本**：每折 1–2 分鐘（Stage 6 計畫）；風險在選模而非算力。
- **既有證據**：P1 M4 − PCW_x30 全體 +.048594 [.024048,.072719]、UCR −.173220 [−.276405,−.080760]、NONUCR −.077 [−.155,−.005]、MULTI 短事件 AP +.075307 [.052588,.097010]（F01）；P2 M5b +.045409／UCR −.08451（F02）；P3 DEV-B FAIL（F03）；P4 R4 外部 −.108 HARMFUL（F05）；EGR-v2 單獨：DEV 開發 .797、INCART-S .704（病人等權）但 EGR-v2 − PCW_x30 +.076 [−.008,+.159] 跨 0（次要）；固定 FUSE（EGR-v2 與 PCW_k3 的序列內百分位秩各半）：DEV FUSE − PCW_x30 +.0126 [−.0009,+.0260]，INCART-S FUSE .5587（`S5_P4_REPORT.md:55-62,112`；`STAGE5_LOG.md:47,54`）。
- **風險**：UCR（監督資料 MULTI:UCR = 185:18）與跨域失敗；專家轉換打折（D1 −.07～−.12）；DEV 全曝光，增益是開發增益。**在零樣本組合凍結後，才決定要不要加讀出層；不要在零樣本元件還在選的時候同時引入。**

#### H6　InCTRL 式 q−r 殘差（W2-R）
- **來源**：Zhu & Pang, CVPR 2024，arXiv 2403.06495；[mala-lab/InCTRL](https://github.com/mala-lab/InCTRL)（Apache-2.0）。InCTRLv2：arXiv 2604.04632（預印本）。
- **優點**：多層 patch 殘差＋殘差優於拼接的消融。
- **F**：F1（讓讀出看見「最近參考是誰」）。
- **實作**：見 Stage 6 W2-R（A／B／C／C-shuffle；`STAGE6_PLAN_DRAFT.md:215-233`）。需訓練。
- **證據**：W2-R **結果未知**；條件是 W1 的 r1、r2 都成立才做。
- **風險**：審稿人會視為「InCTRL 搬到折線圖」；C − B 判準是防線。**不進入 Stage 7 的零樣本第一批。**

#### H7　反事實配對訓練（Anlu／CAPS）
- **來源**：Anlu（arXiv [2610.06180](https://arxiv.org/abs/2610.06180)，預印本；TSB-AD-U 350 條 VUS-PR 0.542→0.607，零參考降到 0.499；**程式碼未找到**）；CAPS（NeurIPS 2026，arXiv 2609.33610；[gyf-0623/caps](https://github.com/gyf-0623/caps)，無授權）。
- **優點**：用「同一 query 搭配兩個支持不同正常規則的參考、各自標註」強迫模型真正使用參考；CAPS 用配對的模擬正常—異常學語意，再以 target 參考軌跡重實現。
- **F**：F1、F4（regime 依賴）。
- **實作**：需訓練；Anlu 是 TSFM 數值 backbone＋adapter，**不是視覺 token**；移植＝在 EGR 讀出上以「換參考」的配對訓練。Stage 6 的 C-shuffle 是同精神的更嚴格版。
- **成本**：≈1×（若要新特徵）＋訓練。
- **證據**：無（沒有本專案實作）。S2F 的 token 修正器失敗（C07），失敗原因是回歸目標混有用與有害 context（H05），**不是選擇性監督被否定**。
- **風險**：研究者自由度最大；兩篇同組、概念先例強（不可主張首創）；程式碼不可得。**不建議放進 Stage 7；若 Stage 6 W2 啟動再議。**

#### H8　選擇性一致性（Co-TSFA／Veitch／W2-Q 三項約束）
- **來源**：Co-TSFA（arXiv [2512.11526](https://arxiv.org/abs/2512.11526)；[caisr-hh/Co-TSFA…](https://github.com/caisr-hh/Co-TSFA-Contrastive-Time-Series-Forecasting-with-Anomalies)，MIT；**預測任務**）；Veitch et al. NeurIPS 2021（arXiv 2106.00545）。
- **優點**：對無關擾動不變、對有意義擾動敏感。
- **F**：F2。
- **實作**：Stage 6 W2-Q：nuisance／context／preserve 三項 hinge＋Q3 非特異性 sham 對照，λ 固定 1.0，需 layer 4／8／12 token（≈1× encode）。
- **證據**：計畫已凍結，**依 W1 分流才執行，結果未知**；S2F 失敗不否定選擇性約束。
- **風險**：F2 在真實資料上的重要性本身**尚未檢驗**；若 W1a q1 不成立就不做。**不屬 Stage 7 第一批。**

#### H9　VisualAD／AF-CLIP／AA-CLIP 時間欄 adapter
- **來源**：VisualAD（CVPR 2026，arXiv 2603.07952，`7HHHHH/VisualAD` 無授權）；AF-CLIP（ACM MM 2025）、AA-CLIP（CVPR 2025）——見 S5_LIT §2–3，授權未重查。
- **證據**：VisualAD 式 prototype 讀出（P1 的 M2）：M2 − M1 −.057 [−.083,−.032]，「VisualAD 式原型在時序折線圖上無益」（`STAGE5_LOG.md:7,9`）；AF-CLIP／AA-CLIP 式局部 adapter **未測**（S5_LIT 的第 2、3 順位）；P3 合成監督 adapter 真實轉移 +.006。
- **風險**：點標註不是像素 mask；15 欄粗定位；易學到來源身分。H5 已是同類的有監督讀出，**不重複引入。**

#### H10　Conformal 校準（window-p）
- **來源**：Bates et al., *Testing for outliers with conformal p-values*, Ann. Stat. 2023（arXiv 2104.08279——**編號未開啟核對**）；本地 S4_CALIB。
- **優點**：對操作點（FAR）提供有限樣本保證，不改排序。
- **F**：**不對應 F1–F6**（操作點）；Stage 6 的實用價值終點是固定候選預算召回。
- **實作**：以正常前綴分數建 conformal 分布，window-level p；零樣本。
- **證據**：Conformal macro |FAR−α| = .0178 [.0111,.0265]，但 no-alarm 對照 .0075 且召回 0；召回 α=.01 約 .142、α=.005 約 .012（`STAGE4_REPORT.md:136`；H17「校準成功」已撤回）；TSB-AD `_tr_` 前綴至少 20 條／16 組含異常（G04）。
- **用途**：與排序元件**正交**，可做獨立軌道；**不得用來宣稱排序改善**。

#### H11　分數層 pooled-tail 校準（取代每序列 robust-z）
- **來源**：Stage 3 的 A03：「pooled 尾端校準取代每序列 robust-z 回收 +.155（8/1）」（合成）。
- **F**：F2 的尺度通道。**證據**：僅合成；**真實資料未驗證**。與 VUS-PR 排序無關（VUS 對單調變換不變，序列內校準不影響序列內排序）——**對 Stage 7 的排序主指標無作用，只在操作點與跨序列比較有意義。不建議。**

#### H12　路由／選模（RAMSAD、MetaOD、RR-MoA、E21、P3／P4 router）
- **證據（負）**：E21 `NEGATIVE_DEGENERATE_TAU`（AUROC .463／.590）；S4_SELECT 合成注入選擇器 −.051 [−.082,−.023]；P3 DEV-B FAIL（NONUCR −.051921）；P4 R4 − PCW_x30 INCART-S −.108 [−.201,−.013] HARMFUL（路由器把 23/34 筆送到 PCW_k3，其上 PCW_k3 .389 vs EGR-v2 .670）。RAMSAD／RR-MoA 需歷史標註或訓練，S4_NIPS_A 判定不能修補 E21。
- **結論**：**Stage 7 明確不做路由**；以「不需要路由」為設計方向（見 R1、H1 的先量測原則）。

---

## 3. 相容性矩陣

### 3.1 元件群組

| 群組 | 成員 | 說明 |
|---|---|---|
| G-REF（F1 參考選擇） | R1、R2、R3、R4、R6 | 都在決定「哪些參考視窗／patch 進入近鄰統計」，**功能重疊** |
| G-STAT（近鄰統計） | R8 x30、k3 | 基線已用 x30；R1 的 block 層次與它交互 |
| G-LAYER（末層修改） | T1、T2、T3 | 都改 layer-12 前後的 token 生成，**互斥（只選一個）** |
| G-FEAT（特徵來源） | T4、T5、T7 | 改近鄰距離用的特徵層／骨幹／尺度 |
| G-SCALE（時間尺度） | T6、T7 | 尺度互補，可疊加但要小心重複 |
| G-EXT（外部專家融合） | H1、H2、H4 | 都是「互補專家」，**一次只選一個融合夥伴** |
| G-TRAIN（訓練讀出） | H5、H6、H7、H8、H9 | 吃前面元件的輸出當特徵，**必須在零樣本核心凍結後才做** |
| G-POST（後處理） | H10、H11 | 與排序正交 |

### 3.2 群組間相容性（✓ 可疊加；○ 部分重疊，需分別報；✗ 互斥或不建議；⟳ 順序相依）

| | G-REF | G-STAT | G-LAYER | G-FEAT | G-SCALE | G-EXT | G-TRAIN | G-POST |
|---|---|---|---|---|---|---|---|---|
| **G-REF** | ✗（最多選 1） | ○（R1 與 x30 交互） | ✓ | ✓ | ✓ | ✓ | ⟳ | ✓ |
| **G-STAT** | ○ | — | ✓ | ✓ | ✓ | ✓ | ⟳ | ✓ |
| **G-LAYER** | ✓ | ✓ | ✗（最多選 1） | ⟳（T5 與 G-LAYER 要同骨幹重做） | ✓ | ✓ | ⟳ | ✓ |
| **G-FEAT** | ✓ | ✓ | ⟳ | ○（T4×T7 要固定順序） | ○ | ✓ | ⟳ | ✓ |
| **G-SCALE** | ✓ | ✓ | ✓ | ○ | ○（T6 與 T7 同為尺度融合） | ✓ | ⟳ | ✓ |
| **G-EXT** | ✓ | ✓ | ✓ | ✓ | ✓ | ✗（最多選 1） | ✗（與 H5 都在「補」F3／F5，重疊） | ✓ |
| **G-TRAIN** | ⟳ | ⟳ | ⟳ | ⟳ | ⟳ | ✗ | ○（H5 vs H6 vs H7 同類） | ✓ |
| **G-POST** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ○（H10 與 H11 擇一） |

說明：
1. **同一失效模式的多個元件功能重疊**：F1 有 R1／R2／R3／R4／R6，且基線已有 R8。我們的證據顯示 x30 已吃掉大部分 F1（SP-REF 在 x30 僅 +.0084），**疊加的邊際效益預期遞減**；組合規則應是「F1 側最多一個選擇型元件」。
2. **T1／T2／T3 互斥**：它們改寫同一處（末層／outlier token），疊加後的效果無法歸因，且可能重複削弱 context。
3. **R1 × R8 的交互**：block-min 後的參考單位數遠小於視窗數，x30 的「30%」要改定義為 30% 的**區塊**（事前固定），否則 E22 式「x30 退化成約 2 個近鄰」會重演（`STAGE4_REPORT.md:254`）。
4. **H1／H2／H4 只選一個融合夥伴**；三者都吃同一個「在 F3 補互補性」的空間，且融合權重本身就是自由度。
5. **G-TRAIN 要在零樣本核心凍結之後**：P4 的 R4／EGR-v2 把 PCW_k3／PCW_x30／RAW_k3／RAW_x30 等當專家輸入；前面元件一改，專家分布改變，須重訓；而且 `F06` 顯示「保真」改動在訓練後可能反而有害，**不要同時改兩層**。
6. **T5（骨幹）乘上所有元件**：換骨幹相當於把整個目錄重做；放在最後。
7. **H10 與一切排序元件正交**，但不得拿來解釋排序改善。

### 3.3 已知「功能相同但不是同一個東西」的對照

| 想處理 | 候選 | 為什麼不能疊加 |
|---|---|---|
| 長事件自我解釋 | R1a（擴大排除帶）、R1b（block-min）、R8（x30）、R2（去污）、R6（coreset） | 全部在控制「同一事件的鄰近副本能貢獻幾個近鄰」；疊加會讓 k 實質小於 3 |
| 弱／短事件 | T6（放大）、T7（池化尺度）、H5（監督） | T6 與 T7 對尺度的方向相反（放大 vs 變粗），不可只看一個方向就宣稱尺度互補 |
| 週期形態 | H1（MP）、H2（HYDRA 多解析度）、H4（VETime）、T8（PCW） | 三個外部專家都在補同一個缺口 |
| 末層污染 | T1、T2、T3 | 同處改寫 |

---

## 4. 已經試過且失敗、不建議重做的元件（repo 負結果）

只否定「已測實作」，不否定原論文方法家族（D08 的限定）。

| 元件／想法 | 結果 | 來源 |
|---|---|---|
| 上游 median 記憶（FIXED M0） | OEWK 較佳：RAW_k3 − FIXED_PONLY +0.0825 [0.0518,0.1120] | `S4_BENCH_DEV_TABLE.md:70`；`STAGE4_REPORT.md:132` |
| 左（因果）參照 | raw k3 .763→.608；PCW .678→.337（歸因未隔離） | `STAGE4_REPORT.md:192-194` |
| 獨立前綴參考（PREF） | DEV-B −.021 [−.048,+.005]；P1、P3 預測反向；MULTI 前綴中位 5 窗 | `STAGE4_REPORT.md:250-254` |
| 同家族跨組前綴參照（POP） | MULTI −.0271 [−.0607,−.0029]；UCR PCW −.6607 [−.8041,−.4923] | `S4_POP_REPORT.md:9-10` |
| Σ trimming（T-PCW／IR-PCW） | MULTI T-PCW(q10) − PCW-k3 −.132 [−.167,−.098]；q 越大越差 | `S4_ROBUST_REPORT.md:66,80-85` |
| MuSc 的 LNAMD／RsCIN 時序移植 | 24 臂最佳與 PCW-OEWK-x30 相同（−6.8×10⁻⁷）；對 RAW +.007 [−.013,+.028]，最佳臂事後選取 | `S4_MUSC_REPORT.md:5-7` |
| 視圖干擾白化 NWP | PROTO-12 .827 但非 UCR .568（Yahoo .897→.192） | `STAGE4_REPORT.md:181` |
| 部分白化、雙通道（RAW＋PCW）融合、截斷秩、Σ 插值、光譜分割 | 不單調／整體稀釋 UCR 增益／全部 r 較差／三類清單皆差 | `STAGE4_REPORT.md:183-187` |
| recurrence plot（含 PCW） | RP-PCW-k3 − LP-PCW-k3 −.128 [−.173,−.085] | `STAGE4_REPORT.md:225-235` |
| 依周期縮放視窗、相位對齊位置記憶 | .53、.43–.45，低於 .628（實作混淆：重取樣吃尖峰） | `MAIN_LOG.md:14` |
| CLIP 文字塔（WinCLIP 式）融合 | −0.3700 [−0.4732,−0.2696]；BLINDX CLIP_TEXT −.363 | `S4_WINCLIP_REPORT.md:9`；`MAIN_LOG.md:270` |
| 視窗相似圖＋PPR | MULTI −.384 [−.494,−.269] | `S4_GRAPH_REPORT.md:5` |
| ViT 內部訊號（跨層軌跡曲率、attention entropy、高範數 patch） | −.359／−.334／−.492 | `S4_INTERNAL_REPORT.md` |
| token 空間可預測性（transition surprise） | MULTI 25 組 −.031616 | `S4_TRANS/report.md` |
| 線上記憶 M1–M3 | ON_FULL − ON_K1 +.005 [−.001,+.012]；離線 PCW-x30 − ON_FULL +.105 | `STAGE4_REPORT.md:202-208` |
| 合成注入的每序列選擇 | −.051 [−.082,−.023] | `STAGE4_REPORT.md:217` |
| RR 路由 | `NEGATIVE_DEGENERATE_TAU`；AUROC .463／.590 | `STAGE4_REPORT.md:241-242` |
| P3 adapter（合成監督）真實轉移 | +.006 [−.007,+.019] | `STAGE4_REPORT.md:32,66` |
| 跨序列自監督度量學習 | DEV-B L2 − PCW 非 UCR −.120 | `STAGE4_REPORT.md:80`（S4_LEARN） |
| 視圖排除／影像內插／attention 遮罩修補（Stage 2–3） | D_INTERP −.0054；D_KB −.0584 [−.095,−.027]；增量主要來自 NUM fallback | CLAIMS_LEDGER C02、C04、H13 |
| LBCA／oracle c̃ 修補、S2F token 修正器 | 已撤回為 oracle 輔助；實際預測位移 halo .240、內部 .218 | CLAIMS_LEDGER H07、H05 |
| 數值通道融合（NUM m=4、ZFUSE_NUM） | UCR .420 < .617；H14 撤回 | CLAIMS_LEDGER C01、H14 |
| 保真專家轉換 | 訓練後模型上舊轉換反而 +.031／+.027 | `STAGE5_LOG.md:45` |
| 型態平衡取樣（P2） | M5b − M5 −.020853 [−.034647,−.007221] | `STAGE5_LOG.md:14` |
| VisualAD 式 normal／anomaly prototype（M2） | M2 − M1 −.057 [−.083,−.032] | `STAGE5_LOG.md:7,9` |
| 路由器（P3／P4） | P3 DEV-B FAIL；P4 INCART-S −.108 HARMFUL | `STAGE5_LOG.md:28,50-56` |
| Conformal 當作「校準成功」 | 已撤回（H17）；no-alarm 對照更低、召回 0 | `STAGE4_REPORT.md:136` |

**由此推出的「不要再碰」清單**：任何改變渲染語意的零樣本變體、任何需要在 UCR 與 MULTI 之間切換的 label-free 路由、任何依賴「乾淨前綴／同家族前綴」的參考來源、任何白化變體、任何把外部數值分數與視覺分數**未經先量測就固定融合**的做法。

---

## 5. 建議的第一批（零樣本、低成本、證據最支持）

### 5.1 選取理由（對應失效模式與既有證據，而非直覺）

篩選條件：零樣本、新 encode ≤ ≈2×、不改渲染語意（§0.1-4）、不依賴乾淨前綴（§4）、不需要路由（H12）、可在官方 harness 上驗證（§0.1-3）。

| 順序 | 元件 | F | 為什麼入選（證據） | 為什麼只是「量測」或「探針」 |
|---|---|---|---|---|
| 0 | **基線 B0 = PCW_x30（官方 Eva 350 .6508）＋對照 RAW_x30、PCW_k3、RAW_k3** | — | D05；`S4_BENCH` 已有全 DEV 600 IDs 逐序列表 | 所有元件相對 B0；**同時保留 PCW_k3（UCR 最佳）作為「衝突」的另一端** |
| 1 | **R1 時間去重 kNN（R1a 擴大排除帶、R1b block-min）** | F1（F3／F4） | B01：事件**長度**相關 +.539、事件**數**無關；B02：k3→x30 的增益是近鄰數×聚合；§0.1-2：UCR 要 k3、MULTI 要避免長事件自我解釋，R1 是唯一直接針對「去掉自我解釋、保留 k3 銳利」的零樣本元件 | 預期上限有限（只擋**相鄰**副本；MULTI 中位非重疊窗少）；P5 的 TD-k3 結果我沒讀，**若已有結果應先納入** |
| 2 | **R2 SP-REF（q 事前固定 10%）作為 R1 的對照** | F1 | MULTI k3 +.082（185 組）是 F1 唯一已量到的大增益；用它界定「參考去污」這條路在 x30 上的上限（+.0084） | **與 R1 二選一**，由事前規則決定（§5.3）；不疊加 |
| 3 | **T7 VLM4TS 特徵層多尺度池化（k∈{1,3}）** | F3、F5 | 0 encode；是原論文自帶的元件，我們的 OEWK 沒有消融；與 PCW 不衝突 | 證據空白，屬**便宜的單因子量測** |
| 4 | **H2 HYDRA 數值專家＋H1 週期 MP：先量測互補性** | F1、F3 | 完整長度 UCR 82 條 OEWK .483、MP .395、oracle .587；E12b 互補缺口 +.030／+.064（`MAIN_LOG.md:10-12`；`STAGE4_REPORT.md:146`）是目前**量到的最大 F3 空間**；HYDRA 為 TSB-AD 排名第一的非視覺基準 | **只量測**：逐序列相關、oracle 缺口、與 PCW_x30 的互補度；**達標才**決定是否固定融合（§5.3 門檻），而且只選一個夥伴 |
| 5 | **T1 ClearCLIP 末層修改（單因子探針；須先過 W1a 的 q1 或只在探針素材上）** | F2 | A02（合成）顯示 attention 是 halo 的傳遞路徑；S6-A1 已把 CLEAR-k3 列為探針臂；真實資料上 F2 重要性**未檢驗**，因此只作「機制探針＋DEV 單因子」 | ≈1× encode；**無任何自己資料的正證據**，故不放入「確定要組合」的清單 |
| 6 | **T6 局部時間放大（W=120 加一尺度）** | F5 | MULTI 短事件上監督式讀出 +.136（VUS-PR 或 AP 未確認，AP 為 +.075）顯示該處有空間；S4_NIPS_B 的設計，**repo 內無執行紀錄**；對 F5 唯一零樣本的直接介入 | ≈2× encode；證據空白；與 T7 一起做以免分不清尺度方向 |
| 7 | **H10 Conformal 校準（獨立軌道）** | 操作點 | 與排序正交；已有 S4_CALIB 實作 | 不改排序；只在 Stage 6「固定候選預算」的實用價值與操作點契約下報告 |
| （備選） | **T4 多層 token（8＋12）** | F3、F5 | TiViT 的中間層發現；Stage 6 W2-Q 本來就要 encode layer 4／8／12，可與之共用一次 encode | E8：layer 9 ≈ 12，空間小；需新 encode；只在 40 條 pilot 上測，不進全池 |

**不在第一批但已有伏筆**：H5 EGR 讀出層（P5 收尾後作為「讀出層候選」，STAGE7_BRIEF 已寫）；H4 VETime 推論（W0 profiler 判定可行再說）；T5 骨幹（等 W3-mini）。

### 5.2 建議的組合順序

1. **Step 0：凍結評估契約**。官方 harness（TSB-AD `get_metrics`，whole-series VUS-PR）為最終；mini-lab 只做篩選；固定 B0、固定來源組分割、固定 bootstrap。
2. **Step 1：0-encode 參考側（R1 vs R2）**。重用 cache；在**巢狀折內**比較 R1a、R1b、R2（各 1 個事前超參數）；每折最多選 1 個。
3. **Step 2：0-encode 尺度（T7）與外部量測（H1／H2）**。T7 在 Step 1 的最佳參考側之上單因子加入；H1／H2 只量測互補性，不改核心。
4. **Step 3：需要 encode 的單因子探針（T1、T6）**。**先在 40 條分層 pilot** 與 Stage 6 W1a 探針素材上看機制是否被修好（halo 是否下降；短事件是否改善），再決定是否對全池 encode；一次一個。
5. **Step 4：融合夥伴決定（H1／H2／H4 擇一）**。只有 Step 2 的量測滿足事前門檻才做。
6. **Step 5：讀出層（H5）**。在零樣本核心凍結、且 P5 收尾後，把凍結核心當專家輸入。
7. **Step 6：操作點（H10）**，獨立報告。

**組合規則（供 PREREG_S7 使用的草案）**：在巢狀外折的**訓練部分**以固定順序前向貪婪選擇；每個元件必須在訓練折內相對當前組合帶來事前設定的最小增益（建議 ΔVUS-PR ≥ +.01 且組級 CI 下界 > 0），且任一分層（UCR／MULTI／NONUCR）點估計不低於 −.02；最多 3 個元件進最終堆疊（R1／R2 其一、T7、H 融合夥伴其一）。

### 5.3 每個元件進入「融合／堆疊」的事前門檻（草案）

| 元件 | 進入條件 |
|---|---|
| R1／R2 | 訓練折 MULTI 組級 ΔVUS-PR ≥ +.01（CI 下界 > 0）且 UCR 點估計 ≥ −.02；R1 與 R2 同折比較，只留 1 個 |
| T7 | 全體 ΔVUS-PR ≥ +.01（CI 下界 > 0）；任一分層 ≥ −.02 |
| H1／H2 融合 | 量測：逐序列 oracle 缺口（max(視覺, 外部) − 視覺）≥ .03 且 Pearson < .5；融合後訓練折 ΔVUS-PR ≥ +.01 |
| T1、T6 | 單因子 pilot 上**機制終點**先過（halo 的 17–60／61–120 區下降；短事件 AP 上升），**且**全體 VUS-PR 不低於 −.01，才擴到全池 |

---

## 6. 風險：組合的研究者自由度，以及控制方式

### 6.1 風險

1. **全部資料已曝光**：DEV（TSB-AD-U 870 條含官方 Tuning／Eva＋UCR 250 條）、INCART、MCM、INCART-S 都已解封或曝光；EDB 目前 `LABEL_CONTRACT_BLOCKED`（G10）；目前**沒有乾淨、未曝光、來源互斥的外部確認**（CLAIMS_LEDGER §3 第 4 點）。官方 Eva 350 本身也出現在本研究的開發歷史中（STAGE7_BRIEF §4 要求明寫）。
2. **候選已被多次在 DEV 上挑選**：X=.30 在 DEV-A 選定（規則寫下時已看過部分結果）；q20 為事後最佳；P1–P4 的守衛、primary expert 多次在看過結果後調整（RESP A6）；PROTO-12 有 6 條屬 DEV-B 的 4 組。
3. **組合爆炸**：第一批的 R1（2 變體×2 參數）＋R2（3 個 q）＋T7（k）＋T6（W、融合）＋H1／H2（權重、閘）≈ 20 個以上的可調設定；全部在同一批已曝光資料上，多重比較未校正。
4. **估計量不一致**：lab 與官方 harness 在 MULTI 的 PCW_x30 − RAW_x30 方向不同（§0.1-3）；在 lab 上選出的元件到官方表可能翻向。
5. **分層方向衝突**：UCR 與 MULTI 偏好相反（§0.1-2）；平均數會被 UCR Archive（DEV-A 29＋DEV-B 20＝49 組，全 DEV 295 組）或 MULTI（DEV-A 94＋DEV-B 71 組）其一支配；組等權 macro 又與序列等權不同（官方 Eva 系列等權 .6508 vs 全 DEV 組 macro .6282）。
6. **機制與效能脫鉤**：即使組合提高 VUS-PR，也不代表修好了聲稱處理的失效（G03；R7）；Stage 6 的探針因而是必要的，不是裝飾。
7. **合成偏差**：Stage 2–3 的合成 fixture 曾把方向帶偏（S4 §0.6）；F2 的元件（T1／T2／T3／H8／H11）目前**只有合成證據**。
8. **文獻成功不外推**：S4_NIPS 的結論——所有被核實的方法都依賴 ViT4TS 沒有的前提（監督、獨立正常參考、領域結構）；原論文成功不等於移植會成功（S4_WHY：多數移植非忠實複現）。
9. **授權與可複現**：ClearCLIP／SoftPatch／CAPS／VLM4TS／VisualAD／test-time-registers 無授權檔；Anlu、TRACE 找不到官方碼——只能自行重新實作，須在文件中如實寫「依論文重新實作，非官方複現」。
10. **審稿定位**：元件全無新穎性（G09）；可主張的是「失效模式→元件的有原則對應」＋「受控探針的機制檢驗」＋「在標準基準上的組合實證」，**不能主張任何元件首創**；HYDRA 已把「參考集污染下的階層式修復」做在 TSB-AD 排名第一。

### 6.2 建議的控制方式

| 風險 | 控制 |
|---|---|
| 1、2 曝光與事後挑選 | **事前登記**（`PREREG_S7.md`）：元件清單、每個超參數的**單一預設值**（優先用原論文預設；R1 的 g=2／B=4W、R2 的 q=10%、T7 的 k∈{1,3}、T6 的 W=120、融合權重 .5、週期閘 .5；其餘「敏感度」只報告不選模）、組合規則、主要指標、判準。登記後**不改**，改只能用具名修正案。 |
| 1、3 選模偏差 | **巢狀交叉選模**：外折按來源組切；組合只在外折訓練部分選，再於外折評估；**報告的是「整個選模流程」的外折表現**；組級 bootstrap（STAGE7_BRIEF §3）。內折選擇次數寫入表（候選設定總數 K），並做 Holm／Bonferroni 或 reality-check 式修正；候選設定總數在登記時即固定。 |
| 3 組合爆炸 | 規則：**每個失效模式（F 側）最多選 1 個選擇型元件**（R1／R2 其一）；最終堆疊上限 3 個；每個元件必須有**單因子**消融（對當前組合 ΔVUS-PR）後才可堆疊。 |
| 4 估計量 | **兩段式**：lab 只做篩選；**最終元件選擇與主結果用官方 harness**；兩者不一致者標示並以官方為準；每個數字附評估契約（G03）。 |
| 5 分層衝突 | 分層守衛：UCR／MULTI／NONUCR 各自點估計 ≥ −.02（點估計守衛，非非劣性檢定），並報組級 CI；主要指標為組等權 macro，同時報系列等權。**不得以某一層的增益補另一層的傷害。** |
| 6 機制脫鉤 | 每個入選元件都附 **Stage 6 W1 探針檢驗**（P-REF 式參考介入／W1a halo）；R1 用 P-REF（相鄰 vs 分散槽）看是否真的只擋相鄰副本；T1 用 W1a 的 Δ_Q；T6 用短事件分層。**探針與選模資料分開**，且 Stage 6 的 W1 結果出來之前不用它來選元件。 |
| 7 合成偏差 | F2 元件**不以合成證據入選**；只在真實序列上做單因子 pilot。 |
| 8、9 文獻外推與授權 | 目錄的每個元件標明「是否為忠實複現」；重新實作者須保留實作與原論文差異表；無授權碼只據論文寫。 |
| 1 外部確認 | EDB 標註契約修正並完成血緣欄位後才可作 `TRANSFER_`；**組合結果凍結（程式、超參數、checkpoint hash）並先推送收據後才解封**（沿用 G06 流程）；若找到新的未曝光外部資料（`STAGE4_REPORT.md:§12` 的 European ST-T 需先做血緣 crosswalk；CAP Sleep 為分開報告的 EEG 次要 cohort），另行登記。 |
| 10 定位 | 全文避免「first／novel」；使用「受控介入」「元件對應」「組合實證」；差異表逐一對照 HYDRA、Anlu／CAPS、BoundarySupport、TRACE、VETime、ClearCLIP／SCLIP。 |
| 審查 | 登記定稿前與任何凍結／解封前，由 Claude Sonnet 唯讀審查程式與規格；重要節點由 Owner 帶回外部審查（STAGE7_BRIEF §7）。 |

### 6.3 我對「可期待什麼」的坦白判斷

- 第一批裡**唯一直接指向 UCR／MULTI 衝突的零樣本元件是 R1**；但它的上限受限於 MULTI 的非重疊窗數少、且只擋相鄰副本。若 R1 的增益在巢狀外折上 < +.01，**零樣本路線在 F1／F4 上基本已到頂**，後續增益只能來自 H5 的監督式讀出或外部專家（H2／H4）。
- F2、F4、F6 沒有任何有自己資料支持的零樣本元件；**不要在報告裡宣稱組合「修好了」這三項**，除非 Stage 6 的探針對它成立。
- H5（監督式）是唯一在 DEV 上有大幅增益紀錄的方向，但 UCR 與跨域是它的已知弱點；組合論文應把它放在「讀出層」並如實列出 INCART-S 的 HARMFUL 紀錄。

---

## 附錄 A：官方碼與授權核對表（2026-12-09，GitHub API／LICENSE 原檔）

| 項目 | 位置 | 授權 |
|---|---|---|
| HYDRA | github.com/thedatumorg/HYDRA | Apache-2.0 |
| VLM4TS／ViT4TS | github.com/ZLHe0/VLM4TS | **無授權檔** |
| VETime | github.com/yyyangcoder/VETime | Apache-2.0（LICENSE 檔；API 標 NOASSERTION）；權重 HF `yyyang0/VETime-checkpoints` |
| InCTRL | github.com/mala-lab/InCTRL | Apache-2.0 |
| MuSc | github.com/xrli-U/MuSc | MIT |
| RareCLIP | github.com/hjf02/RareCLIP | 無授權檔 |
| SoftPatch | github.com/TencentYoutuResearch/AnomalyDetection-SoftPatch | 無授權檔 |
| PatchCore | github.com/amazon-science/patchcore-inspection | Apache-2.0 |
| AnomalyDINO | github.com/dammsi/AnomalyDINO | Apache-2.0 |
| BoundarySupport | github.com/jw-chae/boundary_support | Apache-2.0 |
| ClearCLIP | github.com/mc-lan/ClearCLIP | 無授權檔 |
| SCLIP | github.com/wangf3014/SCLIP | MIT |
| NACLIP | github.com/sinahmr/NACLIP | MIT |
| SC-CLIP | github.com/SuleBai/SC-CLIP | MIT |
| Test-time registers | github.com/nickjiang2378/test-time-registers | 無授權檔 |
| DINOv2 | github.com/facebookresearch/dinov2 | Apache-2.0 |
| DINO v1 | github.com/facebookresearch/dino | Apache-2.0（已封存） |
| MAE | github.com/facebookresearch/mae | **CC-BY-NC 4.0**（已封存） |
| stumpy | github.com/stumpy-dev/stumpy | BSD-3-Clause（LICENSE.txt） |
| TSB-AD | github.com/TheDatumOrg/TSB-AD | Apache-2.0 |
| COMET | github.com/JINU6497/COMET | MIT |
| TimeFT | github.com/ME1682/TimeFT | 無授權檔 |
| CAPS | github.com/gyf-0623/caps | 無授權檔 |
| Co-TSFA | github.com/caisr-hh/Co-TSFA-Contrastive-Time-Series-Forecasting-with-Anomalies | MIT |
| VisualAD | github.com/7HHHHH/VisualAD | 無授權檔 |
| STAR | github.com/chy181/STAR | 無授權檔 |
| Anlu、TRACE、DAMP 官方碼 | **未找到／未核實** | — |

## 附錄 B：論文連結（來自 S6_LIT、S5_LIT、本輪核對）

- VLM4TS：arXiv 2506.06836；HYDRA：DOI 10.1145/3802074；GDFlex：DOI 10.1145/3711896.3736977；SoftPatch：arXiv 2403.14233；InCTRL：arXiv 2403.06495（v2：2604.04632）；ClearCLIP：arXiv 2407.12442；SCLIP：arXiv 2312.01597；SC-CLIP：arXiv 2411.15869；Test-time registers：arXiv 2506.08010；Registers：arXiv 2309.16588；TiViT：arXiv 2506.08641；DINOv2：arXiv 2304.07193；PatchCore：arXiv 2106.08265。
- VETime：arXiv 2602.16681；TRACE：arXiv 2612.10987（2026-12-07 提交；AAAI 2027 接受；本輪開啟 arXiv 頁核對）；Anlu：arXiv 2610.06180；CAPS：arXiv 2609.33610；Co-TSFA：arXiv 2512.11526；Veitch：arXiv 2106.00545；VisualAD：arXiv 2603.07952；BoundarySupport：arXiv 2608.23299；COMET：arXiv 2602.01635。
- DAMP 長版：cs.ucr.edu/~eamonn/DAMP_long_version.pdf；MERLIN 長版：cs.ucr.edu/~eamonn/MERLIN_Long_version_for_website.pdf。
- **未開啟核對的連結**（來自記憶或二手）：NACLIP（arXiv 2404.08181）、conformal outlier p-values（arXiv 2104.08279）。

## 附錄 C：本目錄的未決問題（需 Owner 或後續工作回答）

1. P5 的 TD-k3／LBO-k3 免訓練診斷是否真的有數字？（AUDIT M5 稱未接線；我不讀 P5 結果。）若有，R1 的預期要先以它修正，避免重複與選擇性引用。
2. HYDRA 的預設超參數與演算法細節需讀 PACMMOD 全文（PDF 抓取失敗）才能確定 H2／R4 的設定。
3. TSB-AD-U 的官方 Tuning 切分是否可作為「選模折」？STAGE7_BRIEF 說 DEV 含官方 Tuning／Eva；Eva 內的 UCR-linked 序列有 69 條是 raw-SHA alias（`S4_BENCH` 合併到 27 個來源組；`S4_BENCH_DEV_TABLE.md:13`），顯示 Eva 與 UCR Archive 有來源重疊；巢狀切分必須以 `groups_v1.csv` 的來源組為單位，而非序列。
4. 實測 encode 速率（28～185 視窗／秒的差異）需 W0 profiler 才能確定 T1／T6 的全池成本。
