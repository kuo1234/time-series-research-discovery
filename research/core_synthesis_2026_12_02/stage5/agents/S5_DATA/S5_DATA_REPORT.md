# S5_DATA｜可訓練 TSAD 防洩漏資料方案

日期：2026-12-08  
範圍：DEV-A 固定來源組五折、前綴摘要、既有與新增外部候選交叉核對、訓練資料政策、Stage 1–3 合成資料盤點及外部確認取得前置評估。此輪未下載任何外部訊號或標註 payload、未讀標籤陣列、未執行偵測器、未訓練、未做影像編碼。**候選檔名／路徑也可能直接洩漏標籤；本輪 NoBOOM 公開檔案清單即出現此風險，已按洩漏事件隔離，詳見第 9 節。**
判讀標記：【事實】可由專案 manifest／公開一手來源支持；【推論】依防洩漏與統計單位作保守判斷；【假說】後續要取得授權或資料後再驗證。

## 一頁結論

1. 【事實】DEV-A 有 **609 條序列／379 個來源組**。固定 seed `S5_DATA_GROUP_KFOLD|20261208|K5|v1` 產生五折；每個 `group_id` 只在一折，折間組數 **76/76/76/76/75**。每個 fold ID 表示該折為外層 OOF test；其餘四折才可用於該次訓練。
2. 【事實】每條 DEV-A 序列皆合併 `train_end` 前綴長度及單一布林摘要 `prefix_contains_anomaly_label`。前綴標籤只以布林摘要呈現，沒有輸出逐點標籤、異常點數或標籤 hash。609 條中 **96 條**前綴含異常標籤；依序列聚合為 **89 個全陽性組、3 個混合組、287 個全陰性組**（合計 379 組）。混合組表示同源組內至少有一條序列前綴含異常、也至少一條不含。
3. 【事實】長度依 `dev_series_v1.csv` 的訓練前綴欄位核對，最小 **500**、中位數 **2,753**、最大 **250,000** 點。這是訓練區長度，不是保證正常的時段。
4. 【事實】S4 的 13 個候選已重新對照 TSB-AD-U／UCR manifest 與 exposure／專案記錄，並加入 ChronoGraph、NoBOOM、CARE wind、ESA-ADB、OPSSAT-AD、Microsoft Cloud Monitoring、TELCO、PSM、SWaT/WADI 等運維／工業／能源／太空候選。**TSB/UCR 名稱未命中不代表來源互斥**；外部候選也不會因公開或有多個檔案就自動形成許多獨立組。
5. 【結論】目前 **0 個外部來源已證立同時符合：來源互斥、未曾暴露其訊號／標註、有可用授權、具足夠獨立來源組及合適標籤契約**。按本任務「優先至少 40 個獨立組」的規劃，CARE 的 turbine 上限為 36；ChronoGraph 的 708 services 共用一個生產平台且只有 17 個標註事件，不能算 708 個獨立確認組；NoBOOM 的獨立 plant/run 數與資料授權尚未核實。無資料達門檻時維持 `CONFIRM_BLOCKED`，不以 DEV-B、合成資料或已曝光資料替代。
6. 【事實／限制】S4 scout 的 European ST-T 仍是標註型態最貼近的候選，但已被專案做過 metadata scout；它與 UCR 的 `qtdbSel*`、`ltstdbs*` stems 及 TSB-AD-U 的 LTDB family 有待逐記錄 crosswalk。只能稱「有條件候選」，不能宣稱來源互斥或未曾被專案碰過。
7. 【推論】主要監督訓練只可從 DEV-A 外層訓練折取樣，且應先限制到來源與標籤語義可稽核的組；合成／注入與 `mixed_or_unresolved` 群不得當成主要自然異常監督。DEV-B 只能一次性開發驗證；INCART、MCM 及 Stage 4 既有暴露不能變成新確認或反覆選模資料。
8. 【治理規則】檔名中的 `_1st_<index>` 可直接揭露第一個異常起點，屬標籤資訊，不是安全的「ID metadata」。所有 label-blind 流程必須在資料抵達分析環境時先以不透明 keyed-hash ID 改名，並移除路徑／目錄／manifest 中的類別線索；不得先把原始檔名交給模型、分析者或日誌。

## 1. DEV-A 五折 manifest

### 1.1 切分契約

- **統計單位：**Stage 4 `group_id` 代表來源連通群；同組的所有 DEV-A 序列一律放在同一外層折。不可用視窗、通道或序列列數取代來源組數。
- **折定義：**`outer_test_fold = k` 的來源組只在第 k 折作 OOF 評估；訓練只用其餘四折。任何 scaler、早停、超參數、checkpoint、threshold 或 feature-selection 均不得讀第 k 折資料或標籤。
- **固定規則：**依 seed key 的 SHA-256 對 `group_family` 排序，再在每個來源族群內依 SHA-256 對 `group_id` 排序；跨來源族群用累積 offset 輪替分配至 fold 1–5。這使 group 數平衡，不保證序列數或類別比例平衡。
- **可重播輸出：**`build_dev_a_kfold.py` 只讀 Stage 4 的 split／series manifest 與已彙總的前綴摘要，不讀原始標籤。輸出 manifest 包含序列來源 hash、來源家族、外層 test fold、prefix 長度與 prefix anomaly 布林值。

### 1.2 前綴標籤摘要及用途

`train_prefix_length` 對應 Stage 4 `train_end`；`prefix_contains_anomaly_label=1` 表示該序列 `[:train_end]` 範圍內至少有一個異常標籤點。這只表達「前綴不保證乾淨」，不輸出位置、事件數或逐點標籤。

| 摘要 | 值 |
|---|---:|
| DEV-A sequences / source groups | 609 / 379 |
| 前綴含異常序列 | 96 / 609 |
| 全陰性前綴來源組 | 287 |
| 全陽性前綴來源組 | 89 |
| 組內混合前綴狀態 | 3 |
| 前綴長度 min / median / max | 500 / 2,753 / 250,000 |

前綴摘要不能作「正常 shot」的逐窗篩選標籤；有正例的前綴也不能整條剔除後聲稱估計原始 cohort。若候選方法需要 normal support，需另有預先指定且可辯護的正常資料契約，不能事後用 held-out 標籤淨化。

### 1.3 外層 fold 組數

| 外層 OOF fold | test 來源組 | test 序列 |
|---:|---:|---:|
| 1 | 76 | 128 |
| 2 | 76 | 127 |
| 3 | 76 | 123 |
| 4 | 76 | 128 |
| 5 | 75 | 103 |

序列數不等是來源組內序列數不同造成；CV 估計須以來源組等權，不可把較多序列的組加權成更多獨立樣本。

## 2. 外部確認候選盤點

完整表在 `external_candidates_crosswalk_v1.csv`。候選交叉核對僅使用現有 Stage 4 manifests、repo 文字記錄、公開 dataset cards／論文／授權頁與檔案清單；沒有下載訊號或標註。除有明確記錄的命中外，以下「未命中」僅代表 v1 manifest 沒有完全相符的家族名／來源 stem，**不等同** raw-value near-duplicate 或原始來源互斥已證明。

### 2.1 新增的運維／工業／能源／太空候選

| 候選 | 公開資訊與獨立單位 | TSB/UCR／歷史接觸 | 判定 |
|---|---|---|---|
| **ChronoGraph**（運維） | 官方 repo 列 708 service nodes、1,529 edges、5 個 service 指標；論文稱六個月生產平台、每 service 8,005 點及 17 個來自事件報告的標註 disruption segments。GitHub 顯示 Apache-2.0，但仍需確認授權是否涵蓋每個 dataset artifact。 | 本版 TSB/UCR manifest 無 ChronoGraph 名稱；本次之前 repo 全文未找到專案引用。本次僅讀公開 metadata，未抓取資料。 | 適合另行評估 graph-aware 運維任務；708 個 service 都共享平台與觀測期間，事件標註稀疏且不完整，不能視為 708 個獨立組，也無法支持 ≥40 個已標註獨立組。 |
| **NoBOOM**（化工） | NeurIPS 2025 官方摘要證實包含 BASF 運轉流程及多個 lab/pilot process；公開摘要沒有足以確認的 process/run 獨立數。資料頁提及 Kaggle，但此輪未驗證資料本體的 license/條款。 | 本版 TSB/UCR manifest 無同名來源；本次之前 repo 全文未找到專案引用。本次只看論文 metadata。 | 標註題目具潛力，但在確認 plant/run 數、對應群組、標註粒度與資料授權前，不下載、不列入確認集；目前不能證明 ≥40 組。 |
| **CARE to Compare**（風能） | Zenodo v6：95 個資料檔分布於 36 台 turbine、3 個 wind farms；45 檔有故障前標註事件、50 檔為正常行為。資料 license API metadata 為 CC BY-SA 4.0；Wind Farm A 部分來源基於 EDP Open Data。 | 未命中同名 TSB/UCR family；TSB 有泛稱 `Power`，但尚無證據證明與 CARE 原始來源相同；UCR PowerDemand stems 也不是來源互斥證明。本次只看公開 metadata。 | turbine-level 最多 36 個組、且 turbine 內多筆檔案不是獨立組，低於本任務偏好的 40；適合將來的能源 auxiliary/外部 replication，不是目前主確認集。 |
| **ESA-ADB**（太空） | ESA 說明為 3 個任務約 31 GB；先前專案 metadata audit 指 benchmark 使用兩個 mission，事件定義含 rare nominal；既有 P0 指出 point anomalies 僅 12 個。license 以論文/record 核實為 CC BY 3.0 IGO。 | TSB/UCR v1 未找到同名來源；但專案先前已閱讀 ESA-ADB 論文、README、Zenodo metadata。無資料下載的記錄仍屬專案 metadata 接觸。 | 來源任務群數小、點異常目標不合、計算規模大且已被專案研究；不列為 fresh confirm。 |
| **OPSSAT-AD**（太空） | Zenodo v2 公開，記載 ESA OPS-SAT telemetry、9 個 channel 與 2,123 個切段；記錄顯示 CC BY 4.0。資料標籤是片段層級，不等同連續序列逐點標籤。 | TSB/UCR v1 未找到同名來源；專案先前 eligibility audit 已做 metadata review。 | 一個衛星任務，不可把 channel/segments 當獨立組；標籤契約與本任務不合，排除連續 TSAD 確認。 |

### 2.2 S4 原有候選與其他基準候選

- **European ST-T：**UCR manifest 可直接看到 `qtdbSel100MLII`、`qtdbSel1005V` 及 `ltstdbs30791*` stems；TSB-AD-U 有 LTDB family。公開資料可證明資料家族相關，尚不能判斷每個 European ST-T record 是否已在 DEV 或曝光來源中；需要 record/patient-level graph 與訊號 duplicate gate。
- **MIT-BIH / LTDB / SVDB：**相應 TSB-AD-U family 已出現，且歷史 exposure ledger 記錄其中多批已評分或讀標註；同家族不同檔案不能恢復 fresh-confirm 身分。
- **CAP Sleep、SHDB-AF、MESA、SHHS、MrOS、Long-Term AF、PTB Diagnostic、Siena、CHB-MIT、TUSZ、Sleep-EDF、PTB-XL：**本版 manifest 未找到同名 family / exact source stem；這不是跨資料庫血緣、重複訊號、受試者重疊或 foundation-model pretraining 未曝光的證明。S4 已做過 metadata scout，且多數標籤粒度、獨立組數、存取或主要 estimand 不合。
- **Microsoft Cloud Monitoring：**早期 source audit 認為它是 conditional candidate；但只有 9 個 upstream domain、資料權利未由資料 license 明確核實，且 Stage 4 的 MCM 已是專案外部評估。不能再作新確認。
- **TELCO：**已納入既有 PPM/Stage 4 工作並解封標註；12 KPI 同屬一個 operator，排除。
- **PSM：**既有 repo 有多次文獻／metadata 提及，raw data 是否曾被其它工作區接觸未能證明；机器/來源 mapping 與獨立組數未核，排除在本輪未曝光宣稱之外。若另立研究，先做 owner/project-wide artifact/history audit，不能從「TSB/UCR 未命中」推定乾淨。
- **SWaT/WADI：**TSB-AD-U 有 SWaT family；既有專案已有 SWaT 樣本／標籤探索，且取得受限；排除。

### 2.3 判決與下一個資料 gate

【事實】沒有候選已證立同時具有來源互斥、資料授權、未曾接觸訊號/標籤、足夠獨立來源組及符合目前評估任務的標註。`40` 是本輪尋找外部資料的優先規劃值，不是普遍功效定理；S4 的 61 組是舊 morphology confirm 的粗略規模參考，也不是 Stage 5 一律通用門檻。

【推論】先將 **NoBOOM** 與 **ChronoGraph** 保留為運維/工業「metadata-only 候選」，**CARE v6** 保留為能源 secondary/auxiliary 候選；三者都不得直接解封標籤或跑分。下一步要先完成：

1. Owner/project-wide 使用記錄與 artifact/cache 檢索，區分「論文/metadata 曾讀」與「原始訊號/標註曾讀」。
2. 核實資料特有 license/DUA 覆蓋範圍；軟體 repository license 不自動等於資料 license。
3. 建立 source graph：以 plant / turbine / platform incident lineage / subject 作組；duplicate 和 derived-record crosswalk 在看分數與標籤前完成。
4. 由保管人隔離 annotation；先以 signal-only metadata 做 hash、長度、缺值、通道、重採樣與來源重疊檢查。任何未解來源組標 `unresolved`，不算入可用 n。
5. 事前固定主要估計量、標籤契約、VUS-PR/AUC-PR 實作、normal-prefix operation point、group bootstrap 與 go/no-go 門檻；模型/程式/權重凍結後才能由獨立評估流程解封。
6. 若來源組或標註不合格，停止外部 confirm，不用多通道、視窗、檔案或多個服務節點湊 n。

## 3. 輔助訓練與禁用清單

細則見 `auxiliary_training_policy_v1.csv`。目前 Stage 5 brief 規定「任何訓練、超參數選擇、早停只能用 DEV-A」，因此本報告**沒有批准任何 DEV-A 以外的外部資料作訓練**。

### 可用（有條件）

- **DEV-A 外層訓練折**：唯一目前可用的主要訓練集合。只用外層訓練組；同一來源組不得出現在 training 與 outer OOF test。具可稽核 natural/operational label provenance 的來源類別可作主要監督候選。
- **DEV-A 中 synthetic/injected 或 mixed/unresolved 群**：不得混進主要自然異常監督。只有在方法 protocol 明確允許、完整來源組仍在訓練折、且作獨立標示的機制/敏感度 ablation 時才可能使用，不可以它決定主方法或提供主要證據。
- **Stage 1–3 合成／半合成 fixture**：只供機制隔離、資料增強消融與健全性檢查；需記錄 generator/seed；不能作主要 efficacy evidence，不能單靠 synthetic supervision 選方法。

### 禁用／不得冒充確認

- **DEV-B**：已曝光，且 4 組 PROTO 已進選模；只准一次開發驗證，不准訓練、早停、反覆 tuning 或 fresh confirmation。
- **INCART、MCM、TELCO 及已解封 Stage 4 評估資料**：歷史結果可以引用，但不能重新命名為新確認、拿來訓練或反覆選模。
- **外部確認候選資料**（CARE、ChronoGraph、NoBOOM 等）：不得拿候選集作訓練或選方法。候選確認前只留 metadata；若正式取得，原始標註須由保管人隔離至 protocol/model/code freeze。
- **Stage 1 reserved CONFIRM**：維持封存；Stage 2 CONF2、Stage 3 CONF3 是已經生成/使用過的研究材料，不是新的獨立證據。
- **Stage 4 held-out fold 的任何 feature/embedding**：即使不讀 label，也不能用於另一個 outer-fold 的 fit、normalization、representation selection 或 early stopping；每個外層 test fold 對該次 fit 必須完全隔離。

## 4. Stage 1–3 合成資料與 S4 已知不符型態

### 4.1 Fixture inventory

| 階段 | base / generator | 主要可控異常 |
|---|---|---|
| Stage 1 `i94_fixture.py` | AR2、SEAS、RWS | rectangle spike、Hann bump、暫時 level shift、variance/noise injection；弱/強事件與 SAME/NEAR/FAR 位置關係。 |
| Stage 2 `s2_fixture_v2.py` | ARMA21_T、DUALDRIFT、SMOOTH_SV | 繼承 spike/shift 核心，scope 加 bump、variance change、局部 frequency change；部分條件有多事件距離控制。 |
| Stage 3 `fixture_v3.py` | Seagate label-free spans + UCR train-prefix bases 的 semi-synthetic；另有 UCR held-out anomaly crops | spike/shift/bump/variance/frequency；contextual phase replacement（CTXPHASE96）與局部 flattening（CTXFLAT64）。 |

完整 generators/types 列於 `synthetic_generator_inventory_v1.csv`。Stage 3 的 Seagate base 依數值形態做 label-free 抽段，不能把它等同 annotation-confirmed normal。

### 4.2 與 Stage 4 真實／benchmark 結果的已知落差

- 【事實】合成設計早期集中在尖峰、短弱事件、level/variance change 與 attention halo；S4 確認這些合成結果不能代表真實方法效能。Stage 2 CONF2 的白化方向與 DEV-A UCR-linked 相反，S4 報告已指出差異亦可能與取樣率、事件長度、參考數、標註契約及選樣混雜，不能因果歸因於異常型態。
- 【事實】S4 DEV-A UCR-linked 有單一形態異常分層，PCW 效果明顯正向（報告 Δ 約 +.226）；多事件層則明顯負向（約 −.085）。非 UCR 層約持平；外部 INCART/MCM 的主假說未通過。
- 【事實】S4_WHY 對多事件組發現事件中位長度與 `PCW-x30 − PCW-k3` 的關聯約 rho=.54，但事件數關聯很弱；這是關聯證據，不是「某合成事件長度導致真實增益」的證明。
- 【推論】固定位置、固定 base、注入式 spike/shift 的 toy fixture，沒有覆蓋真實來源的周期形態變化、多來源標註語義、設備/工況 regime 變化、長異常污染自參照以及來源間依賴。S4 實證的反向效應正是禁止 synthetic-only 選法的理由。
- 【限制】S4 所稱 `UCR-linked` 不是可泛稱「自然真實異常」：provenance 表將部分 UCR/TSB 來源標為 mixed/unresolved；訓練報告須逐來源類別呈現，不能把各 synthetic family 或所有 benchmark label 當等價監督。

## 5. Label-blind 取得與 annotation 封存流程

1. **先 freeze protocol**：凍結 estimand、group identity、primary/secondary strata、固定 channel、sampling/resampling、normal calibration 規則、VUS-PR（說明官方 TSB 或 lab contract）、AUC-PR、operation point、group bootstrap、排除條件與 go/no-go 門檻。
2. **先核授權與來源**：保留官方 dataset version/DOI/commit、資料 license/DUA、file list、record/person/device crosswalk；不可由 README 的 software license 推斷 data license。
3. **標註與數值分管**：annotation custodian 下載並唯讀封存標籤，記錄原檔 hash；分析端在凍結前只收 numeric series、timestamps、channel IDs 及不含標籤的 record metadata。
4. **signal-only gate**：對來源版本、exact/near duplicate、衍生片段、長度、缺值、finite/constant、timestamp/cadence、固定通道與 group lineage 作 label-free 檢查；任何 unresolved 節點不算獨立組。
5. **凍結訓練/確認邊界**：DEV-A 的 group-fold manifest 與確認來源 manifest hash 一起封存；任何外層 OOF test group 不得進訓練或調參。外部 confirmation 完全不作訓練/選模資料。
6. **解封前雙重檢查**：固定模型權重、程式、renderer、scorer、評估腳本、指標、seed、正負操作點與報告模板；custodian 確認來源、授權與 labels file hash 後才解封。解封後結果只作一次 confirm，不再依它改方法。
7. **若 no-go**：缺少 ≥40 個可信獨立組（或另行事前核定的合理 n）、權利不明、標籤不匹配、來源 unresolved 任一情形，都回報 `CONFIRM_BLOCKED`；不得用下載更多公開標註來試分數。

## 6. 再現資訊與來源

### 本地 manifests / reports（只讀來源）

- `research/core_synthesis_2026_12_02/stage4/data_manifests/dev_split_v1.csv`
- `research/core_synthesis_2026_12_02/stage4/data_manifests/groups_v1.csv`
- `research/core_synthesis_2026_12_02/stage4/data_manifests/dev_series_v1.csv`
- `research/core_synthesis_2026_12_02/stage4/data_manifests/exposure_registry_v1.csv`
- `research/core_synthesis_2026_12_02/stage4/data_manifests/provenance_v1.csv`
- `research/core_synthesis_2026_12_02/stage4/agents/S4_DATA/S4_DATA_SCOUT.md` 與 `scout_candidates.csv`
- `research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md`、`stage4/agents/S4_WHY/S4_WHY_REPORT.md`
- Stage 1 `research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/i94_fixture.py`
- Stage 2 `research/core_synthesis_2026_12_02/stage2/agents/S2H_confirm/s2_fixture_v2.py`
- Stage 3 `research/core_synthesis_2026_12_02/stage3/agents/S3_DATA/fixture_v3.py`、`S3_DATA_REPORT.md`
- prior source reviews `research/ecause_2026_11_14/audits/SOURCE_ELIGIBILITY.md`、`research/next_round_2026_11_13/reviews/HOLDOUT_AUDIT.md`、`research/vlm4ts_o1_temporal_scale/ppm/confirm_p0/P0_EXTERNAL_CONFIRM.md`

### 公開候選主要來源

- ChronoGraph: [official repo](https://github.com/bit-ml/ChronoGraph), [paper v3](https://arxiv.org/html/2509.04449v3)
- NoBOOM: [NeurIPS 2025 paper page](https://papers.neurips.cc/paper_files/paper/2025/hash/96f8c5e879c339dae55e6c2188b02a33-Abstract-Datasets_and_Benchmarks_Track.html), [project data page](https://tulaut.github.io/ds_NoBoom)
- CARE: [Zenodo v6](https://zenodo.org/records/14006163/latest), [paper](https://arxiv.org/html/2404.10320v2)
- OPSSAT-AD: [Zenodo v2](https://zenodo.org/records/15108715), [paper](https://arxiv.org/abs/2407.04730)
- ESA-ADB: [ESA release note](https://esoc.esa.int/esa-releases-building-block-open-database-satellite-anomalies), [paper](https://arxiv.org/abs/2406.17826), [Zenodo record](https://doi.org/10.5281/zenodo.12528696)
- TSB-UAD family description used only as a cross-check: [dataset list](https://tsb-uad.readthedocs.io/en/latest/evaluation/datasets.html). Project split/exposure decisions use pinned local Stage 4 manifests, not the current web page.
- UCR archive landing page: [UCR TS anomaly data](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/)

## 7. 交付檔案

- `dev_a_kfold_manifest_v1.csv`：609 序列的 OOF fold、來源與 prefix 摘要。
- `dev_a_kfold_groups_v1.csv`：379 個來源組的固定 fold。
- `dev_a_fold_counts_v1.csv`：fold 組數與序列數。
- `dev_a_prefix_summary_v1.csv`：去除逐點標籤後的 series-level prefix 摘要。
- `build_dev_a_kfold.py`：hash-order / family-offset round-robin 重播程式。
- `external_candidates_crosswalk_v1.csv`：S4 13 候選與擴充來源的 TSB/UCR、曝光、授權、獨立組、標籤與判決。
- `auxiliary_training_policy_v1.csv`：可用、有條件與禁止訓練來源規則。
- `synthetic_generator_inventory_v1.csv`：Stage 1–3 生成器與異常形態 inventory。

## 8. DEV-C 內部保留候選曝光稽核與 TSB-AD-M metadata gate

### 8.1 判讀與資料保護

本節只盤點 DEV-B 的來源身分、連通組、Stage 4 產物身分、exposure registry 及 Stage 1–3 歷史來源 metadata；**不讀 DEV-B 的 `Label` 欄／標註陣列，也不計算或查看候選指標值**。最終重播腳本僅取 `dev_series_v1.csv` 的 `id`、`T`、`train_end`、`eva_member`、`tuning_member` 等 label-free 欄位；不使用 event count、event range 或其他標籤衍生統計。輸出不含 raw `series_id`；保留 Stage 4 預先建立的 opaque `group_id` 及組級 metadata。

### 8.2 Stage 4 與歷史曝光聯集

按 `group_id` 整組去重；同一連通組的 UCR／TSB 成員不可拆開保留。

| 證據 | 直接匹配 | 連通組展開後 | 判讀 |
|---|---:|---:|---|
| Exposure registry 精確身分 | 266 個 DEV-B 序列中的匹配列 | 167 組／408 組內序列 | 已登記是 exposure 下限；未登記不表示未接觸。 |
| S4_MAIN／S4_LEARN E13 | 113 序列 | 50 組／235 序列 | E13 名單及逐序列結果均列為已曝光。 |
| S4_MAIN E21 | 234 序列 | 169 組／354 序列 | E21 名單／比較列為已曝光；包含 4 個 PROTO 選模組。 |
| S4_MAIN PROTO-12 相關結果 | 6 序列 | 4 組／123 組內序列 | 已進入前期方法／比較，不是乾淨保留組。 |
| S4_BENCH parity metrics 產物 | 5 個直接匹配序列 | 2 組／9 組內序列 | 這些產物有指標計算，作為已曝光處理。 |
| Stage 3 annotation-derived UCR source identity | 16 個 DEV-B 成員身分 | 11 組／156 組內序列 | 僅以 `source_file` 身分匹配；不讀取該 manifest 的 range 欄位。 |

以上身分／結果證據合併後，**240/266 組、481/511 序列**列為硬性已曝光；registry 精確匹配 266 個 DEV-B 身分／167 組，連通組展開後為 408 序列。沒有 registry-only 的 ambiguous 組可據以宣稱乾淨。其餘直接未匹配組為 **26 組／30 序列**：22 個 YAHOO 組（23 序列）、3 個 WSD 組及 1 個 UCR-linked-source 跨來源組（4 序列）。逐組 metadata、證據路徑、長度與 train-prefix 長度見 `dev_c_group_exposure_audit_v1.csv` 與 `dev_c_candidate_manifest_v1.csv`。

R1–R6／Stage 1–3 歷史回顧與 S4_DATA provenance 顯示，Yahoo、UCR 及多個 TSB 家族曾被使用；其中 Yahoo A1–A4 與 TSB curated Yahoo 成員沒有已核實的逐檔 crosswalk。WSD 也有同家族的 registry exposure，而 registry 並非完整未曝光證明。因此 26 個直接未匹配組都只能標為 **lineage/exposure unresolved**，不能稱為 clean holdout。

### 8.3 輸出事故及隔離處置

稽核期間曾有一次暫存診斷輸出顯示上述 26 個殘餘組的原始 series identifiers；其中部分 benchmark 檔名含有 anomaly 起點索引。另有一次失敗的 metadata pass 曾將 `dev_series_v1.csv` 整列 materialize 到程序記憶體；event-derived 欄位未被選取、查看、輸出或用於計算。**沒有讀取候選 `Label` 欄／標註陣列，沒有計算候選指標，也沒有用這些索引或 event-derived 欄作評分或選模；但 identifier rendering 已足以觸發隔離。**因此 26 組已全部標記 `QUARANTINED_AFTER_RAW_ID_RENDERING`，不再作 DEV-C 候選或 clean set。最終交付不含 raw `series_id` 或成員 hash，只保留既有 group ID 與組級 metadata。

另，S4_BENCH 報告記錄 UCR-250／TSB-Eva-350 的 label-free `dev_core` scoring cohort；當時有 79 個 full-profile score artifacts（19 UCR、60 TSB-Eva），沒有計算 metrics，但本機沒有該 79 個 artifact 的完整身分清單。這不是標註曝光證據，也沒有證據顯示 scores 被用來改變選模；然而不能排除 score-only 影響。UCR-linked-source 殘餘組因此另標記為 score-scope unresolved。Stage 4 其他新增 agent 的 selection/result manifests 經 identity-only 核對為 DEV-A；S4_BENCH parity metrics 的 DEV-B 命中已計入上表。

### 8.4 TSB-AD-M metadata-only 評估

只核對官方 pinned commit 的 `TSB-AD-M-Eva.csv` 與 `TSB-AD-M-Tuning.csv` filename metadata，沒有下載 ZIP、訊號或標註。名單為 **180 Eval、20 Tuning、17 個 family key**；Eval 檔名中的 `_tr_` 欄位提供訓練前綴長度，但不提供可核實的每檔 channel shape 或完整序列長度。

17 個 family 中，**11 個與 Stage 4 DEV manifest 有相同 family key**，合計 151 個 Eval 檔；另 PSM 與 SWaT 的 3 個 Eval 檔有既有專案 metadata／資料接觸，排除於 fresh-family 候選。其餘 4 個 family（GHL、Genesis、CreditCard、GECCO）合計僅 **26 個 Eval 檔**。即使不切來源組且樂觀地把每檔當不同組，26 仍低於 40；實際獨立 source-group 數、跨資料集血緣、單通道可用性及個別資料授權均未建立。因此 TSB-AD-M **不能補足本輪 confirmation 門檻**。Family 級 Eval/Tuning 數與 train-prefix 長度摘要見 `tsbadm_family_metadata_audit_v1.csv`。

若未來另立協定且先通過授權／source-graph gate，單通道契約可預先固定為：在官方 schema 可辨認的數值 measurement 欄中，每檔只取儲存順序第 0 個 channel；只按 schema 排除 Label/time metadata 欄，不依標籤、分數、變異或效果選 channel。schema 不明或缺少固定 channel 時整檔排除。此契約只定義一個 univariate estimand，不解決 family overlap、獨立組數不足或授權缺口。

TSB-AD 官方 README 指向逐資料集授權資訊，並說明 Apache 2.0 涵蓋 preprocessing/curation code；不能據此推定整個 TSB-AD-M 訊號資料具有單一授權。此輪沒有完成來源資料 license/DUA 審查。

### 8.6 檔名本身是標籤通道；舊輸出隔離

`_1st_<index>` 編碼第一個異常起點，因此即使沒有開啟 `Label` 欄，**檔名本身已洩漏標籤／事件位置**。同一規則適用於任何在目錄名稱、檔名、表格索引或排序中暴露 normal/anomalous、train/test、fault 類別或事件位置的來源；不得將其視為可供 label-blind 分析者使用的一般識別 metadata。

既有 `dev_a_kfold_manifest_v1.csv`、`dev_a_prefix_summary_v1.csv` 是歷史 label-informed 輸出：其中 488/609 列的 `series_id` 檔名含有 `_1st_` 標記，且 manifest 另有 `prefix_contains_anomaly_label` 布林欄。它們只可保留作既有 DEV-A audit trail，**不得作為 label-blind 模型輸入、確認集 manifest 或新資料治理範本**。本次沒有改寫／刪除這些歷史輸出；後續若要發布不含標籤線索的 DEV-A 交付，應另產生不含 raw series ID 及前綴標籤欄的安全版本。

外部清單本身也可能洩漏：本次查閱 NoBOOM 公開 Kaggle 檔案清單 metadata 時，看到部分路徑以資料分割及 normal/anomalous 狀態命名。**僅取得公開 metadata/listing；沒有下載訊號或標註檔、沒有開啟標籤欄／標註陣列，也沒有把原始路徑寫入本地交付。**由於路徑已將標籤語義暴露給本次審查，NoBOOM 對本次審查者標為 `NO-GO / QUARANTINED`，不再作本輪外部確認候選；不能靠事後改名消除已發生的資訊暴露。

後續凡取得候選訊號，必須先由資料保管流程接收並在 ingress 階段即時以 **HMAC-SHA-256（保管人持有的獨立 secret）**產生 opaque ID；原檔名、上游 ID 對照及任何 labels 留在加密隔離區，secret／對照表不得進入 repo、日誌或分析環境。重新輸出的訊號只以 opaque ID 命名；移除含狀態的父目錄、附檔名註記及資料列順序線索。label steward 只可在 protocol/model/code 與 signal manifest 凍結後提供 sealed labels 或執行評估；公開 analyst manifest 不含標籤、原始檔名或可逆映射。

## 9. 外部確認資料取得前置評估（metadata / 文件 / file-list only）

### 9.1 European ST-T：最優先，但目前僅 CONDITIONAL

公開文件給出的基線是 EDB **90 records／79 subjects**；每 record 為雙訊號、250 Hz、2 小時。PhysioNet 公開 QT Database Table 2 的 European ST-T 部分提供 **33 個逐記錄直接來源關係**；完整 ID 對照列於 `edb_qtdb_record_crosswalk_v1.csv`。QTDB 中相應條目是 EDB recording 的 excerpt，不是新的受試者。

LTSTDB 公開文件稱其中 **10 records** 來自 Pisa 為 EDB 收集的同一批長時訊號；目前文件明確給出的一個逐記錄對照是 EDB `e0113` ↔ LTSTDB `s20021`。TSB-AD-U pinned metadata 中 LTDB family 為 **8 Eva + 1 Tuning**；UCR manifest 可見 `qtdbSel*`、`ltstdbs*` 系列 stem。上述是已確認的 lineage edges／family hits，並非完整逐檔 crosswalk。除已明示的一條 LTSTDB edge 外，其餘 LTSTDB↔EDB、UCR↔QTDB/LTSTDB、TSB-LTDB↔LTSTDB/EDB 的逐記錄關係，以及同一受試者重複紀錄的完整跨庫閉包，仍未解。

因此，EDB 的 79 位是原始總人數，**排除所有已知／可能 lineage 後剩餘的實際獨立受試者數目前無法可靠計算；目前可「核准為 lineage-clean」的人數是 0（代表尚無人被證明乾淨，不代表實際剩餘必為零）**。完整 crosswalk 與 subject graph 未通過前不可下載標註、宣稱新確認或 GO。

資料 schema 已足以在完全不讀 ST/T annotation 下預先固定 univariate contract：每 record 只用 header 中儲存順序第 0 個 ECG channel；時間範圍固定為該 record 全部 2 小時，不依標籤截窗、選 lead 或挑片段。若 protocol 要使用 train/eval 子區間，必須另行預註冊固定 sample-index 邊界，且不能以事件位置或表現調整。PhysioNet 所列 ODC-By 1.0 是 database license，ODC-By 本身明示不必然涵蓋 individual contents／隱私權；取得前仍須做適用範圍與臨床 header/comment 權利審查。

### 9.2 排序候選及 GO／CONDITIONAL／NO-GO

| 排序 | 候選 | 獨立單位／標註契約／授權（metadata） | 判決與理由 |
|---:|---|---|---|
| 1 | European ST-T | 90 records／79 subjects；雙通道、250 Hz、2 h；expert ST/T event annotations；PhysioNet ODC-By 1.0。33 QTDB record-level reuse、10 LTSTDB same-collection records、TSB LTDB 9 files 及 UCR stems 尚未完成 lineage closure。 | **CONDITIONAL（最優先繼續 metadata crosswalk）**。目前 0 位 subject 已證明 lineage-clean，不能稱 GO；固定單通道與全 record 時間範圍可先寫入 protocol。 |
| 2 | NoBOOM v3 | Kaggle metadata 顯示約 8.0 GB、CC BY 4.0；論文描述 BASF industrial process 與多個 pilot/lab processes，但可獨立 plant/run 數及完整 label contract 尚不能由公開 summary 確認。 | **NO-GO / QUARANTINED（本次審查）**。公開檔案路徑本身暴露 normal/anomalous 及 train/test 語義；此外 independent plant/run 數及單通道 schema 未建立。不可由本次已見清單的分析者繼續作 blind confirmation。 |
| 3 | SHAD（2026） | Repo README 述 215 組、171 維、約 18 h/run、1 min 取樣；83 nominal／132 anomalous；公開 AGPL-3.0-only。類別目錄、CSV label 欄、XML event annotations 均在同一公開資料樹。 | **NO-GO（目前 confirmation estimand）**。215 是同一 Scality RING platform/common topology 的 experiments，不是 215 個已證立的獨立設備來源；獨立 deployment 數未建立。論文已用 TSB-AD detectors/hyperparameters 做過 baseline，系列目錄直接帶類別線索。可供文獻對照，不作新外部確認。 |
| 4 | CARE to Compare v6 | Zenodo v6：95 files、36 turbines、3 farms；45 anomaly-leading files、50 normal files；CC BY-SA 4.0。Farm A 來源包含 EDP public data。 | **NO-GO（40 組門檻／目標不符）**。獨立 turbine 數上限 36、farm cluster 僅 3，低於至少 40 的規劃；fault-leading/status labels 也不是目前目標 morphology estimand。 |
| 5 | Continuous distillation mini-plant（2025） | Zenodo：28 experiments、630 h、3 process scenarios、單一 mini-plant；CC BY 4.0；metadata 描述每 experiment 有 anomaly 資訊。 | **NO-GO（本輪 ≥40 組門檻）**。即使樂觀地每 experiment 算獨立組，上限 28；單一 plant，且每 scenario 的 numeric channel schema 尚未檢查。 |
| 6 | EngineAD（2026） | Borealis v2.2：25 commercial vehicles；CC BY-NC 4.0；公開描述的表示為 300-timestep segments、8 PCA components，expert segment labels。 | **NO-GO（本輪確認）**。vehicle 上限 25；segment 不是獨立 vehicle；PCA component 不是跨資料集可預註冊的實體 measurement channel，且授權排除商業用途。 |
| 7 | Industrial screw-driving collection（2025） | Zenodo：>34,000 operation traces、6 scenarios、單一 station；833.33 Hz；torque/angle/gradient/time；scenario archive 提供 labels.csv；CC BY 4.0。 | **NO-GO（任務／獨立單位不符）**。operation 數不是獨立 plant/run；來源只有單一站點及 6 scenarios，標籤更接近操作／品質分類，不是長時連續 TSAD confirmation。 |

候選、條件、證據來源及本機交叉核對狀態亦列於 `external_confirmation_readiness_v1.csv`。檔案列 metadata 的「未命中」一律只表示沒有完成的 exact identity match，不構成來源互斥或未曝光證明。

### 9.3 取得流程及當前 gate

本次 **沒有候選達 GO，故沒有啟動下載或標註取得**。下列流程是未來候選通過 lineage、授權、獨立組數與標籤契約 gate 後才可執行的預置 runbook：

1. **先凍結 eligibility／source graph**：以公開 record ID、schema-only headers、受試者／plant/run ID 建立完整連通圖；對 UCR／TSB 等檔名中的 `_1st_<index>` 只在獨立 custodian 環境中解析來源 ID，原字串不得離開該環境。按 subject／plant／run 去重後確認至少 40 個有效獨立組。
2. **權利及資料範圍 gate**：保存版本、來源 URL、license/DUA、citation、允許轉換／再散布範圍；不把資料庫 license 自動推廣到其中每個 record/content。下載清單只允許 signal payload 及由 custodian whitelist 解析的結構性 header metadata；排除 annotations、label sidecars、含事件語義的 README/config 和探索器快取。
3. **下載時即改名**：signal 以 stream 寫入 opaque HMAC-SHA-256 ID；原檔名、原始目錄、record ID、上游 crosswalk 存在獨立加密保管區。分析區不保存 raw filenames、`_1st_`、normal/anomalous、train/test、fault type 或標籤型資料夾；日誌只記 opaque ID、byte count 和 signal checksum。
4. **通道及時間範圍預註冊**：只按 schema 固定 channel selector（例如 ECG header order 第 0 通道），不按標籤、變異、可視化或效果選通道；時間窗以 sample index／固定時間邊界定義，不按事件位置裁切。signal manifest 凍結後不因標籤分布或 model output 改動。
5. **標註隔離及 manifest freeze**：標註由 label steward 在獨立 vault 接收、驗證並封存；訓練／分析帳號無讀取權限。protocol、模型／程式、opaque signal manifest、source-group assignment、通道與時間窗、checksum 全部簽章凍結後，才由 steward 解封評估或代算一次性結果。任何標籤內容／彙總不得回流至選模。

就 European ST-T 而言，下一步只做 metadata-only lineage closure：完成 90-record 人群群組表、33 QTDB 對照、10 LTSTDB source-record 對照、UCR `qtdbSel*`／`ltstdbs*` stems 及 TSB LTDB 9 檔的 opaque-ID join；在不開 annotation files 的前提下回報刪除重複／血緣群後的受試者數。未完成前不觸發 signal download。

### 9.4 推薦

維持 **`CONFIRM_BLOCKED`**。優先把 European ST-T 的 crosswalk 做完，因它最貼近 morphology/event estimand 且 public metadata 支持固定雙通道中一個 channel 的 blind estimand；但目前沒有任何獨立受試者可核准，不能承諾這個來源單獨達到 40 組。NoBOOM 不由本次審查者續用；CARE、continuous distillation、EngineAD、screw-driving 皆低於獨立組數門檻或 estimand 不符，SHAD 的 experiment 數不等於獨立來源數。若 EDB lineage closure 後仍不足，應找一個**新的、未由本次審查者接觸帶標籤檔名的來源**交給獨立 custodian 做 metadata gate；不能以 file count 補 n。

本輪網路請求只取公開 dataset/documentation/license metadata，未在請求中附帶任何使用者個人資訊；未下載任何訊號或標註 payload。

### 8.5 判決與新增交付

- DEV-B 原始 direct-residual 雖有 26 組，但未有任何一組能證明來源／曝光獨立；且 26 組均因上述輸出事故隔離。**可用 clean DEV-C 組數為 0，未達 40。**
- TSB-AD-M 的最樂觀新 family Eval 檔案上限為 26，且不等於 26 個獨立來源組；不能作補充確認集。
- DEV-C 只能稱為內部保留集候選；不升格為外部確認。`CONFIRM_BLOCKED` 維持。
- Stage 4 檔案只讀；沒有修改、commit 或 push Stage 4。

新增檔案：

- `audit_dev_c_exposure_v1.py`：只輸出身分／metadata 的重播稽核腳本。
- `dev_c_group_exposure_audit_v1.csv`：DEV-B 全 266 組的 exposure、score-scope 與 metadata 稽核表。
- `dev_c_candidate_manifest_v1.csv`：26 組 direct-residual 的組級 metadata 及 quarantine 狀態；不含 raw series IDs。
- `dev_c_exposure_summary_v1.json`：群組聯集摘要。
- `tsbadm_family_metadata_audit_v1.csv`：TSB-AD-M family overlap、Eval/Tuning 數及 metadata gate。

TSB-AD-M metadata 來源固定於 [TSB-AD commit `303dffbfc11612995b17b06633f8c9d0ea0e38e5`](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/File_List/)；只使用 `TSB-AD-M-Eva.csv`、`TSB-AD-M-Tuning.csv` 的 family 與 `_tr_` 長度欄位，忽略檔名後綴的 anomaly-location metadata。
