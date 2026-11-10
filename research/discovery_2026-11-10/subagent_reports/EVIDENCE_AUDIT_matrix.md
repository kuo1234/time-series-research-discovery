# EVIDENCE_AUDIT_matrix — ViT4TS / VLM4TS 專案證據稽核（獨立重審）

> 角色：Evidence Audit Agent。基準：snapshot `repo_head_c317488`（+ `side_branch_ppm_2cfeeb6` / `ram_78a99e9` / `cpd_7c3c8bd`）。
> 本檔所有數字來自我讀過的檔案或我跑過的程式；重算結果在 `EVIDENCE_AUDIT_recompute.csv`，腳本 `evidence_audit_recompute.py`。
> 路徑前綴：`O1/` = `research/vlm4ts_o1_temporal_scale/`；`PP/` = `research/paper/`。
> 讀取狀態縮寫：**READ** = 標籤在該研究執行前已被讀過（探索資料）；**UNREAD@時** = 執行當時未讀（執行後即成 READ）。專案帳本結論：paper-11 的 11 組全是 READ（`PP/EVIDENCE_MAP.md` §3）。**以下任何自行重算都不是獨立確認。**

## 0. 覆蓋範圍偏離（deviations，先讀）

1. **只對下列檔案做了逐序列重算**：`p11sc_per_series_arm.csv`、`p11ma_per_series_arm.csv`、`i65/paper11_c/out/p11_per_series_arm.csv`、`e_expand/results/ex_per_series.csv`、`mm/p3_holdout_run/out/p3_per_series_arm.csv`、`ppm/telco/results/telco_per_series.csv`。其餘研究（G1、E-ENC、E-LAYER、E-HYB、MM-1/2/D/RXF、I65 P0-C、RO-1、M-G0/1、PPM A/PXE、LFAS、AUDIT-1/2、CPD、Stage 2 i38–i48）我讀的是**結果文件與 `evidence_rows_*.csv` 的逐字數字**，沒有重跑；這些列的數字是「引用已提交值」，標 `QUOTED`。
2. **沒有逐行審查任何程式碼**（renderer、evaluator、harmonic aggregation、各 runner）。「程式事實」類的列（D1 off-by-one、preprocess）只依 repo 文件＋已提交勘誤，標 `DOC_ONLY`。
3. **沒有讀**：`THESIS_OUTLINE_AND_POSITIONING.md`、`VIT4TS_REDESIGN_PROPOSAL.md` 全文、`mllm4ts_read_notes.md`、`vlm4ts_landscape_notes.md`、H3/H4/H5/S1/S2 的原始協定全文（只讀 evidence 列）、`appendix/prior_art_positioning.md`、RAM 設計文件、CPD 第 2 章之後。相關列為 `QUOTED`。
4. **文獻查證有限**：只做了 1 次 web 檢索（Wu & Keogh, arXiv 2009.13807 / IEEE TKDE 2021）；僅讀到摘要與搜尋片段，未讀全文，細節（例如「Yahoo 367 條中 316 條可被一行程式解出」）標 `NOT_VERIFIED`。repo 內引用的其他 arXiv（MuSc 2401.16753、MSPE 2405.18240、ITF-TAD 2408.14756 等）**我沒有查證**，一律 `NOT_VERIFIED`。
5. **未用遠端算力**；paper-11 的 token cache 在 kuo 上，我無法驗證其存在或內容（標 `CACHE_UNVERIFIED`）。
6. 我的 bootstrap（B=3000–5000、自訂 seed、benchmark 分層）**不是**封存 CI；與封存值在第 3–4 位小數有差，不構成不一致。
7. 以上所有結論對「未讀檔案」是**暫定（provisional）**。

## 1. 總覽

| 狀態 | 列數 |
|---|---|
| KNOWN | 4 |
| SUPPORTED_WITHIN_SCOPE | 16 |
| CONTRADICTED | 16 |
| INCONCLUSIVE | 17 |
| NOT_IDENTIFIABLE | 4 |
| UNEXPLORED | 11 |
| PRIOR_ART_SUBSUMED | 2 |
| ENGINEERING_ONLY | 2 |
| 合計 | 72 |

（由程式解析 §2 各列的狀態欄統計；多數 CONTRADICTED 是「特定變體/特定說法」被反駁，不是整個方向，見 §4。狀態是我的判斷，不是文件原標籤。）

**一句話：** 專案有一個有範圍的正向結果（OEWK 取代 median-prototype memory），其餘機制主張不是被否證就是不可辨識；而且因為沒有乾淨資料，任何新機制現在都無法被確認。

## 2. Known / Unknown / Contradicted 矩陣（14 個面向）

欄位：ID｜具體主張｜狀態｜證據檔｜逐字數字｜資料讀取狀態｜最強 caveat。

### (1) 時間序列渲染

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 1.1 | 上游 harmonic aggregation 有 `isin(idx+1)` 與 0-based board 的 off-by-one（D1） | KNOWN（程式事實；`DOC_ONLY`） | `PP/EVIDENCE_MAP.md` 列 1–2；`O1/mm/P51_REVIEW_CORRECTIONS.md`；H5 NaN 紀錄 | H5：idx224 無 mask 含 225 → NaN | — | 我沒有自己讀程式；依文件與 H5 NaN 佐證 |
| 1.2 | D1 是 w240 點排序變差的「重要原因」 | CONTRADICTED（對「重要原因」） | `O1/e_align/E_ALIGN_RESULT.md` | 預測偏移 [−12,−3]，實測中位 −2 → `E_ALIGN_STOP_NEGLIGIBLE` | A3 READ | 修正仍有小幅分數層收益（1.3） |
| 1.3 | FIXED 改善 raw 分數 | SUPPORTED_WITHIN_SCOPE | `O1/e_confirm/E_CONFIRM_RESULT.md`；我的重算 `A_paired_eq11` | A4 ΔM1 +0.0210 [0.0110, 0.0313] `REPAIR_CONFIRMED`；paper-11 FIXED−ORIG +0.0235（我重算 +0.023494；Yahoo4 **+0.0635**，NAB5 **−0.0005**，NASA2 +0.0033） | A4 UNREAD@E-CONFIRM（現 READ） | 增益只在 Yahoo；因果 EWMA 告警路徑反而 A4 M2 −0.0199（22/100 為正） |
| 1.4 | 整條序列 detrend+MinMax、`ylim(0,1)`；先前「每窗獨立 min-max」說法錯誤 | KNOWN（`DOC_ONLY`） | `AUDIT_1_RESULT.md` §4 勘誤；`P51_REVIEW_CORRECTIONS.md` | — | — | 後續任何依「每窗縮放」推論的舊文件應視為作廢 |
| 1.5 | 1 px/點的折線讓尖峰與正常脈衝在像素上不可分（H-R） | INCONCLUSIVE | `O1/i65_point_bottleneck/I65_DIAGNOSIS.md` §4–5 | 合成 PULSE2 h=3 w240：CNR 1.29 `RENDER_WEAK`；h=1 `RENDER_COLLAPSED` | 合成 | 反證：A3 像素 CNN AUROC 0.981（AUDIT-2 PH2）；CNR 是 L1 ink 量，不是偵測器表現 |
| 1.6 | 渲染替代（線寬、marker、色彩、散點、多通道疊圖、非均勻時間軸） | UNEXPLORED（真實資料） | I65 C1 僅合成；G2-FC 為單一非均勻軸 | G2-FC `FC_PILOT_STOP` | — | FC 只測了一種幾何，不能代表渲染方向 |
| 1.7 | PAD/FULL/PARTIAL 幾何改變分數 | ENGINEERING_ONLY | `O1/gx_geometry`；evidence O1-25/26 | TS2 median paired diff 8.6922 vs IQR 0.00527712；偵測品質 `NOT_ASSESSED` | 0 標籤 | 只證明「幾何會動分數」，未證明好壞 |

### (2) 解析度／像素密度／視窗脈絡

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 2.1 | w28 比 w240 提升 A3 點排序 | SUPPORTED_WITHIN_SCOPE | `O1/g1/results_confirm/G1_CONFIRM_RESULT.md` | M1 0.0650→0.3101，+0.2451 [0.2229, 0.2656]，77/80 正 | 80 條 A3（pilot20 先前 READ；之後 READ） | 不能歸因於「CLIP 在短窗看得更清楚」，見 2.2 |
| 2.2 | G1 增益來自 CLIP 解析度而非讀出幾何 | NOT_IDENTIFIABLE | `I65_DIAGNOSIS.md` §0.4、Addendum 1 | 理想偵測器 + ORIG 讀出的零容忍 AP 上限 w240 0.058 / w28 0.324；G1 實測 0.065→0.310 | 合成+READ | 只是充分性論證；未排除 CLIP 因素 |
| 2.3 | w28 不傷 NAB（guardrail） | CONTRADICTED | `O1/g1/results_nab/G1_NAB_RESULT.md` | Art ΔM1 −0.0984 [−0.183, −0.031]（0/6 正）；AdEx −0.1633（1/5 正） | NAB READ | n=6、5，描述性 guardrail |
| 2.4 | 論文附錄 w28 F1-max 0.906 可重現 | CONTRADICTED（本專案內） | `O1/results/phase_r`；evidence O1-19 | 我方 w28 pooled 0.6633；精確掃描最高 0.714／0.862（per-series） | READ | 評估規則差異未完全釐清 |
| 2.5 | 固定 240 點上下文、提高每點像素（寬畫布）能取得 w28 的定位增益而不傷 NAB（H-PXD / R5） | UNEXPLORED | `PAPER11_THREE_TRACKS_SYNTHESIS.md` §5 Q-A；`VIT4TS_REDESIGN_PROPOSAL.md` R5 | G-A0 oracle 閘門未跑 | — | 需新 encode；`CONFIRM_BLOCKED` |
| 2.6 | 遠處 pixel-identical patch 的 token 受 context 影響 | SUPPORTED_WITHIN_SCOPE（合成） | `O1/ectx/results/E_CTX_RESULT.md` | Δ_feat 0.0421 [0.0407, 0.0436] = 0.18·Ḡ；C0=0；ΔFAR −0.0010 [−0.0021, +0.0001]（未達 harmful） | 合成 | E2 為 `NEGATIVE_STOP`；真實資料 E-CTX-1 未跑；「解析度–脈絡兩難已證實」不成立 |
| 2.7 | 粗到細（coarse-to-fine）重打分有 label-free 可行選擇器 | INCONCLUSIVE→多數 `NEGATIVE_STOP` | evidence O1-15..18, 20–22 | G2-D0：A3 coverage K=10 0.531 vs random 0.165；P1 gate 從不觸發；S2 `S2_NOT_IDENTIFIABLE_STOP` | A3/NAB 小子集 READ（n≈5–20） | 見 §4 單一變體清單 |

### (3) CLIP encoder 與層

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 3.1 | 預訓練 CLIP 優於原始像素 patch／隨機 ViT | SUPPORTED_WITHIN_SCOPE | `O1/e_enc/E_ENC_RESULT.md`（O1-09） | CLIP−PIX +0.140 [0.042, 0.282]；RVIT≈PIX | Z UNREAD@時（現 READ） | COMP 於 X 上事後選；PIX 是線性/無平移不變性對照（AUDIT-2 同評語） |
| 3.2 | CLIP 管線優於強數值基線（SubPCA） | INCONCLUSIVE | O1-09 | FIXED−SubPCA −0.028 [−0.149, 0.121]；FIXED−SubPCA_S240 +0.012 [−0.104, 0.190] | Z | 「視覺特有優勢」只在 TELCO 有外部支持（見 5.5） |
| 3.3 | 較淺層（B6=resblocks[5]）優於最終層 | CONTRADICTED（B6） | `O1/elayer/resultsB/E_LAYER_B_RESULT.md` | B6−A0 −0.0501 [−0.0889, −0.0124]，11/44 正；Stage A A3 +0.0297 [+0.0017, +0.0511] | SMD 44 條 UNREAD@時；SMD 為 `interpretation_label` proxy＋label-presence 預篩 | 只測 B6、B9 兩層；A0 經 `ln_post` 而 B6/B9 沒有（`CORRECTIONS_Ea_Eb.md`）→ 層與正規化混淆 |
| 3.4 | 「淺層方向」整體被否證 | INCONCLUSIVE | 同上 | B9−A0 −0.0089 [−0.0299, +0.0122]；LMIX −0.0085 | 同上 | 屬 §4「單一變體」風格的關閉：2 層、1 個 proxy 資料族 |
| 3.5 | token 中有事件資訊但無監督 M0 距離只用一部分 | INCONCLUSIVE | `RAM/.../AUDIT_2_RESULT.md` | 序列內 probe AUROC CLIP 0.935 vs PIX 0.623；M0 patch 距離 0.750；封存判定 `F_PIPELINE_SUSPECT`（null 0.615） | A3 READ | PH2：只用局部斜率即 1.000 → `PH2_SLOPE_SHORTCUT_SUFFICIENT`，不能說有超出斜率的資訊 |
| 3.6 | 週期性是 CLIP 勝過 SubPCA 的驅動 | CONTRADICTED | SYN-1（O1-11） | PER_LOW −0.144 [−0.183, −0.108]；PST_PERS +0.162 [0.111, 0.211] | 合成 | 合成僅一種生成設計 |
| 3.7 | 其他 encoder（DINOv2、SigLIP、MAE 型 VisionTS 等） | UNEXPLORED | — | repo 內只有 CLIP ViT-B-16-plus-240、隨機 ViT、像素 | — | 我「沒找到」不等於沒人做過 |

### (4) 時間 token 表示

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 4.1 | 序列內 token 中心化（C）改善距離 | INCONCLUSIVE | `PAPER11_C_RESULT.md`；我的重算 `C_Paper11C_C_minus_OEWK` | P1 +0.0174（我重算 +0.017435）；**NAB5 +0.0875、NASA2 −0.0367、Yahoo4 −0.0430**；S1（C 從未算過的 5 組）−0.0429 [−0.0630, −0.0229] | C 在看過 NAB 後才選 | 只有 NAB 受益；A3 −0.0308。選擇於標籤之後 |
| 4.2 | LW 全維白化 cosine（Wcos）優於 cos | INCONCLUSIVE（`MG_INCONCLUSIVE`） | `MG1_RESULT.md` | NAB +0.0068 [−0.0133, +0.0271]；Wcos−C −0.0738 [−0.1140, −0.0353]；A3 VUS +0.0205 但 M1 −0.0289 | 已讀；LABEL_REUSED | 只測了一種白化（LW、全維）；WcosR64 為事後臂 |
| 4.3 | 白化/PCA-64 作為 token 後處理 | UNEXPLORED（確認層級） | MG1：WcosR64 NAB +0.1218 / A3 −0.0908（post-hoc） | 同左 | 事後 | 不得升格 |
| 4.4 | 其他 token 表示（patch 內時間位置 embedding、跨尺度 token 對齊、row 取樣方式） | UNEXPLORED | AUDIT-1 `TECH_BLOCKED_MECHANISM`（E 中位 208>200） | — | A3 READ | AUDIT-1 的停止是「可辨識性不足」，不是陰性 |

### (5) 記憶建構與正常參考

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 5.1 | OEWK（all-pairs、k=3、排除 \|i−j\|≤3）優於 median-prototype M0：UCR | SUPPORTED_WITHIN_SCOPE | `O1/mm/p3_holdout_run/P3_RESULT.md`；**我重算** `F_P3_contrast` | +0.2901，97.5% CI（我的）[0.2157, 0.3649]，73 好/6 差；UCR M0 0.1924→OEWK 0.4826 | P0 凍結名單；sequence-disjoint within family，來源不可追溯（`ucr_tr_match_rate` 0.00877） | M0 在 UCR 極弱（M0 0.1924 < MP 0.3951） |
| 5.2 | 同上：WSD | INCONCLUSIVE | 同上 | +0.0203，97.5% CI [−0.0322（封存）, +0.0757]，36 好/39 差；AP_med_self 0.6625 > OEWK 0.6464 | 同上 | 不是 harm |
| 5.3 | OEWK 優於 M0：paper-11 | SUPPORTED_WITHIN_SCOPE（探索） | `paper11_ma_p0`；我重算 | FULL−FIXED +0.0681（我 +0.068068，CI [0.0472, 0.0906]）；**NAB5 +0.1085、NASA2 +0.1017、Yahoo4 +0.0007**；9/11 正；留一範圍 [0.0373, 0.0773]；序列加權 +0.0284 | 全 READ | 增益完全來自 NAB／NASA；Yahoo 等於 0（文件有「不是 11/11」但未明寫 Yahoo≈0） |
| 5.4 | OEWK 外部家族：TELCO | SUPPORTED_WITHIN_SCOPE | `ppm/telco/PPM_TELCO_RESULT.md`；我重算 `E_TELCO_contrast` | APk3_ovl−M0 +0.287362，12/12；APk3_ovl−RAW_APk3_ovl +0.204307，11/12；mean VUS：APk3_ovl 0.6211、RAW_APk3_ovl 0.4168、MP 0.2069、DIFF 0.1343、POLY 0.1217 | 一次性讀取（現 READ） | 12 KPI 同源（單一 ISP）、強週期（P=288 於 11/12）；APk3_ovl 是預註冊「比較臂」而非主 estimand |
| 5.5 | 在 TELCO 上視覺 token 帶來超出原始值的資訊 | SUPPORTED_WITHIN_SCOPE | 同上 | +0.204（11/12） | 同上 | 僅 TELCO；在 paper-11 從未做過同協定的 raw 對照（見 §6） |
| 5.6 | OEWK 的增量可拆為 R0（逐窗口 all-pairs、排除 query）與 R2（排除重疊） | PRIOR_ART_SUBSUMED（新穎性） | `PAPER11_MA_P0_RESULT.md` §1；我重算 | R0 +0.0323（我 +0.03225）、R2 +0.0295（我 +0.029458）、R1 +0.0064 NS；R0 留一範圍 [0.0206, 0.0364]；R2 [0.0249, 0.0344] | READ | Matrix Profile exclusion zone、VLM4TS 論文 Table 5 all-pairs；R5=R0+R1+R2 是代數 telescoping，非因果比例 |
| 5.7 | 排除重疊的效果不是 cardinality | SUPPORTED_WITHIN_SCOPE（NAB） | `O1/mm/rxf/RXF_RESULT.md` | F1 +0.0263 [+0.0104, +0.0438]；F2 +0.0013 [−0.0012, +0.0046] | NAB READ | MM-D 的對照被污染（D5 失敗：隨機排除 +0.0133），RXF 是事後重做的對照；UCR S1 +0.0016、WSD +0.0443 → 機制依 family |
| 5.8 | 相位條件化記憶（PH/PCWK/PPM）有增益 | CONTRADICTED（作為通用主張） | `ppm/PPM_A_RESULT.md`、`telco/PPM_TELCO_RESULT.md` | Stage A C1−APk3_ovl：A3 +0.024、A4 +0.025、NABU −0.020 [−0.038, −0.007]；TELCO −0.0164 [−0.0599, 0.0204]，8/4 → `PPM_INCREMENT_NOT_SUPPORTED` | A3/A4/NAB READ；TELCO UNREAD@時 | 只關閉「硬 patch-phase mask」這一變體（見 §4） |
| 5.9 | 相位 score-level 補救（PXE）與 CPD | CONTRADICTED（所測變體） | `PXE_PHASE1_RESULT.md`；`CPD_P0_EVALUATION.md` | PXE−kNN NABU −0.067 [−0.124, −0.014]、SMD −0.047、TELCO −0.052；CPD 漂移情境 ΔAP −0.914（合成） | READ / 合成 | PXE Phase II（精確 patch 層級 null）**未跑**，文件自述屬 post-stop rescue |
| 5.10 | 參考窗口污染過濾（LFAS/RAM-A） | INCONCLUSIVE | `LFAS_1A_RESULT.md` | H-B1 −0.0030 [−0.0070, −0.0003]；CLEAN 序列 S1′ 0.211 > H1 0.200 | 合成 435 | 只測 1 個統計量 S1′、1 種 k1/k3 路由；RAM-A（直接作用於參考窗口）未做 |

### (6) 相似度度量與記憶聚合

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 6.1 | order statistic（k3 vs median）是可推廣機制 | INCONCLUSIVE | MA-P0 R1；我重算 | R1 +0.0064（CI [−0.0147, 0.0300]）；NAB Art +0.152 vs A2 −0.075；Yahoo4 −0.0258；series-weighted −0.0146 | READ | 跨 family 符號不一；UCR 的增益主要來自 median→kNN（+0.1235, +0.1650） |
| 6.2 | 「k 不是關鍵參數，不應改 k」（R3） | CONTRADICTED（對此一般化） | MA-P0 R3 vs P3 S2；我重算 | paper-11 R3 +0.0012（NS）；但 UCR AP_k1_ovl−OEWK **+0.0328（60/10）**、WSD **−0.0457（17/51）** | UCR/WSD 已讀 | 只測過 k∈{1,3}（+median）；沒有 k=2,5,10 或比例 k；沒有 label-free 的 k 規則（P51 R6） |
| 6.3 | 以 patch→window min→跨窗 k 近鄰的聚合形式（其他形式：LOF/密度、分位、Mahalanobis） | UNEXPLORED | — | — | — | 「MEMORY_AGGREGATION_EXTENSION_STOP」是 Reviewer 對成本/動機的決策，不是實驗反證 |
| 6.4 | VUS 的改善 = 偵測更好 | CONTRADICTED（A3/A4，固定 α） | `PP/TRADEOFF_AND_BASELINES.md` §1 | OEWK A3 F1(α=0.01) 0.435→0.412；A4 0.291→0.282；WSD VUS 不確定但 F1 0.395→0.602 | READ | VUS-PR 與 F1 方向不一致；F1-max 需測試標籤選 α（不可部署） |

### (7) 局部／全域脈絡

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 7.1 | 記憶＝序列自身的其他窗口（transductive、自我參考） | KNOWN（設計事實） | PPM/PXE/TELCO、MM | — | — | 所有結果都在此設計下；跨序列「正常庫」從未測試 |
| 7.2 | 跨序列正常記憶庫／少量乾淨正常樣本 | UNEXPLORED | — | — | — | 與原論文零樣本設定不同，屬另一問題設定 |
| 7.3 | 因果（causal）平滑路徑 vs 零相位 | SUPPORTED_WITHIN_SCOPE（描述） | I38/I40 | A3 w240：ORIG+causal 280 hits F1 0.449；FIXED+causal 273 F1 0.435；FIXED+ZP 290 F1 0.464；FIXED+LC 297 F1 0.469 | 12–100 條 READ | ZP 使用未來點；線上情境不適用 |

### (8) L/M/P 多尺度

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 8.1 | 單一尺度不能取代 FULL（11 組等權） | SUPPORTED_WITHIN_SCOPE | `p11sc_per_series_arm.csv`；我重算 `A_paired_eq11` | P−FULL −0.011858 [−0.0223, −0.0012]；L−FULL −0.015134 [−0.0319, 0.0021]；M−FULL −0.018675 [−0.0250, −0.0119]；eq11 平均：FULL 0.5296、P 0.5177、L 0.5144、M 0.5109 | READ | 文件用 Holm-3 把 P 判 NS（p_holm 0.0576）；我的原始 CI 排除 0。**「NS」≠ 等價**（勘誤 E3/E4 已承認） |
| 8.2 | FULL 是跨 family 的折衷，不是最優 | SUPPORTED_WITHIN_SCOPE（我的 oracle） | 我重算 `A_oracle_vision4` | 逐 benchmark 取 FULL/P/L/M 最佳 = 0.5739（比 FULL +0.0443）；逐序列 oracle 0.5920（樂觀偏誤） | READ | oracle 選擇用了標籤；NAB5 的 L−FULL +0.0511（GAIN），Yahoo4 的 P−FULL +0.0502（GAIN）；NASA2 兩者皆負 |
| 8.3 | 事件長度決定最佳尺度（H-DIL） | NOT_IDENTIFIABLE | Scale-P0 §5；我重算 strata 組成 | POINT 282 全 Yahoo（A3 100、A4 100、A2 67、A1 15）；LONG 121 中 116 為 NAB/NASA | READ | 層由 GT 定義且≈來源；A1 內部未重現（LONG n=5） |
| 8.4 | 存在 label-free 尺度路由 | CONTRADICTED（所測兩訊號） | E-HYB A、Scale-P0 §5b′ | κ（max/p99）A3 1.71 < SMD 7.79；L/P 比逐 benchmark ρ 符號不一（A2 +0.37、A3 −0.06、MSL −0.20） | READ | 只測兩種訊號；不等於「不存在任何訊號」 |
| 8.5 | 尺度兩兩組合（LM/LP/MP）、加權融合 | UNEXPLORED | Scale-P0 §8 | `sc_L/sc_M/sc_P` 已存（kuo） | — | Reviewer 因擴大比較家族而不建議；`CACHE_UNVERIFIED` |

### (9) 異常分數

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 9.1 | 結論對指標穩健 | INCONCLUSIVE | 我重算 `A_arm_eq_M1` | eq11 VUS：FULL 0.5296(第1)；M1：L_ONLY 0.3997 > FULL 0.3950 > M_ONLY 0.3850 > P_ONLY 0.3711（P 在 VUS 第 2、M1 第 4） | READ | P−FULL 的 VUS 與 M1 逐 benchmark 只有 A1 異號，但綜合排序變動 |
| 9.2 | 分數融合（max）可補足點異常 | CONTRADICTED（label-free 規則） | `PPM_A_RESULT.md`、E-HYB | A0_M0\|HMAX：A3 +0.376、A4 +0.349、NABDEV −0.072、NABU −0.106、SMD −0.076；只有 dataset-identity router 處處勝 | READ | 融合在 Yahoo 點異常族有巨大正增益（+0.35~0.38），被「不傷 NAB」門檻判不可接受 |
| 9.3 | 閾值／校準（H3 經驗尾部） | NOT_IDENTIFIABLE | O1-22 `H3_DESIGN_STOP` | 無 AUPRC/F1 產出 | — | 設計階段停止 |

### (10) 視窗→點讀出

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 10.1 | 讀出 operator 對理想 patch 偵測器設定上限（模型無關） | SUPPORTED_WITHIN_SCOPE（合成 oracle） | `I65_DIAGNOSIS.md` §5、Addendum | FIXED 融合 w240 零容忍 AP 0.19–0.20、VUS 0.72–0.75；P_ONLY VUS 0.77；DIFFLIKE 0.93；ORIG 0.34–0.57 | 合成 | 與真實 A3 的 0.440（FIXED）之間的差距**未辨識來源** |
| 10.2 | 以 GIR（nearest 上採樣 + min）縮窄響應可提升 VUS | CONTRADICTED（該 operator，oracle 內） | `ro1_gate0/GATE0_RESULT.md` | FUSED_OR FWHM 29.5→8；VUS 0.7528→0.7594（+0.0066 < 0.03 門檻）；零容忍 AP 0.19→0.15 | 合成 | 判定 `RO_PURE_NOT_IDENTIFIABLE`：**只有 1 個 operator**；BIL_MIN（bilinear+min）oracle VUS +0.03~+0.08 為事後臂；L/M 回投未測 |
| 10.3 | 「讀出是 Yahoo 點異常劣勢的主要原因」 | INCONCLUSIVE | I65、GATE0 | 見上 | — | I65 以此建議 RO-1，Gate0 之後只收窄為「易操作 operator 無效」 |

### (11) 短／長／點異常

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 11.1 | 在 Yahoo 點異常上 Chronos 勝所有 ViT 臂（A1–A4） | SUPPORTED_WITHIN_SCOPE | 我重算 `A_arm_bench_VUS` | CHRONOS A1 0.591／A2 0.950／A3 0.881／A4 0.739；最佳 ViT 臂 A1 0.553（PONLY_M0）、A2 0.882（P_ONLY）、A3 0.506、A4 0.358 | READ | Yahoo 被 Wu&Keogh 判為平凡（見 §6） |
| 11.2 | DIFF 勝所有 ViT 臂 | SUPPORTED_WITHIN_SCOPE（A1 邊際） | 同上 | DIFF A1 0.558（vs 0.553，差 0.005）、A3 0.903、A4 0.689；A2 0.656 < ViT | READ | A1 的勝出幅度無意義；A2 為反例 |
| 11.3 | 「視覺擅長長/情境異常，原始值擅長點異常」 | NOT_IDENTIFIABLE | 我重算 strata；`PP/CLAIM_EVIDENCE_GAPS.md` G-d | LONG FULL 0.570 vs DIFF 0.168 / Chronos 0.273；POINT FULL 0.493 vs 0.762 / 0.835 | READ | 層≈來源；反例：NAB_Art 上 **MP 0.720 > FULL 0.680**；A2 FIXED 0.844 > DIFF 0.656；SHORT 層 P_ONLY 0.798 > FULL 0.722 |

### (12) 適應／持續學習／記憶更新

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 12.1 | 線上記憶更新、持續學習、漂移適應 | UNEXPLORED | — | — | — | 全部 ViT4TS 實驗是離線、凍結、transductive |
| 12.2 | 可訓練 adapter／微調 CLIP／學習式度量或融合 | UNEXPLORED | HAI 路線 C `C_RELATION_DATA_OR_NEGATIVES_INVALID`（資料/負例無效，非實驗反證） | — | — | repo 內從未訓練任何 ViT4TS 元件；唯一的監督僅用於診斷 probe |
| 12.3 | 污染（異常寫入記憶）造成實質傷害 | INCONCLUSIVE | EARLY-04（CANDI，非 ViT4TS）；LFAS | CANDI seed-mean dAUPRC −0.0036…+0.0024；LFAS −0.0030 | 不同系統／合成 | 對 ViT4TS 真實資料沒有直接證據 |

### (13) VLM–ViT 協作（Stage 2）

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 13.1 | Stage 2 在 A3 點異常上增加 Stage 1 之外的價值 | INCONCLUSIVE（偏 NO_GAIN） | `O1/i44`、`i48` RESULT；O1-44 | A3 Stage 1 F1 0.612/0.519/0.444；GPT-4o CODE 0.610/0.500/0.417（α=0.1/0.01/0.001） | 12 條 READ | n=12；模型為 relay `gpt-4o-2024-11-20`；原論文附錄自己的 Stage 2 在 A3 也低於 Stage 1（0.614→0.497，O1-44，`QUOTED`） |
| 13.2 | GPT-4o 在 NAB 長事件上有增益 | INCONCLUSIVE | O1-37 | α=0.001：0.222→0.625，3/3 better，全由 ADD；刪除 14/14 為 FP | 3 條 NAB | 單一 cell、無重取樣 |
| 13.3 | Stage 1 分數改善會轉成更好的 Stage 2 候選 | CONTRADICTED（causal 路徑） | I38 | w28 causal：raw AP +0.1828，命中 −13，F1 −0.0741 | READ | 僅 A3 子集 |
| 13.4 | 「delete-only 抑制 FP」的設計 | PRIOR_ART_SUBSUMED（新穎性） | `prior_art_positioning.md`（`QUOTED`，arXiv 2503.21833 我未查證 → `NOT_VERIFIED`） | LOCAL NAB α=0.1 F1 0.454→0.588 | — | 診斷上限，非部署結果 |
| 13.5 | 足量序列、正式 VLM 的端到端 VLM4TS 增益 | UNEXPLORED | — | — | — | 規則禁止付費 API；專案其他部分也沒有 |

### (14) 資料集、評估器、基準、洩漏

| ID | 主張 | 狀態 | 證據 | 數字 | 讀取 | Caveat |
|---|---|---|---|---|---|---|
| 14.1 | 上游 ORIG 在論文 Table 1 可重現 | SUPPORTED_WITHIN_SCOPE | evidence O1-01、O1-07 | Phase R 9/9 格 \|Δ\|≤0.0005；E-EXPAND 4/4 repo F1-max；**A4 0.4423 vs 0.565 不符** | READ | 只有 repo 的 pair-counting 能重現；逐真值計數時 Art F1-max 0.545→0.444（O1-02） |
| 14.2 | 主要指標 VUS-PR 的結論可跨研究比較 | INCONCLUSIVE | `PP/EVIDENCE_MAP.md` §4 | CI 慣例不同（P3：10,000/cluster/97.5%；MM-2：2,000/series/95%；E-LAYER：channel 視為獨立） | — | 跨研究 CI 不可直接比 |
| 14.3 | paper-11 的 11 組代表 11 個獨立母體 | CONTRADICTED | 我重算 | NAB 5 組同源（44 條，卻占等權的 5/11=45%）；Yahoo A2–A4 合成；**分數完全相同的序列對 3 組**：A1 real_18/real_49、A2 synthetic_81/93、A3 TS4/A4 TS4；A2 另有 7 條 FULL=0.94669 且 DIFF=0.7578（飽和）；去重後 FULL eq11 0.5288（原 0.5296） | READ | 文件稱「4 組完全相同重複」；我用分數身分只找到 3 對（可能另一對在未列欄位），`NOT_VERIFIED`；去重不改結論 |
| 14.4 | 等權 11 組是中性匯總 | INCONCLUSIVE | Scale-P0 §2；我重算 | P−FULL：P1 −0.0119、來源等權 −0.0122、序列加權 **+0.0283**；Yahoo4 +0.0502、NAB5 −0.0525 | READ | 判定依賴匯總目標；文件已揭露 |
| 14.5 | 仍有乾淨（未讀）資料可做確認 | CONTRADICTED（對 paper-11） | `PP/EVIDENCE_MAP.md` §3；`MG2_INGEST_RESULT.md` | Yahoo/NAB/NASA/TSB-AD-U/UCR/WSD 全 READ；TELCO 已一次性讀取；SKAB `SKAB_NOT_SUITABLE`（n_eff=3<17）；SMD 720 channel 已 label-presence 預篩、machine-disjoint ≤5 台；ESA-ADB `NOT_ELIGIBLE_FOR_UNCHANGED_PPM` | — | 沒有任何現成乾淨家族 |
| 14.6 | 基準資料集本身可靠 | CONTRADICTED（文獻） | Wu & Keogh arXiv 2009.13807（IEEE TKDE 2021；僅讀摘要/片段） | 摘要層：Yahoo、Numenta、NASA、OMNI 的多數序列有 triviality／mislabel／anomaly density／run-to-failure 其中至少一項 | — | 全文未讀 → 細節 `NOT_VERIFIED` |
| 14.7 | 評估器在 paper-11 各研究內一致 | KNOWN | MA-P0/Scale-P0 parity | 488 條 max\|Δ\|=1.1e-16；OEWK vs FULL 逐序列差 0.0（我驗證） | — | 一致≠正確 |
| 14.8 | 封存/一次性流程保護了結論 | ENGINEERING_ONLY | 各 `SHA256SUMS_SEAL`、amendments | C 第一次 `TECH_STOP`→Amendment 1；MA-P0 漏跑 S1（事後補）；H-DIL 標籤人工判讀 | — | 流程紀律不能取代乾淨資料 |

## 3. 重算與文件的一致性（任務 2）

**(a) Scale-P0（`p11sc_per_series_arm.csv`，492 列/臂，488 有標籤；4 條無事件序列 VUS=NaN）**

11 組等權 VUS-PR（只列 11 組全覆蓋的臂；完整逐 benchmark 與 stratum 表在 CSV `A_arm_bench_VUS`、`A_arm_stratum_VUS`）：

| 臂 | eq11 VUS | 臂 | eq11 VUS |
|---|---|---|---|
| FULL (=OEWK) | 0.5296 | PONLY_M0 | 0.4395 |
| P_ONLY | 0.5177 | ORIG | 0.4380 |
| L_ONLY | 0.5144 | CHRONOS | 0.4219 |
| M_ONLY | 0.5109 | POLY | 0.3859 |
| FIXED | 0.4615 | DIFF | 0.3505 |
| MP | 0.3255 | SubPCA | 0.3161 |

部分覆蓋（4 組：MSL、SMAP、A1、A2；**不可與上表比**）：TIMESFM 0.5330、ARIMA 0.4363、STL 0.4598、ROLLMAD 0.3984、IForest 0.3029。

- **與文件一致**：Synthesis §3.3 的 NAB/NASA/Yahoo 與 POINT/LONG 等分層平均、SP −0.0119、序列加權 +0.0283、Yahoo4 +0.0502、NAB5 −0.0525、NASA2 −0.0344、R0–R5 全部在小數第 3–4 位一致（我另算：NAB 家族 FULL = 5 組等權 0.4916，文件 0.491 ✓）。
- **每個 benchmark，簡單基線勝 FULL 的序列比例**（CHRONOS/DIFF/MP/SubPCA/POLY）：A3 為 0.96/0.97/0.65/0.08/0.14；A4 0.98/0.94/0.91/0.09/0.20；A2 0.91/0.08/0.05/0.01/0.05；NAB_Art 0.00/0.00/0.33/0.17/0.17；SMAP 0.15/0.06/0.15/0.17/0.17（完整表在 CSV `A_win_rate_vs_FULL`）。
- **每個 benchmark 最佳單一非視覺基線 vs FULL**（5 個全覆蓋基線）：

| benchmark | 最佳基線 | 基線 VUS | FULL | 基線−FULL |
|---|---|---|---|---|
| NAB_Art | MP | 0.7204 | 0.6798 | **+0.0406** |
| NAB_AdEx | POLY | 0.3460 | 0.3756 | −0.030 |
| NAB_AWS | POLY | 0.4648 | 0.4919 | −0.027 |
| NAB_Traffic | POLY | 0.5385 | 0.5576 | −0.019 |
| NAB_Tweets | POLY | 0.2572 | 0.3522 | −0.095 |
| MSL | POLY | 0.4409 | 0.6082 | −0.167 |
| SMAP | POLY | 0.4684 | 0.6692 | −0.201 |
| A1 | CHRONOS | 0.5913 | 0.5113 | +0.0801 |
| A2 | CHRONOS | 0.9499 | 0.8449 | +0.1050 |
| A3 | DIFF | 0.9027 | 0.4550 | **+0.4477** |
| A4 | CHRONOS | 0.7391 | 0.2796 | **+0.4594** |

  - 逐 benchmark oracle `max(FULL, 最佳基線)` 的 eq11 平均 = **0.6326**（FULL 0.5296，差 +0.1030）；逐序列 oracle（FULL 與 5 基線取最大）= 0.7200（**樂觀偏誤**：6 個帶噪分數取最大）。兩個 oracle 都用標籤選擇，只是上界。
  - 含部分覆蓋基線：MSL 最佳 IForest 0.466、SMAP POLY 0.468 仍低於 FULL；A1 最佳 TIMESFM 0.601；A2 最佳 CHRONOS 0.950。
  - **文件低報**：Synthesis §3.3 只列 DIFF 與 Chronos；NAB_Art 上 MP（0.7204）勝 FULL（0.6798），NAB 的 AdEx/AWS/Traffic 三組 POLY 僅落後 FULL 0.019–0.030，視覺優勢在 NAB 實際很薄。Chronos 是預訓練預測基礎模型，不是「簡單」基線。
- **單尺度對比的逐組符號**（`A_scale_minus_FULL`）：P−FULL 在 NAB5 全負（−0.107…−0.023）、Yahoo4 全正（+0.034…+0.078）；L−FULL 在 NAB5 四正一負（Traffic −0.025）、Yahoo4 全負（−0.149…−0.045）。留一 benchmark 後 P−FULL 範圍 [−0.0209, −0.0024]，L [−0.0291, −0.0018]，M [−0.0235, −0.0127]（`A_LOO_drop_one_benchmark`）→ 符號穩定，單一 benchmark 不決定結論。
- **ORIG→FIXED→FULL 分解**（`A_paired_by_bench`、`A_paired_eq11`）：FIXED−ORIG 的 +0.0235 幾乎全來自 Yahoo4（+0.0635；NAB5 −0.0005）；FULL−FIXED 的 +0.0681 幾乎全來自 NAB5（+0.1085）與 NASA2（+0.1017），Yahoo4 +0.0007。兩個「改良」在互補的資料族上起作用，文件把它們疊加成 +0.0916 時（有拆開寫）是對的，但沒有指出這種互補性。

**(b) MA-P0（`p11ma_per_series_arm.csv`）R0–R5**：我重算 R0 +0.0323、R1 +0.0064、R2 +0.0295、R3 +0.0012、R4 +0.0007、R5 +0.0681，與文件一致；正向 benchmark 數 R0 9/11、R2 10/11（文件相同）；留一 R2 [0.0249, 0.0344]（文件「+0.025~+0.034」✓）。補充（文件未列）：**R1 的 Yahoo4 為 −0.0258、序列加權 −0.0146**；R5 Yahoo4 +0.0007。

**(c) 其他重算**
- Paper11-C：C−OEWK 的 P1 +0.0174 ✓；但分群為 NAB5 +0.0875／NASA2 −0.0367／Yahoo4 −0.0430（文件只強調 S1 與 Yahoo HARM；NASA 的負向同樣存在）。
- E-EXPAND X 家族（188 條）：FIXED 勝過「該家族最佳的 10 個非視覺基線之一」只有 4/12（IOPS、SMD、WSD、CATSv2[n=1]）✓（我重算同為 4/12）；比較基線是逐家族事後取最大，對視覺偏嚴。
- P3：UCR OEWK−M0 +0.2901（73/6）、vs MP +0.0875（97.5% CI 含 0）、AP_med_self +0.1666；WSD +0.0203（36/39）。WSD 上 OEWK−MP **+0.6215（79/0）**（WSD 的 MP 平均 VUS 僅 0.0249，OEWK 0.6464；M0 0.6261 本來就高）。
- TELCO：全部與文件一致（APk3_ovl−M0 +0.2874）。

**對文件的「過度解讀／低報」清單**
1. 「+0.0681 可重現增量」未在摘要中指出 Yahoo4 ≈ 0（+0.0007）。
2. 「FUSION_BASELINE_RETAINED」易被讀為 FULL 最優；實際 benchmark-oracle 顯示 +0.0443 空間，且 P、M 在原始 CI 上為負。
3. 「R3：k 不是關鍵參數」只依 k∈{1,3}，與 P3 的 ±0.03–0.05 k 效應衝突（6.2）。
4. 簡單基線的描述限於 DIFF／Chronos，漏掉 MP 在 NAB_Art 勝出與 POLY 在 NAB 的接近。
5. 指標：FULL 在 VUS 第 1、在 M1 第 2（L_ONLY 勝）。
6. 匯總目標：NAB 5 組（44 條）占 eq11 權重 45%。

## 4. 「憑單一變體就關閉」的方向（需特別標示）

| 被關閉的方向 | 實際只測了 | 為何不能視為整個方向被否證 |
|---|---|---|
| 讀出替換 | GIR（nearest+min）一種 operator（`RO_PURE_NOT_IDENTIFIABLE`） | BIL_MIN oracle VUS +0.03~+0.08（事後）、L/M harmonic 回投未測；oracle 與真實 A3 的 0.440 vs ~0.73 缺口未辨識 |
| 相位/週期記憶 | 硬 patch-phase mask（PPM）、score 減法（PXE）、乘法懲罰（CPD，合成） | 精確 patch 層級 null（PXE Phase II）未做；TELCO 負結果來自 12 KPI、含 fallback |
| 中心化/白化 | 序列內 pooled 均值扣除 C；LW 全維白化 Wcos | 其他：PCA 無白化、局部/分尺度、shrinkage 路徑；R64 為事後臂 |
| 較淺層 | resblocks[5]（B6）、[8]（B9） | 層與 `ln_post` 混淆；資料為 SMD proxy 標籤 |
| 聚合統計量 k | k∈{1,3}（+median） | 未測 k=2,5,10、比例 k；k 有 family 依賴（UCR k1 勝、WSD k3 勝） |
| label-free 尺度/方法路由 | 尖峰度 κ、L/P 幅度比兩訊號 | 訊號數 = 2；A1 內部層別樣本小 |
| 融合（E-HYB） | H_max/H_mean/G_10 等規則，且只在 READ 資料 | Stage B 未執行；dataset-identity router 處處勝＝問題是可路由性，非融合不可行 |
| 粗到細重打分 | FC 單一非均勻軸；G-W 閘門；5 個 label-blind 特徵；MEAN 聚合（5 條 A3） | 樣本 5–20 條 A3；多為 `NEGATIVE_STOP` 設計閘門 |
| 參考窗口污染處理 | LFAS 一個統計量 S1′（合成） | CLEAN 序列 S1′ 反而最高，顯示訊號選錯而非方向錯 |
| 兩兩尺度組合 | 未測（Reviewer 決策） | 屬 UNEXPLORED，不是被否證 |
| Stage 2 | 替代 VLM、12 條序列 | 非論文 VLM4TS 設定 |

## 5. 獨立裁決（任務 4）

**(i) 最可辯護的單一正向結果及真實範圍**
- 內容：把 ViT4TS 的 median-prototype memory（M0）換成 OEWK（逐窗口 all-pairs、第 3 近鄰、排除 \|i−j\|≤3），在**含重複結構或長事件的家族**上提高 VUS-PR。
- 證據：UCR +0.2901（73/6，封存、當時未讀、family 內 sequence-disjoint）；TELCO +0.2874（12/12，一次性）；paper-11 NAB5 +0.1085、NASA2 +0.1017（探索）。
- 範圍限制：(a) 比較對象是**自己較弱的基準 M0**；UCR 上 M0 比 MP 還差，OEWK 對 MP 只 +0.0875（97.5% CI 含 0），NAB_Art 上 MP 勝 OEWK；(b) Yahoo 點異常族無增益（+0.0007），且該族被簡單基線大幅超過；(c) 成分已有先例（Matrix Profile exclusion zone、all-pairs），無新穎性；(d) UCR 不是 source-disjoint，TELCO 是單一來源 12 條。
- 相對最有趣的一點：TELCO 上 ViT-token kNN 0.621 對原始值 kNN 0.417、MP 0.207、DIFF 0.134、POLY 0.122——這是整個專案裡唯一一個「視覺 token 勝過同協定原始值與傳統基線」且有外部來源的證據（但僅 1 家族）。
- 次要較穩的結果：FIXED 修正（A4 +0.0210）與 CLIP>PIX（+0.140），均小或僅對弱對照成立。

**(ii) 比被引述更弱的內部結論**
1. 「可重現增量 +0.0681」：實為 NAB／NASA 現象。
2. 「FULL 融合保留」：只是無單尺度整體勝出；family 內單尺度各自勝 FULL。
3. 「k 不是關鍵」（見 6.2）。
4. 「視覺勝情境、原始值勝點異常」：層與來源重合，且有反例（NAB_Art MP、A2 FIXED>DIFF）。
5. 「機制拆解 47%/43%」：代數 telescoping；R2 有 cardinality 混淆（RXF 後仍依 family 而異：UCR +0.0016）。
6. 「VUS 增益＝偵測增益」：A3/A4 F1 反向。
7. 「3 輪驗收＝原創貢獻」：文件已自己否認。
8. 「C 為候選」：只在 NAB 成立，且選擇於標籤之後。

**(iii) 開放問題 × 所需資源**

| 問題 | 資源 | 說明 |
|---|---|---|
| Q-B：同記憶協定下，原始值 patch kNN（RAW_APk3_ovl）在 paper-11 上對 FULL | 0 新 encode（CPU；只需原始序列） | 能歸因 Yahoo 點異常劣勢屬 memory 協定或視覺管線；TELCO 已有此對照 |
| k 掃描（k=2,5,10、比例 k）、overlap 半徑掃描於 OEWK | 0 新 encode，**前提** kuo 上 token cache 存在（`CACHE_UNVERIFIED`） | 回答 6.2；注意是事後設計，需預先固定單一 contrast |
| 尺度兩兩組合/加權 | 0 encode，同上 | Reviewer 已建議不做；若做需單一預註冊 contrast |
| BIL_MIN、L/M 回投等讀出 operator | 0 encode，同上 | 必須揭露事後挑選（Gate0 §3.3） |
| 以來源/cluster 為單位的穩健性（重新匯總、A2 飽和簇） | 0 encode，只用已提交 CSV | 我已做其中一部分 |
| 寬畫布（Q-A）、其他 encoder、ln_post 對齊的層掃描 | 需新 encode（GPU） | 且無乾淨家族可確認 |
| w28＋OEWK 的組合在 paper-11 上 | 需新 encode；我在文件中**沒有找到**此組合的結果（不代表沒做） | G1 在 M0 下進行 |
| 新來源家族確認（類 TELCO 的 KPI 資料、source 可追溯） | 新資料＋encode | 目前無合格候選（SKAB 失敗、SMD 有限、ESA-ADB 需新設計） |
| adapter／學習式度量／融合 | 需訓練 | 且所有標籤已被讀過，訓練/驗證切分不乾淨 |
| 大規模 Stage 2 | 付費 VLM（本任務禁用） | |

**(iv) 是否支持繼續 ViT4TS 內部機制**
- 不支持「再以 paper-11 調整內部機制」：除 OEWK 外，所有機制主張都已被否證、不可辨識或僅為事後；11 組全 READ，無法確認；任何微調都屬 garden of forking paths。
- 支持「小範圍、低成本、可證偽」的收尾：(1) 將 OEWK 寫為對 M0 的修補＋適用邊界；(2) 做 Q-B 與 k 掃描這類 0-encode 歸因；(3) 若要宣稱 TELCO 型優勢，需要 ≥1 個新來源家族。
- 避免過度否決：讀出（只測 1 operator）、相位（精確 null 未測）、淺層（2 層、proxy 標籤）、中心化（只在 NAB 有效，需新家族）都**尚未被整體反駁**，但在沒有乾淨資料下，現在也無法被確認。
- 更根本的警示：在 paper-11 的 Yahoo A1–A4（占 eq11 4/11）上，Chronos/DIFF 遠超任何 ViT 臂；若論文主張是「整體 TSAD 競爭力」，證據不支持；若主張是「對 ViT4TS 的記憶修補＋適用邊界」，證據支持。

## 6. 基準稽核（任務 3）

| 資料集 | 文獻狀態（Wu & Keogh arXiv 2009.13807；僅讀摘要/片段） | 本專案的觀察（我重算） |
|---|---|---|
| Yahoo A1–A4（4 組、364 條有標籤） | 被列為有缺陷；摘要層提到 triviality、mislabel、density、run-to-failure（細節 `NOT_VERIFIED`） | A3 DIFF 0.9027、A4 Chronos 0.7391；A3/A4 皆 100 條且全為 POINT；A2 7 條 FULL=0.94669 且 DIFF=0.7578 完全相同（飽和）；A3 TS4 與 A4 TS4 的所有臂分數完全相同 |
| NAB（5 組、44 條） | Numenta 被列為有缺陷 | 5 組同源；Art 6 條、AdEx 5 條，各占 eq11 1/11；NAB_Art 上 MP 0.7204 > FULL |
| NASA MSL/SMAP（80 條） | NASA 被列為有缺陷（run-to-failure 等） | LONG 層 SMAP 51、MSL 22；視覺優勢最大的家族，同時是最受質疑的資料 |
| 重複 | repo 稱 4 組完全相同序列 | 我以全臂分數身分找到 3 對（A1 real_18/49、A2 synthetic_81/93、A3 TS4/A4 TS4）；去重後 FULL eq11 0.5288 |
| 標籤品質 | 文獻指出標註有缺陷；repo 的 SMD 用 `interpretation_label` proxy | VUS 的標籤延伸與飽和（VUS=1.0：A1 real_45、A3 TS34）使 A1–A4 排序主要受標註幾何影響 |
| 長度層與來源混淆 | — | POINT 282 全 Yahoo；LONG 121 中 116 為 NAB/NASA；SHORT 54 = A2 33 + A1 16 + 其他 5；MIXED 31 = A1 28 + 3 |

**對論文主張的含意：** (a) 任何 benchmark 排名在 Yahoo/NAB/NASA 上本身就有疑慮；(b) 只有 UCR（Wu&Keogh 提出的較可靠檔案，但來源不可追溯）與 TELCO（單一 ISP）被當作較乾淨證據，各有範圍限制；(c) 層別（short/long/point）結論不可因果解讀；(d) 乾淨資料帳：paper-11 無剩餘；SMD 720 channel 只剩≤5 台 machine 且已有標籤存在預篩；SKAB `NOT_SUITABLE`；ESA-ADB 需另設計；UCR/WSD 已無經稽核的剩餘乾淨序列。

## 7. 檔案

- `EVIDENCE_AUDIT_recompute.csv`：所有重算表（`table` 欄分類：A_*、B_MA_*、C_*、D_*、E_TELCO_*、F_P3_*）。
- `evidence_audit_recompute.py`：重算腳本（`python evidence_audit_recompute.py <repo_head> <side_branch_ppm> out.csv`）。
