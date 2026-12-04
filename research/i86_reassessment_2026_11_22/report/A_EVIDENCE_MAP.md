# A. 證據地圖（Evidence Map）

> 全部證據列：`appendix/evidence_all.csv`（153 列 = 早期 72 列 + 晚期 81 列，欄位見 `appendix/evidence_schema.md`），每列附 PR／commit／檔案。早期與晚期鑑識的原始報告：`appendix/forensics_early.md`、`appendix/forensics_late.md`；假說覆蓋：`appendix/hypothesis_coverage.csv`。本頁只摘出會影響決策的主張，並加上本輪新檢查 EVAL-ART-0（`evalart/`）。
> 鑑識子代理的讀取範圍有限（部分檔案只讀摘要或前段，已逐項列於兩份鑑識報告 §0／§7）；本頁凡引用其數字者，均回到它們開啟過的結果檔，未自行重算，EVAL-ART-0 除外。

## 0. 總覽：證據等級分布

| 證據等級 | 列數（含 8 列非本線） | 說明 |
|---|---|---|
| exposed_read_data（已曝光資料上的結果） | 94 | 包括 paper-11、Q-B／Q-BF DEV、E-READ「HOLD」（非盲） |
| synthetic（合成 fixture） | 31 | E-CAUSE、E-CTX、P1 masking、CLP-0、RO-1 等 |
| same_source_holdout（同來源保留） | 17 | UCR／WSD 非 eval、Yahoo A4（與 A3 同發布） |
| external_owner_source（Owner 提供的外部來源） | 11 | TELCO 12 KPI、SMD（代理標籤）、TSB-AD-U X／Z、SKAB |
| **source_independent_confirm** | **0** | **依此分級沒有任何一項來源獨立的確認**；最接近的外部重現是 TELCO 的 OEWK−A0 12/12（次要結果、單一業者、P0b 缺口事後補、標籤與原始值未入庫） |

本線 145 列中，機制狀態為 `confirmed_controlled` 的只有 13 列（合成 6、已曝光 6、同來源保留 1、外部 0），而且多數是評估器缺陷這類技術事實，不是表徵機制。

## 1. 已被理解的機制（附範圍與成熟度）

| # | 機制 | 關鍵證據 | 等級／範圍 | 先例 |
|---|---|---|---|---|
| M1 | **記憶協定是最穩的槓桿**：median-prototype（M0／FIXED）→ 對其他窗口取第 k 近鄰（OEWK） | UCR 82 條 OEWK−M0 +0.2901，97.5% CI [+0.2177, +0.3650]，73/6（PR #51，`ba37afc`／`f6a7cb4`，`mm/p3_holdout_run/P3_RESULT.md`）；TELCO 12 KPI APk3_ovl−A0 +0.2874 [+0.2159, +0.3581]，12/12（PR #62，`6f5d26c`）；paper-11 OEWK−FIXED +0.0681 [+0.048, +0.090]（PR #66，`48713ba`），集中在 NAB Art／AWS／Tweets 與 NASA，Yahoo ≈ 0 | UCR 為 family 內 sequence-disjoint（非 source-disjoint）；paper-11 為已曝光探索 | MuSc（順序統計量互評分）、Matrix Profile 排除區、MMPAD（arXiv 2604.02445，kNN＋排除區） |
| M1a | 時間重疊排除**不是**普遍主因 | UCR 上排除的增量 S1 +0.0016（不可區分），WSD 上則是；UCR 上 k1 優於事前的 k3（−0.033）（PR #51 `P51_REVIEW_CORRECTIONS.md`） | 同來源保留 | — |
| M2 | **點異常缺陷的主因是 token 時間跨度**（每 token 16 點），不是像素密度或窗口長度 | E-CAUSE CONFIRM：跨度 +0.450 [+0.429, +0.472]、密度 −0.012 [−0.031, +0.007]（PR #78，`3a68735`） | **僅合成 fixture**；真實資料上與來源混淆（PXD-1：Yahoo +0.155、NAB −0.099、NASA −0.120，branch `research/discovery-2026-11-10` `173c4e6`） | tiling／SAHI、事件長度匹配（MADRID、MERLIN） |
| M3 | 最後一層 token 帶有窗口脈絡（自注意力） | E-CTX-0：遠處 patch 改變使像素相同的 token 漂移 0.18 Ḡ，95% CI [0.0407, 0.0436]；patch 誤報率無害（PR #53，`479ac40`） | 合成 | — |
| M4 | 局部資訊沒有在渲染時序的 CLIP 內被抹除；跨層增量由逐序列置中解釋 | CLP-1：R²(Final→B6) 0.75–0.84；殘差對最佳零訓練對照 +0.0053 [−0.035, +0.049]（PR #81，`c8538d6`） | 已曝光 DEV，事前封存 | L2BT、FATE |
| M5 | z-normalization 對這批資料（以振幅異常為主）系統性有害 | Q-B：ZN−RAW 在 6 個 m／線組合上 VUS −0.125 至 −0.241（PR #83，`af4bfd8`） | 已曝光 DEV 非 Yahoo | PAI（arXiv 2606.08935：cosine 記憶庫對振幅不敏感） |
| M6 | 在**點異常**族（Yahoo）上，預測殘差型 TSFM 遠勝所有視覺臂 | paper-11 POINT 層 VUS：FULL 0.493、DIFF 0.762、Chronos 0.835（PR #70 `0b052e0` 重算）；外部 TSB-AD-U YAHOO：TimesFM 0.813、Chronos 0.795（`appendix/external_anchors.csv`，TSB-AD@`303dffb`） | 已曝光＋外部錨點 | TSB-AD（NeurIPS'24）點／序列 regime 分裂 |

## 1b. 外部定位（零運算，EXT-JOIN-0）

在 TSB-AD-U 的同一批 eval 序列、口徑一致的評估器上（SubPCA／POLY／MP 逐序列一致），ViT4TS 的 FIXED（M0 記憶，**不是 OEWK**）相對 MMPAD：X 188 條 +0.079 [+0.051, +0.107]、Z 84 條 +0.069 [+0.005, +0.134]；相對零樣本 TSFM（Time-RCD、TSPulse）不輸或較好；相對專有嵌入的 CHARM_ZS −0.065／−0.058，相對使用乾淨 train prefix 的 Syntropic／CHARM_kNN −0.13 至 −0.15（X）、−0.05 至 −0.08（Z）。E-EXPAND 的 `Q1_NONE` 與 Z 上 Sub-PCA 合併平均高於 FIXED 仍成立。詳見 `extjoin/EXTJOIN_RESULT.md`。

## 2. 實驗條件造成的表象（結論被「條件」決定，而不是機制）

| # | 表象 | 為何是條件產物 | 來源 |
|---|---|---|---|
| A1 | 「視覺擅長長事件、數值擅長點事件」 | 事件長度層 ≡ 資料來源：POINT 282/282 為 Yahoo；LONG 121 中 116 為 NAB／NASA；Yahoo A2–A4 為合成 | PR #70 `PAPER11_THREE_TRACKS_SYNTHESIS.md` §3.2；discovery `173c4e6` |
| **A2** | **「NAB 上的長事件」** | **NAB labeler 以真實異常時間戳為中心、長度 int(0.1·T/異常數) 建窗**（arXiv 1510.03336；numenta/NAB `labeler.py`）。本批 DEV 55 個 NAB 事件中 48 個長度與規則相差 ≤ 2 點。**repo 先前沒有任何文件檢驗這點** | **EVAL-ART-0**（本輪，`774bae6` 封存 → `f4557ee` 結果） |
| **A3** | **「A240_RAW 在 VUS 上追平 INC」** | 在 NAB 單一 ±8 核心上，INC−A240_RAW 由 −0.018（原始窗）變成 +0.209 [+0.109, +0.309]（98.33%）；但這同時是 A240 的 60 點區塊解析度產物，兩者不可分；遮罩核心 AP +0.159 [−0.042, +0.338] 含 0。A240 本來只在 NAB_Art／Tweets 勝過 INC | EVAL-ART-0 §1.2；勘誤 1 E1 |
| **A4** | **「INC 比局部數值 kNN 好」（NAB 部分）** | 原始窗 VUS INC−A16_RAW +0.163；單一 ±8 核心下不再可辨識（VUS_core −0.007 [−0.079, +0.054]；嚴格核心 AP −0.061，95% [−0.099, −0.025]；遮罩 AP +0.008）。**這是「對標註慣例不具不變性」的存在證明，不是真實時間戳表現的估計**：±8 窄於 NAB 標註容忍度 T/100（1.4–19.9 倍），VUS 緩衝在 13/20 條大於 ±8，方向相反 | EVAL-ART-0；勘誤 1 E1、E3 |
| **A4b** | **「OEWK 在 NAB 上的大幅增益」** | INC−FIXED 在同一 20 條：VUS 窗口 +0.139 → 核心 +0.057 [+0.001, +0.119]；AP 窗口 +0.135 → 嚴格核心 +0.013 [−0.021, +0.049]。**OEWK 對 ViT4TS 的 NAB 增益也對標註慣例敏感**；paper-11 的 NAB 子集 +0.1085 須加註 | 勘誤 1 E2（反方審查 §1.4 指出） |
| A5 | 「INC 定位比 A240_RAW 好」（0.780 vs 0.541） | 定位以 argmax 判定、平手取第一個索引；A240_RAW 對齊後中位 98.3% 的點平手 | PR #85 `GATE0_AUDIT.md` §3、`ADVERSARIAL_REVIEW.md` D.11 |
| A6 | 指標家族方向不一致 | VUS 小正、固定 α F1 小負（main `research/paper/REVIEW_DECISION.md` IR4）；tile 增益 AP +0.332 但 EVT +0.040（PR #78 §3.5）；Stage 1 AP 增益未轉成 Stage 2 事件命中（i38，二手） | 見左 |
| A7 | 匯總權重翻號 | 11 組等權 vs 序列加權：SP −0.0119 vs +0.0283；密度 −0.010 vs +0.094；NAB 五組占等權 45% | PR #70 綜整 §3.2；EB-078 |
| A8 | E-READ 的 HOLD／TARGET 是確認證據 | HOLD 非盲（封存提交含 HOLD 的 incumbent／DIFF 逐序列 VUS）；TARGET 由已讀標籤定義 | PR #78 `ECAUSE_REPORT.md` §1 必須更正第 1、2 點 |
| A9 | 評估器本身 | repo 的 pair-count F1 灌水（Art F1 0.545→0.444）；不限 α 的 F1-max 對任何分數退化為 1.000 | EA-013、EA-015（PR #21） |

## 3. 分層：表徵 vs 渲染 vs 記憶／評分 vs 評估

| 層 | 已知 | 未辨識 |
|---|---|---|
| **表徵** | CLIP > 原始像素、隨機 ViT（E-ENC：FIXED−PIX +0.140 [0.042, 0.282]，PR #37 `bfa1401`）；對局部原始值片段的 NAB 優勢對標註慣例不具不變性（EVAL-ART-0，勘誤 1）；NASA 等權 FP−A16_RAW +0.126 [+0.055, +0.201]（SMAP +0.184、MSL +0.068 含 0；PR #83 `qb_stats.json`）；TELCO 對 16/32/48 局部原始值 RAW_APk3_ovl +0.204 [0.111, 0.312]（PR #62） | 對**候選池匹配的局部原始值（225 個 stride-1 位置）與窗口統計特徵**在同一記憶頭下的差異**從未測**；現有「同頭」比較的候選池不對等（CLIP 每參考窗口 225 個位置含垂直位置、查詢側 15 列加 TOP25 池化；數值 15／13／1 個，`mm_score.pairdist` vs `qb_common.offsets`）；預訓練數值 TSFM token 未比較（與 TimeRep／THEMIS 碰撞，不建議作為主線） |
| **渲染** | 邊框、讀出算子不是瓶頸（E-FRAME／E-READ，PR #77）；跨度（非密度）在合成 fixture 上是點異常主因（M2） | 真實資料上密度、跨度、畫布佔用、位置編碼仍打包 |
| **記憶／評分** | M1、M1a；聚合、置中、白化、PPM、CPD、LFAS 等延伸全部停止或負（Reviewer 第 13 輪 `MEMORY_SIMPLE_BASELINE_SUFFICIENT`） | past-only（因果）記憶下 OEWK 是否仍成立 |
| **評估** | A2–A9；NAB 寬窗（本輪） | NASA 標註寬度（Wu & Keogh 指出部分序列過半被標為異常）；SMD 為代理標籤 |

## 4. 「這一個方法失敗」vs「此研究假說被否證」

**假說層級被否證（在測試範圍內）**：像素密度是點異常主因（合成）；固定短窗普遍較好（A3 vs NAB 反號）；H-FC；B6 中層讀出可替換 final（未讀 SMD STAGE_B_HARM −0.0501 [−0.0889, −0.0124]）；k3 遮蔽計數先驗；重疊排除是普遍主因；S1′ 作為污染估計；H-Wcos；跨層分歧 D6 可預測可救回性（AUROC 0.455）；週期成分擴大 CLIP 對 SubPCA 的優勢（SYN-1）。

**只是方法／操作化失敗（上層假說仍開放）**：G2 固定評分器（fixture 無鑑別力、MSL_P-10 輸入退化）、H3–H5、S1／S2 已測後處理、E-HYB、PPM／PXE、CPD、LFAS、G1A NCE、置中 C 的 S1、#79 Zoom 方法線、Q-BF 排名平均融合、CLIP 適配器／LoRA（`TRAINING_NOT_JUSTIFIED` 是投資決策，不是證明）。

**完全未測**：#73 跨尺度一致性殘差；#75 因果／抗污染線上記憶；#72 soft context-conditioned retrieval；#71 的 source-disjoint 確認；#79 的 H2／H3（`appendix/hypothesis_coverage.csv`）。

## 5. 資料曝光與可用性

- 已讀：paper-11 全部 11 組（492 條）、TSB-AD-U eval X（188）與 Z（85）、UCR／WSD 非 eval、TELCO、SMD 大部分、SKAB（valve1/1 先前已讀）。
- 剩餘：SMD ≤ 5 台 machine-disjoint 且已依 label-presence 預篩；保留合成種子 7201–7220、8301–8310、8401–8410 未用。
- 唯一在帳本中零提及的候選：Microsoft Cloud Monitoring（PR #78 `audits/SOURCE_ELIGIBILITY.md`：60 個 CSV、9 個 domain 群集、事件長度未知、標籤與數值同檔，**有條件合格**）。
- 結論：**任何 claim-bearing 的新實驗，第一個瓶頸是資料，不是方法。**

## 6. 仍未處理的技術瑕疵與文件不一致

1. D1（idx+1 錯位）貫穿 G1→G2→S1/S2→H4/H5 原始鏈；修復只在 A4 raw 層確認（+0.0210 [0.0110, 0.0313]，因果 EWMA 告警路徑反而變差），舊鏈未重跑（EA-040）。
2. E-LAYER 宣稱「從未讀過的 SMD」與 CANDI A1（#12）的 SMD 機台曝光衝突，未見勘誤（EA-067）。
3. `RAW_APk3_ovl` 的描述在 PR #82、PAPER11 綜整、PR #83 之間不一致。依封存程式碼（PR #83 `code/qb_common.py::raw_apk3_ovl`，註明移植自 `telco_confirm.py@2cfeeb6`），它是 **16／32／48 點局部片段**、前 3 小平均、調和融合，不是 240 點窗口。因此 TELCO 的 +0.204 是**對局部多尺度原始值**，TELCO 上從未比較窗口級原始值。
4. PAPER11-C 的 G3 門檻 1e-6→1e-5 後重跑；E-READ HOLD 非盲；PH2 斜率 AUROC 1.0 為 target-conditioned（皆已在各 PR 勘誤）。

## 7. 治理註記（如實記錄，不做動機推測）

所有「Reviewer」留言都由 owner 帳號 kuo1234 發出（依專案慣例，為代貼的 ChatGPT Reviewer）；多次先授權執行、後審查（E-CTX-0、E-LAYER、E-HYB、LFAS、AUDIT-1/2、TELCO、PXE）。對外引用任何「Reviewer 驗收」時，需逐一註明它是事前把關還是事後審查（EB-081）。
