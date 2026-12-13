# ViT4TS 歷史真實資料證據綜整

> 範圍：只整理已曝光、已提交的實驗與其 per-series 結果；未新增模型推論／encode、訓練或評分。本次新計算均為 CPU 描述性重算，不能取代各研究的封存檢定。

## 摘要

1. 【事實】歷史證據總表收錄 103 列（O1 54、MM／E 26、Stage 2 23），含正、負、中性、未執行與合成機制測試；CSV 保留完整協定、樣本、VUS／CI、狀態與來源。
2. 【事實】FIXED 修復在 unread A4 的 raw AP 增加 +0.0210（95% CI [+0.0110,+0.0313]），但不能視為端到端告警改善；A4 causal M2 方向為負。
3. 【事實】E-ENC 的 Z 集支持 CLIP 相對 PIX（+0.140，95% CI [+0.042,+0.282]）及 RVIT（+0.132）；相對 SubPCA 為 −0.028、CI 含 0，故不是全面勝過數值基線。
4. 【事實】OEWK 對 M0 在 sequence-disjoint UCR 為 +0.2901（97.5% CI [+0.2177,+0.3650]）；WSD 為 +0.0203（CI [−0.0323,+0.0757]，不確定）。
5. 【事實】G1 的 w28 在 A3 提升 raw AP +0.2451；NAB Art／AdEx 分別下降 −0.0984／−0.1633。它支持「短窗在 A3 有效」，不支持固定改用短窗或單獨歸因於像素解析度。
6. 【事實】SYN-1 否證其設計範圍內「真週期擴大 CLIP 相對 SubPCA 優勢」：低粗糙度對比 −0.144；這是合成結果，不外推真實資料。
7. 【事實】融合沒有通用增益：E-HYB 沒有跨組非劣候選；Q-BF 的 MIX−INC VUS −0.1429（98.33% CI [−0.2202,−0.0715]），事件定位也下降。
8. 【事實】E-EXPAND X 的 FIXED 雖是整體最高單一臂（VUS 0.459），但僅 4/12 家族勝過所有數值基線；UCR 家族由 MP 領先、WSD 家族由 FIXED 領先。
9. 【重算】188 條 X 的 label-free ACF rank-1 window 與已存 `vus_win` 逐條相同；它與 FIXED−MP 的 Spearman ρ = −0.173。此為事後探索，無 CI、未校正多重比較，不是可部署路由。
10. 【推論】主要瓶頸呈互補：點異常容易被短窗／DIFF／預測殘差抓到；長情境異常較常由 CLIP／OEWK 得分；平滑、閾值與候選區間轉換會改變最終告警。
11. 【假說】可區分的下一步是固定 OEWK 只換表徵（memory vs vision）及固定時間上下文只改像素密度（pixel density vs context）；兩者都只是既有提案，未授權、未執行，也沒有未曝光家族可供確認。

## 1. 範圍、重算與解讀規則

### 【事實】資料與計算

- 歷史證據來源為 `research/paper/appendix/evidence_rows_O1.csv`、`evidence_rows_MM_E.csv`、`evidence_rows_Stage2.csv`；合併表及 Markdown 摘要見 [`historical_experiment_inventory.csv`](historical_experiment_inventory.csv) 與 [`historical_experiment_inventory.md`](historical_experiment_inventory.md)。合計 103 列，不以本表重新判斷原研究狀態。
- 本次逐序列 CPU 重算只讀已提交結果 CSV：E-EXPAND、E-ENC、P3、Paper11、Q-B、Q-BF 等。細項在 [`per_series_group_recompute.csv`](per_series_group_recompute.csv)、[`per_series_key_checks.csv`](per_series_key_checks.csv)、[`per_series_extremes.csv`](per_series_extremes.csv)；SHA-256、來源列數、Python／NumPy／Pandas 版本在 [`recompute_manifest.json`](recompute_manifest.json)。
- E-EXPAND X 的 label-free 特徵只使用已曝光的 188 條原始訊號值，未讀標註檔；本次呼叫 TSB-AD `find_length_rank(rank=1/2/3)` 並計算 robust IQR、分位距、差分 MAD、240 點區塊位準跳變。定義與 188 條原始檔 hash 見 [`remote_label_free_features.py`](remote_label_free_features.py) 與 [`eexpand_X_feature_manifest.json`](eexpand_X_feature_manifest.json)。
- 週期／動態特徵與既存逐序列 VUS 的描述性關聯，在 [`eexpand_X_feature_associations.csv`](eexpand_X_feature_associations.csv)；依 family、序列長度與 period/window 比例的分層在 [`eexpand_X_feature_strata.csv`](eexpand_X_feature_strata.csv)。完整 joined data 不含標註欄，見 [`eexpand_X_joined_success_failure_features.csv`](eexpand_X_joined_success_failure_features.csv)。
- 本次沒有 bootstrap、p 值或新增選模；固定 seed 20261206 僅為重放紀錄，描述性計算不使用隨機數。這些重算不是封存統計推論。

### 【偏差揭露】中間版本讀取已曝光標註

- 初版特徵抽取曾短暫讀取已曝光的 E-EXPAND `anomalies.csv`，產生事件長度／位置診斷欄位。認定這超出本次 label-free 特徵範圍後，已重跑抽取，不再開啟標註檔，並移除中間版事件幾何輸出；**該標註衍生分析沒有用於任何結論或重算**。最終 feature manifest 僅列原始訊號檔 hash，沒有標註檔 hash。
- 這是本次流程偏差，不能寫成「整個工作過程從未讀取標註」。最終可交付的新增特徵分析限於 label-free 訊號特徵與已提交的分數結果。

### 解讀護欄

- 【事實】`CONFIRMED_WITHIN_SCOPE` 只對原封存協定、資料及主要估計量成立；已讀資料上的後續描述仍是探索性。P3 UCR/WSD 是 **sequence-disjoint within family validation**，不是新 family 的獨立確認。[`EVIDENCE_MAP.md` §0、§1](../../../../paper/EVIDENCE_MAP.md)
- 【事實】不同研究的 VUS window、標準化、彙總權重、bootstrap 群集及 CI 水準不同。主報告只引用各研究自己封存的判定；本次逐序列重算標「描述」，不把跨研究的平均值或 CI 排名。
- 【事實】本文把【事實】、【推論】、【假說】分開。逐序列的勝負數是配對描述，不等同獨立樣本推論；依標註定義的事件層級分層也不是 label-free 機制證據。

## 2. 七項研究問題

### 2.1 歷史證據地圖：ViT4TS 有哪些已支持與已否證的範圍？

#### 【事實】

| 範圍 | 支持或重現的結果 | 失敗、限制及狀態 |
|---|---|---|
| 原論文重現 | Phase R 的 A3、NAB Art、AdEx 9/9 個 dataset×α 格與論文差距 ≤0.0005；E-EXPAND P 在 4 組中重現 3 組。 | A4 論文／程式不一致（0.442 vs 0.565）。E-EXPAND X 的 Q1 `Q1_NONE`：沒有一個事先定義分層能通過對所有 10 個非視覺基線的 Holm 檢定。 |
| 對齊修復 | E-CONFIRM A4 raw AP FIXED−ORIG +0.0210 [0.0110,0.0313]，`REPAIR_CONFIRMED`。 | 修復增益不等於 causal smoothing／Stage 2 效果改善；A4 causal M2 −0.0199。 |
| encoder | E-ENC Z：FIXED−PIX +0.140 [0.042,0.282]；FIXED−RVIT +0.132 [0.035,0.274]。 | FIXED−SubPCA −0.028 [−0.149,0.121]；不能聲稱 CLIP 勝過所有非視覺特徵。 |
| memory | P3 UCR 的 OEWK−M0 +0.2901 [0.2177,0.3650]，97.5% CI；RXF 在已讀 NAB/A3 支持時間重疊排除的歸因。 | WSD 主比較不確定；OEWK 是已知 exclusion-zone／all-pairs 思路的實作確認，不等於新演算法或跨家族泛化。 |
| scale | G1 w28 在 A3 的 M1 高於 w240；SYN-1 於合成設計中反證週期假說。 | w28 在 NAB 兩個 guardrail 都有害；window 長度同時改變上下文、像素密度、memory 及視窗數。 |
| fusion／representation 層變體 | 部分已讀族群中融合相對視覺臂提升點異常指標。 | E-HYB 沒有跨組非劣候選；Paper11 沒有證據可換掉 FULL；E-LAYER B6 在 SMD 為 harm。 |
| Stage 2 | 有逐 candidate、VLM editing 與成本對帳。 | Stage 1 AP 增益可能伴隨更差候選與 pooled F1；沒有實驗證明這些 Stage 1 變動能帶來端到端 VLM4TS 增益。 |

來源：[`EVIDENCE_MAP.md` §1–§3](../../../../paper/EVIDENCE_MAP.md)；[`E_EXPAND_RESULT.md` §2–§5](../../../../vlm4ts_o1_temporal_scale/e_expand/E_EXPAND_RESULT.md)；[`PAPER11_THREE_TRACKS_SYNTHESIS.md` §0–§3](../../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md)；逐列來源與狀態見歷史總表。

#### 【推論】

- 可用證據最適合支撐「ViT4TS／OEWK 在某些情境異常族有增量、且存在明確失敗邊界」的分析型論文，不足以支持「視覺方法全面優於 TSAD」或「融合普遍改善」。
- 正向結果分屬不同 estimand：FIXED 修的是 renderer alignment；E-ENC 控制 encoder；OEWK 改 memory；G1 改窗口。不能把它們加總成單一效應。

### 2.2 對齊修復、評估與 Stage 2 是否是主要瓶頸？

#### 【事實】

- E1 稽核指出 VLM4TS repo 的 pair-counting 與 Orion per-truth event counting 不同；Art 上 B 的 repo F1-max 看似改善，但 Orion unweighted 的事件層級 F1 沒改善。原論文 11 格中 10 格重現，A4 例外。[`EVIDENCE_MAP.md` §2.1](../../../../paper/EVIDENCE_MAP.md)
- E-CONFIRM 對 A4 的 FIXED raw AP 修復通過，但 A4 causal M2 下降；E-ALIGN 及 E-CONFIRM 結果分開記載，見 [`evidence_rows_O1.csv`](../../../../paper/appendix/evidence_rows_O1.csv) O1-04～O1-06。
- i38 在 A3 w240：FIXED 相對 ORIG 的 raw AP +0.05，但命中事件 280→273、FP 28→44、Orion F1 0.449→0.435；w28 的 raw AP +0.1828 同時命中 101→88、FP 48→63、F1 0.555→0.481。i40 的 lag compensation 在 w28 進一步降 F1 至 0.279。[`evidence_rows_Stage2.csv`](../../../../paper/appendix/evidence_rows_Stage2.csv) S2-01、S2-05。
- 12 序列的小型 Stage 2 試驗中，A3 的 no-VLM Stage-1 F1 0.526，高於 i42 的三個 VLM arm 0.468／0.474／0.500；i44 A3 替代模型也在固定 α 的結果低於 Stage 1。i48 GPT-4o A3 CODE 0.610／0.500／0.417，與 Stage 1 0.612／0.519／0.444 相近或較低。[同表] S2-07、S2-10、S2-17、S2-22。

#### 【推論】

- raw ranking、平滑後排序、候選生成、事件配對及 VLM edit 是不同層級；只改善 raw AP 不保證提升告警 recall、FP、F1 或事件定位。
- Stage 2 的有效性目前是未建立，不是已證明無效；樣本僅 12 條，且模型、prompt、候選政策有多種限制。若研究端到端品質，必須另報 no-VLM Stage-1 baseline 和正確事件計數規則。

### 2.3 CLIP 預訓練表徵有沒有獨立增量？

#### 【事實】

- E-ENC 使用家族 hash-held-out Z，84 條有效序列；C1 FIXED−PIX +0.140（family cluster bootstrap 95% CI [+0.042,+0.282]），sequence bootstrap [+0.079,+0.205]；FIXED−RVIT +0.132。C2 FIXED−SubPCA_S240 +0.012 [−0.104,+0.190]；C3 FIXED−SubPCA −0.028 [−0.149,+0.121]。[`E_ENC_RESULT.md` §1–§3](../../../../vlm4ts_o1_temporal_scale/e_enc/E_ENC_RESULT.md)
- Z 有精確重複：85 個檔案中 14 個冗餘檔都在 Exathlon；有效序列 84 條對應 70 種內容。事後去重 C1 為 +0.180 [0.066,0.290]，但此為事後敏感度，不取代預註冊 C1。[同檔 §補充 1]
- E-EXPAND X（188 條）整體 VUS FIXED 0.459，MP 0.260、SubPCA 0.334、DIFF 0.175；但 Q1 沒有任何分層勝過全部基線。12 家族中 FIXED 是 4 族的最佳臂；MP 於 UCR／MGAB／Power 最佳，SubPCA 於 OPPORTUNITY／SWaT，TimesFM 於 Stock，ROLMAD 於 TAO，IForest 於 SED。[`E_EXPAND_RESULT.md` §2–§3](../../../../vlm4ts_o1_temporal_scale/e_expand/E_EXPAND_RESULT.md)
- 本次 X per-series 重算：FIXED−MP 平均 +0.1988，123 勝／65 負；但 UCR 70 條平均 −0.1142（25 勝／45 負），WSD 20 條 +0.6659（20／0），MGAB 8 條 −0.2837（0／8），SED 2 條 −0.6356（0／2）。逐家族 n 很不均衡；完整配對數見 [`per_series_group_recompute.csv`](per_series_group_recompute.csv)。
- Q-B 的 protocol-matched line A：FP−A16_RAW +0.137（97.5% CI [+0.064,+0.222]）；native numeric line B：INC−B240_RAW +0.096（99.17% CI [+0.025,+0.163]），但 7-benchmark cluster 敏感度跨 0。資料不含 ≤16 點事件；事後挑出的 A240_RAW 在總體 VUS 上追平 INC（0.568 vs 0.572，差 +0.004、CI 跨 0），同時定位／EVT 較差。[`QB_RESULT.md` §1–§2](../../../../qb_numeric_baseline_2026_11_21/QB_RESULT.md)

#### 【推論】

- E-ENC 支持「CLIP 預訓練表示相對這幾種固定控制有增益」，不支持「CLIP 必要」或「比所有非視覺表示都好」。PIX、RAWV 與 CLIP 維度不同；RVIT 才是同架構／維度控制。
- E-EXPAND 與 Q-B 都顯示彙總 VUS 可能掩蓋事件命中、事件內定位及 family 異質性；判斷增量時需固定資料、記憶規則、輸入長度和事件指標契約。

### 2.4 OEWK 的 memory 增量及機制是什麼？

#### 【事實】

- P3 封存 estimand 是 `AP_k3_ovl (OEWK) − M0`，TSB-AD VUS-PR，sequence-disjoint within family；UCR 82 條 +0.2901、97.5% cluster CI [+0.2177,+0.3650]、73 勝／6 負／3 平，`MEMORY_GAIN_CONFIRMED`。WSD 79 條 +0.0203、CI [−0.0323,+0.0757]、36／39／4，`MEMORY_GAIN_INCONCLUSIVE`。[`P3_RESULT.md` §0；`P2_PROTOCOL.md` §1–§4](../../../../vlm4ts_o1_temporal_scale/mm/p3_holdout_run/P3_RESULT.md)
- UCR OEWK−MP +0.0875；封存 S3 的 95% CI [+0.0041,+0.1724]，但 97.5% 敏感度 CI [−0.0087,+0.1853] 含 0。WSD 的預註冊必比對象 POLY：OEWK−POLY +0.2612（97.5% CI [+0.1685,+0.3533]），但 M0−POLY 已 +0.241。WSD macro VUS：AP_med_self 0.663、OEWK 0.646、M0 0.626；不得把打敗 POLY 誤寫成 OEWK memory 增量。[`P3_RESULT.md` §0]
- P3 新的逐序列重算：UCR OEWK−MP 44 勝／37 負／1 平；WSD 79 勝／0 負。UCR 的 OEWK 與 MP per-series score 相關 Pearson 0.394、Spearman 0.396；WSD Spearman 0.630。這些是描述性，不是封存檢定。
- 在已讀 NAB／A3，RXF 的 cardinality-matched 遠距隨機排除對照支持時間排除差異：AP_k3_ovl−RXF_k3 +0.0263 [0.0104,0.0438]；RXF_k3−AP_k3_self +0.0013 [−0.0012,0.0046]。但這只是所測資料與比較臂的機制歸因，且 exclusion zone 有 Matrix Profile 等先例。[`RXF_RESULT.md` §0–§5](../../../../vlm4ts_o1_temporal_scale/mm/rxf/RXF_RESULT.md)
- P1 合成 masking 壓力下 k3−k1 +0.0685 [0.0357,0.1046]；但 R=1 時 k3−k1 −0.015，長／高重複情境下 M0／median 也可能較好。[`EVIDENCE_MAP.md` O1-42；`evidence_rows_MM_E.csv` MM-09](../../../../paper/EVIDENCE_MAP.md)

#### 【推論】

- P3 是最強的真實資料 memory 證據，但外部效度限於 UCR family 內；WSD 不支持相同方向的主要增量。UCR 的正向結果也不能倒推「k3 一定最好」：UCR S2 的 k3−k1 為 −0.0328 [−0.0470,−0.0206]，k1 較好；WSD 則是 k3 較好。
- 「大部分增量是排除重疊造成」只適用 RXF 那組已讀資料及固定 arms；不能寫成普遍的因果比例或新穎性主張。

### 2.5 時間尺度、週期與 label-free 分層能否解釋成功／失敗？

#### 【事實】

- G1 confirm：A3 固定 80 條，w28−w240 raw AP +0.2451，95% paired bootstrap CI [+0.2229,+0.2656]，77/80 為正。NAB guardrail：Art −0.0984、AdEx −0.1633；兩組均觸發 harm。兩個設定同時改了窗長、上下文、像素密度及視窗數。[`G1_CONFIRM_RESULT.md` §2、§4](../../../../vlm4ts_o1_temporal_scale/g1/results_confirm/G1_CONFIRM_RESULT.md)；[`G1_NAB_RESULT.md` §1–§3](../../../../vlm4ts_o1_temporal_scale/g1/results_nab/G1_NAB_RESULT.md)
- SYN-1 在合成背景、固定 window=100、10 個 seed 的設計中：真週期效應 PER_LOW（SEASLOW−PERSLOW）−0.144 [−0.183,−0.108]，`H-PER=CONTRADICTED`；PER_HIGH −0.001 [−0.081,0.078]。持續性只在非週期低粗糙背景擴大 CLIP 對 SubPCA 優勢。[`SYN1_RESULT.md` §1–§3](../../../../vlm4ts_o1_temporal_scale/syn1/SYN1_RESULT.md)
- 本次 label-free 特徵檢查中，從原始 E-EXPAND X 值以 TSB-AD `find_length_rank(rank=1)` 算出的 window 在 188/188 條與 per-series CSV 的 `vus_win` 完全一致；rank-1 週期候選範圍 6–288，median=97，等於 125 的比例 26.6%。[計算及 hash：`eexpand_X_feature_manifest.json`、`feature_analysis_manifest.json`](eexpand_X_feature_manifest.json)
- rank-1 window 與 `FIXED−MP` 差值的 pooled Spearman ρ = −0.173；family mean-center 後 Pearson r = −0.248。`level_jump_over_iqr` 對同一差值的 pooled Spearman ρ = +0.521，但 family mean-center 後 Pearson r = +0.100。沒有 CI／p 值／多重比較調整，且家族樣本數從 1 到 70 不等。[`eexpand_X_feature_associations.csv`](eexpand_X_feature_associations.csv)
- Paper11 的 H-DIL 三個事前分層方向符合規則，但事後檢查發現 POINT 282 條全來自 Yahoo、LONG 121 條中 116 條來自 NAB／NASA；唯一四層齊全的 A1 內部並未重現原方向。label-free L/P 分數比亦呈跨 benchmark 方向不一致。[`PAPER11_SCALE_P0_RESULT.md` §4–§5](../../../../vlm4ts_o1_temporal_scale/paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md)

#### 【推論】

- A3 的短窗增益是真實的 within-A3 對比，但「每點像素數」不能從 G1 單獨辨識；固定短窗有 NAB 長事件負面 guardrail。
- 合成反事實讓泛化的「週期性帶來 CLIP 優勢」假說被否證；真實 X 的 label-free 關聯只適合作為候選特徵。特別是 level-jump 的 pooled 關聯在 family-center 後明顯變小，符合 family/source 混淆警訊。
- 現有證據不足以支持通用的 label-free scale router。既有 E-HYB 的 κ 方向錯、Paper11 的 L/P 比為 Simpson 型相關；後續若以新的 period/dynamics 指標路由，必須先做 family-disjoint 的前瞻測試。

### 2.6 融合是否能兼得點異常與長情境事件？

#### 【事實】

- Paper11 SCALE：P_ONLY−FULL −0.0119（Holm p=0.0576，主判定 NS）、L_ONLY−FULL −0.0151（NS）、M_ONLY−FULL −0.0187（HARM）。`FUSION_BASELINE_RETAINED` 僅表示沒有單尺度在 11 組等權主目標上取代 FULL，不等同 FULL 優於各臂或等效。[`PAPER11_SCALE_P0_RESULT.md` §0–§3](../../../../vlm4ts_o1_temporal_scale/paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md)
- H-DIL 雖按預設門檻得到 `DIL_CONSISTENT`，來源與事件層高度重疊；事後 status 限縮為 `DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED`。未提出 adaptive fusion。
- E-HYB Stage A 六組沒有任何候選達成「每組 ΔVUS ≥ −0.02」非劣條件。H_max 在 A3 +0.376、A4 +0.349，但 NABDEV −0.072、NABU −0.106、ELB_SMD −0.076；κ 在 A3 中位 1.71、SMD 7.79，gate 方向錯。[`E_HYB_A_RESULT.md` §1–§3](../../../../vlm4ts_o1_temporal_scale/ehyb/resultsA/E_HYB_A_RESULT.md)
- Q-BF 固定 16+240 原始值排名融合：MIX−INC VUS −0.1429（98.33% CI [−0.2202,−0.0715]）、Point AP −0.1308、EVT −0.0345；事件內定位差 −0.092（95% CI [−0.167,−0.019]）。[`FUSION_RESULT.md` §2–§6](../../../../qbf_numeric_fusion_2026_11_22/FUSION_RESULT.md)

#### 【推論】

- 在已測條件下，專家表現互補不代表固定融合能保留各臂強項。現有資料支持「不宣稱泛用融合／不建立自適應路由」，而不是「任何融合都不可能」。

### 2.7 UCR／WSD 為何不同？哪些假說可被區分？

#### 【事實】

- P3 是 family 內 sequence-disjoint：UCR 82 條跨 Medical／Facility／HumanActivity；WSD 79 條單一 WebService domain。UCR OEWK−M0 通過主要判定，WSD CI 含 0；WSD 的 AP_med_self macro 0.663 高於 OEWK 0.646。[`P2_PROTOCOL.md` §1–§4、`P3_RESULT.md` §0](../../../../vlm4ts_o1_temporal_scale/mm/p3_holdout_run/P2_PROTOCOL.md)
- 本次 per-series 描述：UCR 中位長度 30,000、事件數中位 1；WSD 中位長度 18,236、事件數中位 4。OEWK 對 MP 的均值差在 UCR +0.0875、WSD +0.6215；但 WSD MP macro VUS 本身僅 0.0249，不能把此比較替代主要的 OEWK−M0 對比。[`per_series_key_checks.csv`](per_series_key_checks.csv)、[`per_series_group_recompute.csv`](per_series_group_recompute.csv)
- E-EXPAND 的已讀 UCR Eva（70 條）與 P3 的 sequence-disjoint UCR（82 條）是不同樣本／切分：E-EXPAND X 的 FIXED−MP 均值 −0.1142、25/70 勝；不能把它與 P3 的 OEWK−M0 +0.2901 視為同一 estimand 或互相矛盾。
- P0 的來源對照標為 `UNTRUSTED`；UCR train marker 與 UCR 資料來源一致率僅 0.0088，採用內容群集而非來源識別。`EVIDENCE_MAP.md` 指出 UCR／WSD 已無經稽核的剩餘乾淨序列。[`EVIDENCE_MAP.md` O1-42、MM-08、§3](../../../../paper/EVIDENCE_MAP.md)

#### 【推論】

- 目前可確定的是 family 結果不同，不能確定差異由 domain、事件數、序列長度、資料標記來源或記憶行為中的哪一項造成。P3 不能外推成「新 family 泛化」。

#### 【假說】可區分、但尚未授權的後續問題

| 假說 | 若成立的可觀察結果 | 與競爭解釋的區別 | 現況／必要限制 |
|---|---|---|---|
| H-MEM：點異常弱點主要在共享的記憶協定，不是視覺表示 | 固定 OEWK memory、同時間格時，raw numeric patch 與 CLIP 在 A3/A4 接近；兩者都輸 DIFF。 | H-VIS 預測同記憶規則下，numeric representation 顯著優於 CLIP 並接近 DIFF。 | Paper11 的 Q-B 已定義 label-free score-similarity gate，尚未執行；需凍結對比，既有 Yahoo 只能探索。見 [`PAPER11_THREE_TRACKS_SYNTHESIS.md` §5 Q-B](../../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md)。 |
| H-PXD：w28 的點異常改善源自每點像素密度，而非縮短時間上下文 | 固定時間上下文 240、memory、readout，只提高畫布寬度後，A3 M1 上升而 NAB/NASA VUS 不越過預設 harm 邊界。 | 若固定上下文的高像素密度不重現 w28 增益，或同樣傷害 NAB，則「上下文／表徵 OOD」解釋較強。 | Paper11 的 Q-A/G-A0 仍是提案；需重新 encode、目前沒有未曝光 family 可做確認，未獲授權。 |
| H-PER-REAL：週期／局部持續性可作跨 family 適用訊號 | 預先固定的 label-free ACF/動態指標在 family-disjoint 驗證中，仍能預測不同方法的配對差。 | 若只有 pooled 關聯、family-center 或 leave-one-family-out 後消失，則是資料來源混淆。 | 本次 rank-1 window 對 FIXED−MP 僅弱相關；SYN-1 已反駁「週期普遍擴大 CLIP 優勢」。沒有乾淨 family，不能用已讀 X 再選門檻。 |

以上假說是辨識設計，不是實驗授權或已支持主張。Paper11 文件明確將 Q-A、Q-B 標為未授權提案；截至本報告沒有新 encode。

## 3. 主要證據與來源清單

| 主題 | 來源 |
|---|---|
| 歷史總覽與讀資料帳 | [`EVIDENCE_MAP.md`](../../../../paper/EVIDENCE_MAP.md) |
| 103 列完整證據 | [`historical_experiment_inventory.csv`](historical_experiment_inventory.csv)；Markdown 摘表 [`historical_experiment_inventory.md`](historical_experiment_inventory.md) |
| E-EXPAND／E-ENC | [`E_EXPAND_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/e_expand/E_EXPAND_RESULT.md)、[`E_ENC_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/e_enc/E_ENC_RESULT.md) |
| Memory／P3／RXF | [`P2_PROTOCOL.md`](../../../../vlm4ts_o1_temporal_scale/mm/p3_holdout_run/P2_PROTOCOL.md)、[`P3_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/mm/p3_holdout_run/P3_RESULT.md)、[`RXF_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/mm/rxf/RXF_RESULT.md) |
| Scale／合成對照 | [`G1_CONFIRM_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/g1/results_confirm/G1_CONFIRM_RESULT.md)、[`G1_NAB_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/g1/results_nab/G1_NAB_RESULT.md)、[`SYN1_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/syn1/SYN1_RESULT.md) |
| 融合／新假說 | [`PAPER11_THREE_TRACKS_SYNTHESIS.md`](../../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md)、[`E_HYB_A_RESULT.md`](../../../../vlm4ts_o1_temporal_scale/ehyb/resultsA/E_HYB_A_RESULT.md)、[`FUSION_RESULT.md`](../../../../qbf_numeric_fusion_2026_11_22/FUSION_RESULT.md) |
| Stage 2 | [`evidence_rows_Stage2.csv`](../../../../paper/appendix/evidence_rows_Stage2.csv) S2-01～S2-23 |

## 4. 檔案與重放

- `python3 recompute_per_series.py`：重算已提交 per-series CSV 的配對均值、分組勝負、極端序列及 key checks。
- `python3 analyze_label_free_features.py`：重跑 label-free X 特徵與已提交 VUS 結果的描述性關聯。
- `python3 build_evidence_inventory.py`：從三份 evidence rows CSV 重建 103 列歷史總表。
- label-free 原始訊號特徵在核准遠端 CPU 環境執行：`remote_label_free_features.py`。遠端只寫 `~/core2612/S4_HIST_O1/`；本機輸出與 manifests 位於本目錄。
- 重放需輸入檔仍在相同 repo 路徑；每支程式及輸入／輸出 SHA-256 與套件版本分別記錄於 `recompute_manifest.json`、`feature_analysis_manifest.json`、`evidence_inventory_manifest.json`、`eexpand_X_feature_manifest.json`。
