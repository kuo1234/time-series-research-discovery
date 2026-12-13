# ViT4TS／VLM4TS 歷史研究回顧：結果、失效機制與可重評方向

## 摘要

- 歷史證據不支持一個跨事件族通用的「更好 ViT4TS」；支持的是依異常尺度、共存情境與評估端點而變的能力邊界。
- 最強的受控短事件機制證據指向 patch 的時間支援：合成確認夾具上縮短每 token 的時間跨度大幅改善點 AP，但不等於新方法，也不是所有異常都變好。
- 強事件旁的 halo 另有機制：固定 renderer 反事實顯示 query-side 視窗脈絡是主因；全域 min–max 壓縮反而壓低遠背景，reference 污染較小。
- 簡單數值 kNN／差分常在短點異常勝出；ViT4TS 在部分長事件、情境型資料的排序／覆蓋仍有範圍價值，但不同資料來源並不一致。
- OEWK 相對 FIXED 的增量可重現，卻是已知記憶原語的組合，不應和 ORIG→FIXED 修正或新演算法混為一談。
- tile、readout、融合、相位記憶、門檻轉移、跨層轉換等多條候選已因簡單基線、錯誤歸因、守衛損失或不可識別而停止。
- 凍結 CLIP adapter 的最新結果留下頻率型合成事件的有限訊號；WS 弱定位的預登記安全規則仍未通過，沒有真實頻率異常的來源獨立驗證。
- 建議論文主軸採「記憶與渲染管線的受控分析＋清楚的適用邊界」，而非宣稱單一新架構；後續最多聚焦少數可否證問題。

---

## 1. 範圍、證據分級與資料口徑

這份回顧整合主線報告、結果檔、append-only 勘誤，以及 PR／Reviewer 對估計量、程式與結論的修正。它不把「研究者曾看過的 held-out」當成未曝光確認，也不因為一輪停止就推論整個研究方向已被證偽。

本文使用以下口徑：

1. **合成 DEV／fixture**：人工生成的 AR、季節、準週期、頻率、點異常等資料；能識別特定受控機制，但不是自然資料泛化。
2. **新 seed／新 namespace held-out**：如 #99 H1/H2/H3。可檢查同生成器族的新樣本遷移；若生成器家族與監督概念相近，不等於跨機制或跨資料來源確認。
3. **已曝光真實 benchmark**：NAB、NASA、Yahoo 等仍可做歷史重放，但不能稱 blind confirmation。Yahoo A3/A4 是合成 benchmark，不是自然工業資料；NAB 半合成注入也須和自然異常分開。
4. **來源內部保留集**：例如 E-READ 的 DEV/HOLD 是同資料族內切分，不是來源獨立；「held-out」只代表該輪候選選擇程序上的保留。
5. **指標不可互換**：VUS-PR、精確點 AP、弱事件 local AP、事件 AUC／recall、強事件 coverage、實測 point FAR、false episodes 回答不同問題。特別是名目 threshold 相同不代表各臂實測 FAR 相同；matched-FP/FAR oracle 用到測試標籤，只能診斷，不能當部署結果。

主要資料界線可從 [Paper11 三軌綜整](../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md)、[Q-B 結果](../../../qb_numeric_baseline_2026_11_21/QB_RESULT.md)、[#99 P3 結果](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_RESULTS.md)、[#101 R6-B README](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/README.md) 與 [#103 I1 README](https://github.com/kuo1234/time-series-research-discovery/blob/9f23b91/research/i102_temporal_evidence_attribution_2026_12_01/README.md) 核對。

### 核心歷史證據路徑

| 證據群 | 主材料 |
|---|---|
| E-CAUSE、patch 時間支援 | `research/ecause_2026_11_14/ECAUSE_REPORT.md`；`research/ecause_2026_11_14/audits/` |
| E-READ／E-FRAME、局部資訊帳目 | `research/independent_review_2026_11_14/INDEPENDENT_REVIEW.md`；`research/independent_review_2026_11_14/eread/` |
| Paper11 memory／scale／centering | `research/paper/PAPER11_THREE_TRACKS_SYNTHESIS.md` 及該文列出的結果／勘誤 |
| Q-B／Q-BF | `research/qb_numeric_baseline_2026_11_21/QB_RESULT.md`；`research/qbf_numeric_fusion_2026_11_22/RESEARCH_DECISION.md` |
| 弱異常救援 #95 | [PR #95 Phase 2 RESULTS.md @ `7affc7d`](https://github.com/kuo1234/time-series-research-discovery/blob/7affc7d8f179b61f20b0818812f8fb4d30b0a83f/research/i94_weak_anomaly_rescue_2026_11_27/phase2/RESULTS.md)；[#95 Reviewer](https://github.com/kuo1234/time-series-research-discovery/pull/95) |
| 時間精緻化 #97 | `research/i96_r1_temporal_refinement_2026_11_27/RESULTS.md`；`reviews/R1_REVIEW_ERRATUM_1.md`；`reviews/R1_REVIEW_ERRATUM_2.md` |
| 時頻／adapter #99 | [README](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/README.md)、[P2](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p2/P2_RESULTS.md)、[P3](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_RESULTS.md)、各 reviewer erratum |
| calibration shift #101 | [README](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/README.md)；[R6B Reviewer Erratum 1](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/reviews/R6B_REVIEW_ERRATUM_1.md) |
| halo 歸因 #103 | [README](https://github.com/kuo1234/time-series-research-discovery/blob/9f23b91/research/i102_temporal_evidence_attribution_2026_12_01/README.md)；`PROTOCOL_I1.md`；PR #103 Owner／Reviewer 討論 |
| 跨路線探索 #87/#90 | `research/cross_paradigm_discovery_2026_11_23/`；`research/crosslayer_transform_review_2026_11_21/05_RESEARCH_DECISION.md` |
| CPD／相位密度 | `research/cpd_conditional_phase_density/CPD_P0_REVIEW_ERRATUM_20261112.md` |

---

## 2. 全歷史路線盤點

### 2.1 記憶、深度與尺度：從「修好基線」走到「局部資訊帳目」

**記憶增量存在，但範圍與新穎性須分開。** Paper11 的 OEWK−FIXED 為 VUS-PR **+0.0681 [0.0475, 0.0902]**，是 11 組 benchmark 等權、6 組 gain／5 組 inconclusive 的探索性結果；對比對象是 FIXED／M0，不是 ORIG。ORIG→FIXED 的程式修正另有 **+0.0235 [0.017, 0.030]**；把兩者合稱一個增量（+0.0916）沒有獨立 CI。OEWK 的 all-pairs／排除重疊原語均有既有方法先例。較強的範圍內確認是 UCR family 內 OEWK−M0 **+0.2901 [0.2177, 0.3650]**，但不能替代跨 family 確認。見 [Paper11 §0、§2](../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md)。

Centering、單尺度、adaptive fusion 的負結果不支持「C 或 P/L/M 有普遍最佳配置」：C 在 Paper11 P1 為 inconclusive，未計過 C 的 5 組上 **−0.0429 [−0.0630, −0.0229]**；scale ablation 沒有單尺度整體勝 FULL；依 ground-truth 分層的事件長度效果又與來源混雜，label-free 路由訊號未成立。這些停止適用於已測運算子與資料，不等於證明其他尺度／融合皆無效。見 [Paper11 §1、§3](../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md) 與其中列出的 Paper11-C／MA-P0／Scale 勘誤。

**E-READ 找到被深度／尺度讀出弱化的局部訊號，但不能稱為盲測發現。** 在 Yahoo A3+A4 的內部保留集，B6＋P 對現行 LMP 的 VUS-PR 為 **+0.160 [0.136, 0.186]**；其他 9 組 guard 為 **−0.066 [−0.092, −0.040]**。列／縫合讀出替換與末段注意力手術沒有救回表現。這是同資料族內部拆解，而且 B6、P-only 各自已有先前訊號；應寫成「局部資訊在凍結 CLIP 中可被某些讀出取用」，不是新獨立表徵或來源泛化。見 [INDEPENDENT_REVIEW.md §0、§5](../../../independent_review_2026_11_14/INDEPENDENT_REVIEW.md)。

### 2.2 E-CAUSE：短事件的 patch 支援證據強，方法外推弱

E-CAUSE 是歷史上最乾淨的時間尺度因子實驗之一：在受控合成 fixture 的高幅 1–4 點情境中，時間軸放大、令 token 名義時間支援由 16 點縮至 4 點的跨度對比，確認種子點 AP **+0.450 [0.429, 0.472]**，30/30 base 同方向；固定跨度只提高像素密度沒有增益。單純縮短視窗反而 **−0.134 [−0.149, −0.119]**。這支持「一個 token 覆蓋太多點會稀釋局部證據／定位」而非「提高 dpi 自然改善」。見 [ECAUSE_REPORT.md §0、§3](../../../ecause_2026_11_14/ECAUSE_REPORT.md)。

但同一報告也限定：短 tile 不是新方法；14 種事件中 10 種明確被簡單數值 kNN 取代、3 種無法區分，僅精確標籤 AP 的 4 點時間反轉例未被取代。Reviewer／獨立審計指出，主要 C→U 對比還改變了畫布佔用（C 留 3/4 空白、U 把內容放大），跨度與事件 token 數／記憶單元也綁定；因此「有效時間支援是此受控路徑的主因」比「純 patch-span 因果已無混淆」更準確。合成確認 seed 只確認此生成器／實驗幾何，不是自然資料上的效能承諾。見 [ECAUSE_REPORT.md §4、§6](../../../ecause_2026_11_14/ECAUSE_REPORT.md)。

### 2.3 數值基線與「Frozen CLIP 是否有獨立價值」

Q-B 在 65 條已曝光、非 Yahoo 序列（109 事件、最短 17 點）上，事前規則支持 frozen CLIP 在指定長事件範圍內有 VUS／AP 層級的範圍價值；但逐事件 AUC 上，INC 不優於短 m 數值 kNN／DIFF／Chronos。事後選出的 A240_RAW 在總 VUS 上和 INC 幾乎持平，CI 寬，但事件偵測與定位差。這不是點異常的證據：資料根本沒有 ≤16 點事件。見 [QB_RESULT.md §1–§3](../../../qb_numeric_baseline_2026_11_21/QB_RESULT.md)。

Q-BF 接著只檢驗一個封存候選：A16_RAW 與 A240_RAW 的固定 50/50 rank 平均。它在 VUS、點 AP、EVT 與定位上都輸 INC，且僅落在兩個單臂中間；Reviewer 正確限縮為「這一個運算子失敗」，不推論所有局部＋窗口融合或 CLIP 必要。見 [Q-BF RESEARCH_DECISION.md](../../../qbf_numeric_fusion_2026_11_22/RESEARCH_DECISION.md) 與 [FUSION_RESULT.md](../../../qbf_numeric_fusion_2026_11_22/FUSION_RESULT.md)。

Paper11／Q-B／E-CAUSE／後續 Yahoo 重放共同呈現的穩定警訊，是點狀、短時異常時簡單值域方法（raw subsequence kNN、DIFF、Chronos）常勝過視覺路徑；但這不是「數值法總體勝」：NAB／NASA 等長事件、情境組的排序形狀又可能由 LMP 提供。數值＋視覺融合會受事件族、警報片段與門檻校準牽動，不能只用一個等權均值宣稱互補。

### 2.4 弱異常救援、tile／JOINT／decoder：方向有訊號，公平對照縮小了主張

#95 Phase 2 的 RS_SOFT/OEWKg 相對 D1_SAFE/OEWK，DEV 弱局部 AP **+0.0816 [0.0412, 0.1205]**，但 halo AP **−0.0685**、強事件 masked AP **−0.0361**、joint recall **−0.1167**；366 條自然序列的所有真實事件 AP 也有損失（相對 D1_SAFE/OEWK **−0.0407 [−0.0634, −0.0173]**）。Reviewer 接受「局部恢復存在」，但停止候選，並指出標籤定義的正常門檻、masked AP 與標準 point AP 的口徑不同，長事件／normal-reference 污染原因未識別。這是局部尺度／讀出取捨，不是已解決的強弱共存問題。見 [PR #95 Phase 2 RESULTS.md @7affc7d](https://github.com/kuo1234/time-series-research-discovery/blob/7affc7d8f179b61f20b0818812f8fb4d30b0a83f/research/i94_weak_anomaly_rescue_2026_11_27/phase2/RESULTS.md) 與 [PR #95 Reviewer](https://github.com/kuo1234/time-series-research-discovery/pull/95)。

#97 在 #94 的 30-base 合成 DEV 上觀察到 JOINT 相對 BASE_P 的弱局部 AP **+0.0535**、VUS **+0.0587**，但強覆蓋 **−0.1053**。較公平的 ZFUSE_P 對照把弱局部 AP 差縮至 **+0.0057 [0.0019, 0.0094]**，真實三 benchmark macro VUS 差 **+0.0043 [−0.0033, 0.0124]**。P1 後續算術勘誤再證明 `INDEP_VIEW` V 格點逐值等於 TINT 與 TILE 兩支 OEWK 格點的平均；「保留全局＋tile 聯合表徵／共同記憶」是錯誤解讀，增益主要是融合位置與尺度選擇。matched-FAR 後 recall/coverage 又改變，說明不同門檻實測 FAR 不能混比。見 [R1 P0 勘誤](../../../i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_1.md)、[R1 勘誤 2](../../../i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_2.md)。

R1 的 decoder、超取樣 stride、插值與 JBU 控制沒有建立可凍結候選：部分 raw guide／coarse token 的條件增量方向會隨指標變化；guide 來自 OWN 畫布，不是獨立 raw-scale 路徑；JBU 有數值權重下溢／全零 cell，穩定版權重修正並不等於模型收益已重驗證。原文「P-only／global＋tile 保留能力」和實際 LMP／score fusion、操作點需拆開。見 [#97 RESULTS.md](../../../i96_r1_temporal_refinement_2026_11_27/RESULTS.md)、[Reviewer 勘誤 1](../../../i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_1.md)、[勘誤 2](../../../i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_2.md)。

### 2.5 #99 時頻路線與特徵層 adapter：由 no-go 變成狹義頻率線索，仍未形成安全替代

先前純數值／Haar 實驗顯示，Yahoo A3/A4 的高增量多數可由差分解釋；NAB 上融合反而低於原 LMP。固定 Haar 情境閘門在弱事件位置幾乎關閉 Haar，因此其負結果不能當「CLIP×local 分支交互被反證」。P1 adapter 的 BURST 增量小樣本且邊界敏感，也被事後 STFT 簡單融合涵蓋。這些結論停止的是已測 Haar gate／wavelet guide 設定，不是所有時頻資訊。

P2 找到 P1 adapter 的失效來源：殘差有 71–95% 是整個 view 共用的偏移，訓練梯度約 70% 由長 FQT 事件主導；強事件旁弱事件的負遷移在訓練生成器 validation 已存在。事件平衡＋共模移除／距離保持後，H1-WS 相對 P1 adapter 弱局部 AP **+0.172 [0.123, 0.213]**，但仍比原 ViT4TS **−0.095 [−0.171, −0.006]**。H2-FREQ 相對 LMP 的 VUS **+0.142 [0.085, 0.204]**，且勝過當輪指定的數值／STFT 融合；這是同類合成監督遷移，不是 zero-shot。Morlet guide 在 H1-WS、FREQ、PHASE 負向，故停止已測 guide adapter。見 [#99 P2 結果 §0–§3](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p2/P2_RESULTS.md) 與 [P2 勘誤](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/erratum_p2/P2_ERRATUM_P3.md)。

P3 將訓練／驗證讀出對齊至 LMP，讀出分解支持 L/M 池化是 P-scale adapter 殘留 WS 退步的一個可修正部分。新 seed H3 上，R4@0.75 相對 P-scale A4 弱局部 AP **+0.084 [0.052, 0.119]**；相對原 LMP，WS VUS **−0.002 [−0.008, 0.003]**、weak local AP **−0.022 [−0.066, 0.019]**，預登記 safety 下界仍未過。FREQ 與細微頻率比外推 FREQX 的 VUS 分別 **+0.157 [0.087, 0.226]**、**+0.155 [0.087, 0.214]**，勝過自建數值／STFT／頻譜控制；BURST 沒有增量。H3 是新 seed 而非真實頻率 benchmark，且訓練和評估仍是合成事件家族。最適合表述為「frozen CLIP、synthetic-supervised adapter 的頻率型排序增量線索；非安全替代、非真實異常確認」。見 [#99 P3 結果 §0、§3、§5](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_RESULTS.md) 與 [PR #99 Reviewer／Owner P3 討論](https://github.com/kuo1234/time-series-research-discovery/pull/99)。

### 2.6 門檻與 halo：從序列層級校準停止，轉到局部視窗機制

R6-B 在 30 個已曝光 DEV base 上發現，名目 1% threshold 下 LMP 的 WS ±8 外 FAR **4.84%**，其中多數誤報落在強事件 ±240 的 halo；但遠背景 FAR 幾乎為零，背景分位數相對同位置 N0 下降。原先「min–max 是 halo 原因」與「遠背景壓低只在 min–max」被 Reviewer 限縮：FIX0、RS_SOFT、長窗數值 scorer 仍有 halo，且不同 scorer 改變 memory／reference／projection。修正 fold 契約後，c1 ratio_q LOBO MAE 比由 **0.844** 改為 **0.838**，24/30 base 優於訓練均值常數，但未過事前識別 gate；18 種臂／α／目標組合仍全部 `NOT_IDENTIFIED`。這代表目前 scalar τ(c) 候選不適用，不代表代理毫無資訊或所有序列級校準不可能。見 [#101 R6-B README](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/README.md) 與 [Reviewer Erratum 1](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/reviews/R6B_REVIEW_ERRATUM_1.md)。

#103 I1 以固定 renderer 事件移除反事實補足因果歸因。在 LMP_OEWK H1 區域，原 halo +5.03 個 N0-IQR 可分解為 renderer −1.34、query context **+6.41**、reference +0.08、交互 −0.12；Q 在 6/6 base 同號，reference 為次要。H1–H3 的 query 項仍為正，與先前同時間點 DiD 相符。強事件共存時 weak hit 上升（W 0.33→SAME 0.92），但局部對比由 4.05 降到 2.27；「弱 recall 看似改善」可由 halo context 加分造成。結果限 6 個已曝光合成 base。它識別的是 query-side 視窗脈絡，不是把 CLIP attention 與 L/M pooling 拆開的純 attention 因果。見 [#103 README §2.1–§2.6](https://github.com/kuo1234/time-series-research-discovery/blob/9f23b91/research/i102_temporal_evidence_attribution_2026_12_01/README.md)、[I1 protocol](https://github.com/kuo1234/time-series-research-discovery/blob/9f23b91/research/i102_temporal_evidence_attribution_2026_12_01/PROTOCOL_I1.md)。

### 2.7 其他方法分支：停止結論以已測變體為限

- **PPM／PXE／CPD 相位記憶**：PPM 在 Stage A 多群組相對 M0 有提升，但其「phase increment」對 APk3_ovl 的差異因來源而異，NABU 為負；TELCO 單次測試的 PPM−APk3_ovl VUS **−0.0164 [−0.0599, 0.0204]**，沒有支持增量。CPD 的校正數據顯示純 phase、multimodal 等特定合成條件有增益，但 drift+period-error 的 AP 是 kNN **0.9412**、CPD **0.0270**；原 false-positive claim 依 Reviewer 撤回，因測試序列真正常標籤用於 q95 校準。正確結論只限此固定 synthetic implementation 的 drift+period 組合失敗，不是所有 phase 方法失敗。見 [PPM Stage A](../../../vlm4ts_o1_temporal_scale/ppm/PPM_A_RESULT.md)、[TELCO](../../../vlm4ts_o1_temporal_scale/ppm/telco/PPM_TELCO_RESULT.md)、[CPD Erratum](../../../cpd_conditional_phase_density/CPD_P0_REVIEW_ERRATUM_20261112.md)。
- **跨層轉換、adapter necessity、KAN／CfC**：Ridge／跨層殘差方法與先例重疊；真實資料上 Final→B6 可解碼（R² 0.75–0.84），但殘差對最佳零訓練對照的非 Yahoo ΔVUS **+0.0053 [−0.035, +0.049]**，中心化在 Yahoo 又有害。此路線 `CROSSLAYER_RESIDUAL_CLOSED / RECOMMEND_PIVOT`。訓練必要性審查也指出，短事件受 patch 支援限制，讀出可從凍結表徵取得；其後 #99 有限合成 adapter 是新授權下對狹義問題的直接測試，並不推翻「當時沒有足夠理由做廣泛 CLIP 訓練」。見 [Cross-layer decision](../../../crosslayer_transform_review_2026_11_21/05_RESEARCH_DECISION.md) 與 [Training necessity decision](../../../clip_adaptation_necessity_2026_11_21/06_RESEARCH_DECISION.md)。
- **Cross-paradigm #87/#90**：ordered matching V2 在特定 ±1 lag band synthetic P-scale fixture 上沒有超越 universal NN，且 benign phase／period shift 的告警負擔上升；因此未進 OT／monotone path。Round 5 scale×view plugin 的 candidate S11 對 calibrated LMP 只 **+0.0031 [−0.0280, +0.0368]**，低於 P-only 與簡單 scale-only reduction；Reviewer 再指出 scale-only S10 依構造就是 REDUCER_MEAN，四臂不構成可歸因 factorial，spike4 受全序列正規化回饋影響，phase 對應未識別。結論為 `ROUND5_STOP_CONFIRMED`、不進 Phase 4 training。見 [Track B V2](../../../cross_paradigm_discovery_2026_11_23/experiments/track_b_ordered_matching_2026_11_24/v2/V2_RESULT.md)、[Round 5 memo](../../../cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_RESULT_MEMO.md)、[E-R5-1](../../../cross_paradigm_discovery_2026_11_23/reviews/ROUND5_INTERPRETATION_ERRATUM_E_R5_1.md) 及 [PR #90 Reviewer 討論](https://github.com/kuo1234/time-series-research-discovery/pull/90)。
- **HAI relation pilot**：一次完整 HAI test2 pilot 中 A1 的 17 個事件命中 5 個，但 A_ind 命中同一組 5 個，donor control 命中 6 個；未支持獨特配對關係增益，因此停止 adapter／B、C 路線。只有一段正常與一段測試錄製，無 episode 獨立重複。見 [PILOT_REPORT.md](../../../proposal_a_time_aligned_relation/PILOT_REPORT.md)。
- **H4/H5**：H4 有 n=5 的 fixed-support averaging 局部訊號，但端到端方法守衛失敗且樣本僅 A3 系列；H5 recovery 的 400 項結構／parity 記錄全通過，但零 pair-verified component，沒有合法的 AP／F1 結果。應分別稱「機制 pilot 未通過方法 gate」與「domain stop」，不能把前者當成功、後者當測得效能負增量。見 [H4 attempt 2](../../../vlm4ts_o1_temporal_scale/h4/H4_CPU_ATTEMPT2_RESULT.md)、[H5 recovery](../../../vlm4ts_o1_temporal_scale/h5/H5_RECOVERY_CPU_RESULT.md)。

---

## 3. 跨路線整合：共同失效機制是分層的，不是單一瓶頸

### A. 局部觀測解析度：patch 的時間支援

在基準 1 px／timepoint 的渲染下，patch embedding 的原始輸入跨越約 16 個時間點；1–4 點事件只佔 patch 一小部分。E-CAUSE 對合成資料的 controlled intervention 顯示縮短這個時間支援可令點分數變尖，P-only、tile、#95 數值基線也在短弱事件上呈現相同方向。這是**局部解析／定位瓶頸**，不是 ViT 沒有高階語意，也不是「增加像素」的直接證據。

### B. 同視窗上下文：事件可污染視窗內其他 query token

一個 patch token 在 Transformer self-attention 後不再只含原始 16 點：它可以混入 240 點視窗內其他位置的內容。I102 看到含強事件的 query view 抬升同 view 的遠處分數；overlap stitch 再把抬升傳到多個時間點。這一層造成 strong-event halo，也會讓弱事件 hit/recall 表面增加而局部可分性下降。TILE 降低 context 的結果與之相符，但「attention 本身」和其他全視窗運算未拆開。

### C. 全序列尺度轉換：背景被壓低，與 halo 相反

全序列 detrend／min–max 會讓加入強異常後的整條序列共用範圍改變，弱異常或背景幅值可能被壓縮。R3 自參照 masking 在 SPIKE4-FAR／REV16-FAR 出現；oracle scale recovery 分別回復約 98%／90% 損失。I102 的固定 renderer counterfactual 量到 renderer 項為負，與 query halo 正值相抵。這可以解釋為何遠背景安靜、近事件卻誤報，並造成名目校準錯位。Reviewer 對 R3 又指出主要結論數值不受 AP ties 程式缺陷影響，但「隨機 ER 約 0.5」應撤回；AP 缺陷影響封存向量為零。見 [R3 結果](../../../i91_r3_anomaly_masking_2026_11_25/result/R3_RESULT.md)、[R3 Reviewer Erratum 1](../../../i91_r3_anomaly_masking_2026_11_25/reviews/R3_REVIEW_ERRATUM_1.md)。

### D. 記憶、尺度與閾值：排序增益不等於安全操作點

OEWK 排除 trivial／重疊 match 的組件能改善部分 ranking，但各尺度與 reference membership 的效果相依。固定同一 nominal FAR 不保證含強事件測試序列的真實 FAR 一致；後續 matched-FP 會改變 recall／coverage 方向。LMP 的不同 component 也會有互補性：P 尺度較利短事件，L/M 的上下文可利長事件／頻率，但依資料族反向。由此不能僅憑 VUS 或「門檻正常集上校準為 1%」推定部署安全。

### E. 簡單替代強，且基線強度取決於資料族與估計量

短點異常上，`DIFF`、raw kNN、m=4 等方法經常具局部優勢；長事件資料上，視覺分數則可能較平滑、覆蓋較完整。無一個數值融合在所有基線上都能保留兩者。這不是矛盾，而是實際任務有不同的空間支援、標籤容忍與誤報成本。

**整合判斷：** 可以提出「patch 支援 × query context × 全域尺度回饋 × memory/readout/threshold」這個多層失效圖；不應把所有結果縮成「CLIP 遺失局部資訊」或「min–max 導致 halo」單因果故事。

---

## 4. 早期說法、後續證據與矛盾調和

| 表面矛盾／早期過強說法 | Reviewer／追加證據後的正確讀法 |
|---|---|
| 「OEWK 比原始 ViT4TS +0.0681」 | +0.0681 對 FIXED/M0；ORIG 到 FIXED 是另一個 bug repair。不要把兩段合為一項演算法增益。來源：[Paper11 §2](../../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md)。 |
| 「E-CAUSE 證明純 patch-span 因果」 | 結果強，但 U 對比還改變畫布佔用／筆畫外觀；更窄且可守的結論是受控合成路徑上時間支援改變解釋主要增益。來源：[ECAUSE §4](../../../ecause_2026_11_14/ECAUSE_REPORT.md)。 |
| 「Haar／Yahoo +0.27 是小波特異」 | Yahoo A3/A4 是合成 benchmark；差分已解釋約 85% macro 增量；NAB 所有融合低於 LMP。robust-z 的 Haar 重尾主導高排名，與 equal coefficients 不等於等貢獻。來源：[#99 independent rejudge](https://github.com/kuo1234/time-series-research-discovery/blob/34d0ab4/research/i98_r2_wavelet_temporal_adapter/reviews/R2_INDEPENDENT_REJUDGE_1.md)、[P0 erratum](https://github.com/kuo1234/time-series-research-discovery/blob/34d0ab4/research/i98_r2_wavelet_temporal_adapter/reviews/R2_REVIEW_ERRATUM_1.md)。 |
| 「#99 adapter 失敗，所以 CLIP adapter 不可行」與「P3 FREQ 有增量」 | P1/P2 的 WS 負遷移、guide 脆弱；P3 readout alignment 改善 WS，但預登記安全規則仍差一點未過。FREQ/FREQX 是新 seed 的 synthetic-supervised scoped gain；不是 all-regime claim，也不是 real-source 確認。來源：[#99 P2/P3](https://github.com/kuo1234/time-series-research-discovery/pull/99)。 |
| 「JOINT 的共同 token／reference 是必要增量」 | R1 erratum 2 顯示 V 是 TINT 與 TILE 兩個獨立 OEWK grid 的 readout 前等權融合。rank gain 和 matched-FAR recall 也不是同一估計量。來源：[R1 Erratum 2](../../../i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_2.md)。 |
| 「min–max 是 halo 根因」與「query context 已解釋全部」 | min–max 會造成全域壓縮並抵銷 halo，但不是 halo 必要原因。I102 識別 query-side context 是主導來源，未將 attention 與 pooling 拆開；#101 因 scorer／memory 複合變因而將 A 限定為 `TEMPORAL_SUPPORT_ASSOCIATED / MECHANISM_NOT_FULLY_ISOLATED`。來源：[#101 Erratum](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/reviews/R6B_REVIEW_ERRATUM_1.md)、[#103 README](https://github.com/kuo1234/time-series-research-discovery/blob/9f23b91/research/i102_temporal_evidence_attribution_2026_12_01/README.md)。 |
| 「R6-B 的 oracle frontier 是任何 scalar threshold 上限」 | 已改名 equal-per-series-FAR oracle curve；另外新增逐序列 matched realized-FP scalar oracle。兩者契約不同。Reviewer 還把「任何單一 τ 都不可能」限縮成目前 scalar τ(c) 候選 no-go。來源：[R6B Erratum §2–§4](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/reviews/R6B_REVIEW_ERRATUM_1.md)。 |
| 「CPD 已證明相位方法會有嚴重 false alarms」 | 原 q95 使用 test 真正常標籤，因此 FPR 不可部署；撤回 false-alarm 結論。只保留固定 CPD 在 drift＋period-error 的合成組合條件失敗，禁止推廣至全部 phase 方法或真實資料成因。來源：[CPD Reviewer Erratum](../../../cpd_conditional_phase_density/CPD_P0_REVIEW_ERRATUM_20261112.md)。 |
| 「Phase/coverage signal 可用於 detector」 | R6 Step 1 的正常分數 phase effect 是 pre-stitch patch geometry，四視角 stitch 後大致抵銷；額外左緣效應由特定生成器推動。Erratum 要求 ratio CI qualification，不能直接轉成 AP/VUS 效能主張。來源：[R6 Step 1 結果](../../../i91_r6_context_rarity_2026_11_25/result/R6_STEP1_RESULT.md)、[Erratum 1](../../../i91_r6_context_rarity_2026_11_25/reviews/R6_STEP1_REVIEW_ERRATUM_1.md)。 |
| 「S10 scale-view plugin 驗證尺度×視角交互」 | S10 依構造即 REDUCER_MEAN；候選與它的差不是第二個獨立發現。對比是 operational gate loss，不是乾淨 2×2 因果交互。P-only 仍較強。來源：[E-R5-1](../../../cross_paradigm_discovery_2026_11_23/reviews/ROUND5_INTERPRETATION_ERRATUM_E_R5_1.md)。 |

這些更正不是細枝末節：它們顯示歷史上的主要風險不是「數字都錯」，而是把 **操作點改變、尺度轉換、support 幾何、分數融合和模型表徵**混成同一因果主張。應優先引用後續 erratum 的限定語，而不是沿用早期 PR 摘要。

---

## 5. 哪些方向值得保留，哪些停止是正確的

### 可保留為研究主軸

1. **分析型貢獻**：在 frozen ViT4TS 中分解 patch 時間支援、深度／尺度讀出、query context、renderer 壓縮、memory 與閾值的不同作用。這條線目前證據最完整且能容納負結果。
2. **能力邊界／強基線比較**：短點異常對比 raw kNN／DIFF／Chronos；長事件／情境族對比 LMP；對多數歷史數字明示資料來源、窗口、標籤容忍與校準方式。Q-B 支持的是限定族群上的價值，不是普遍優越。
3. **頻率 adapter 作為未確認假說**：P3 的 FREQ/FREQX 訊號足以支持一次「有真實頻率標註、來源未曝光」的狹義檢驗；它不足以支持先擴大訓練、部署或方法新穎性主張。

### 不宜因局部正數就重啟的方向

- 再搜尋新的單一尺度、tile、Haar/Morlet gate、scale-view reducer 或固定 score average；除非先說明它比現有 P-only、LMP+NUM／STFT 等強控制多出什麼可否證機制。
- 以 q99／全序列 κ／簡單 ratio 建一個 scalar threshold router：#101 的當前版本未識別，而且 nominal-to-realized FAR 轉移是主要混淆。
- 直接做更大的 CLIP／adapter 訓練：P2/P3 顯示目標／讀出對齊可影響特定族，但安全替代仍未過；沒有 real-source validation，額外容量不能補上證據缺口。
- 把 #90 的 synthetic order matching、scale×view pilot 或 H4/H5 結果包裝成方法 pass；這些路線的 gate／baseline／樣本限制已被明確審計。

**對「是否過早停止」的回答：** 多數已停止的「具體候選運算子」停得合理：它們被代數恆等式、強簡單基線、配對不增量、守衛代價、synthetic fixture 不具識別力，或 reviewer 發現的比較契約問題所停止。沒有證據支持把每條都再 sweep 一輪。相對地，最值得保留但未完成的不是更多運算子，而是兩個外部效度缺口：真實頻率異常的來源獨立確認；以及更大、受控 base 數量下 query-context／halo 與操作點的共同驗證。

---

## 6. 最多五個後續研究問題

以下均是研究問題，不是本報告授權執行的新實驗。

1. **在一個有可信頻率型標註、來源未曝光的資料集上，readout-aligned adapter 是否仍比原 LMP、NUM、STFT／頻譜控制有排序增量，且同時滿足 WS 弱定位非劣與 benign／strong-event 守衛？** 這直接檢驗 #99 P3；若沒有合格資料，應停在 synthetic-supervised 結果。
2. **query-side halo 的主要可操作來源是否是 attention 的跨時間 mixing，而非其他全視窗／pooling 效應？** I102 固定 renderer 已識別 query 項，但 n=6 且無 attention 介入；下一步需固定畫布、memory 與 scorer，並報局部對比、FAR 與 episodes，而非只報 weak hit。
3. **能否在局部抑制強事件 ±視窗 halo 的同時維持強事件 coverage、長事件 ranking 與 false-episode 成本？** #101 的 scalar τ(c) 不可識別，sliding 操作點以強覆蓋／episodes 付代價；只值得測一個預先指定的 local rule，不宜再做未鎖定 sweep。
4. **在真正來源獨立的 benchmark 上，ViT4TS 相對 A16／A240／raw subsequence kNN／DIFF 的獨立價值是否依異常長度與型態穩定？** Q-B 沒有 ≤16 點事件，Q-BF 只否證固定排名平均；仍缺來源獨立、同記憶契約、配對評估。
5. **是否存在事前可測的訊號可選擇 P-scale 局部讀出與 LMP 上下文，而不只是從 P-only 退化成另一個 gate？** Round 5 的 spike4 受全域 normalization feedback 影響、S10 是 mean reducer，故應先檢驗訊號存在性及超越 P-only 的增量，之後才考慮 routing 方法。

---

## 7. 結論信心

### 最有信心的三項

1. **短點異常是 ViT4TS 的明確高風險區；patch 時間支援能在受控合成條件下造成定位損失。** E-CAUSE 有因子對比與獨立 seed 重現，且後續點異常 numeric baseline／P-only／tile 結果方向一致。信心高於其他機制，但只限短事件與目前 renderer／模型。
2. **共存強事件造成的 halo 不是單一全域尺度壓縮。** 固定 renderer I1 直接分解出大的 query context 正項與負 renderer 項，reference 污染較小；#101 的跨 scorer 審查也確認 min–max 不是 halo 必要條件。對「query-side effect 主導」信心高；對其底層純 attention 因果信心中等。
3. **方法增益必須連同強 baseline、操作點和資料族一起報。** Q-B/Q-BF、#95、#97／#99 的 reviewer 重放多次顯示 VUS／local AP／recall／coverage／episodes 會給不同結論；這是跨多路線反覆出現的評估事實。

### 最沒信心的三項

1. **#99 FREQ/FREQX 能否轉移至真實頻率異常。** 目前是合成監督、同類事件生成器族的新 seed，沒有可信的自然頻率標註來源。
2. **能否把 query context 效應完全歸因於 CLIP self-attention。** I102 尚未拆 attention 與 L/M pooling，也只有 6 個已曝光合成 base。
3. **單一方法／資料路由能否安全選擇數值與視覺、P-only 與 LMP。** 歷史 router 大多是來源混淆或超出簡單 baseline，現有可辨識性與未曝光來源都不足。

**總結：** 全歷史最可辯護的研究核心是「什麼時間支援與視窗情境會令 frozen visual TSAD 的局部分數變形，以及何時簡單數值法更合適」。有可重現的窄增量，但目前沒有一個跨族、安全且經來源獨立確認的新 ViT4TS 方法。
