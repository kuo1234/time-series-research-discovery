# PR #104 R10 全面獨立審查報告

> 來源：Owner 以網頁版 GPT 對 commit `974e2e9` 所做的全面獨立審查（R10），2026-12-10 以檔案轉交主模型（`PR104_R10_comprehensive_review_974e2e9_zh_TW.md`）。原文未改。

**審查版本：[974e2e9f2fdba2187cdbdecf215beaa8563e626d](https://github.com/kuo1234/time-series-research-discovery/commit/974e2e9f2fdba2187cdbdecf215beaa8563e626d)**  
**日期：2026-12-10（Asia/Taipei）**  
**範圍：S5-P5 已完成結果、Stage 6 W1／W1c、W2 設計、Stage 7 Phase 1 設計與實作、EDB 轉移安排、論文主張。**  
**任務來源：** [PR 留言 7572145501](https://github.com/kuo1234/time-series-research-discovery/pull/104#issuecomment-7572145501)。

本報告將留言當作審查題目，以指定 commit 的檔案、程式與數值為證據；沒有把主模型摘要、先前審查或 Sonnet 的通過判定視為正確性的保證。未修改 GitHub、未發布 review、未 merge、未訓練或執行研究模型、未存取 EDB 封存標籤。本次執行的是既有數值重算與小型純數值契約檢查。

**標記方式：**【事實】表示已直接核對檔案、程式或重算；【推論】表示對證據強度、機制或下一步的判斷。【嚴重】會改變關鍵結論、比較有效性或下一步所需的前置條件；【中】會限制歸因、泛化或研究設計；【輕】是正確執行的確認或較小的呈現問題。正確結果也標嚴重度，以符合逐項格式。

除另有說明，所有相對路徑均以 **research/core_synthesis_2026_12_02/** 為根，行號對應上述 SHA。為縮短 JSON 引用，以下縮寫在全文固定：

| 縮寫 | 完整檔案 |
|---|---|
| DA | stage5/agents/S5_P5/results_final/d_a_evaluation.json |
| DB | stage5/agents/S5_P5/results_final/d_b_evaluation.json |
| PREF | stage5/agents/S5_P5/results_final/p_ref_a_evaluation.json |
| PREAL | stage5/agents/S5_P5/results_final/p_real_evaluation.json |
| W1J | stage6/agents/S6_W1/results/S6_W1_scores_analysis.json |
| W1cJ | stage6/agents/S6_W1/results/S6_W1c_scores_analysis.json |

## 1. 總判決

**【嚴重】【推論】維持 P5 STOP；接受 W1a 的 query 分數膨脹與相似參考遮蔽為所測半合成設定下的強證據，但不接受目前已經乾淨識別「有用 context」、或已證明三種現象源於同一 context mixing 機制的較強說法。** 主要數字可重現，真正的問題在實驗識別與敘述：W1b 的讀出包含會改變的拼接 patch，局部對照亦能區分 compatible／incompatible 條件；因此完整 W2-Q 的 context 訓練目標須先修正。W2-R 值得保留為一輪有界 pilot，Stage 7 Phase 1 也可條件接受並繼續準備；其正式評估前應修正 Eva 350／343 比較母體與串流結果接線。EDB 的格式解析及 Stage 7 專用凍結收據仍須在外部評分／解封前完成，這不阻擋 DEV 實驗。最值得優先發展的方向，是**有選擇地保留情境與參考證據，同時降低正常位置的錯誤分數傳遞及異常副本遮蔽**；已有可檢驗的正向線索，但尚未有外部成功的新方法。以下逐項提供支持此判決的數據與來源。

## 2. 逐項審查

### 2.1 P5：判定、機制與可重現性

#### P5-1【輕】【事實】STOP 正確執行預登記；整體 +.100 不足以改判

P5 的選擇不是只要求候選勝過 PCW_x30。EGR-RR 還須通過指定的 RR 增量與 INCART 條件；不通過時再檢查 EGR-old。實際結果如下：

| 對比 | 重算／核對平均 | 95% 組級或病人級 bootstrap CI | 本次核驗程度 |
|---|---:|---:|---|
| D-A EGR-RR − PCW_x30 | +0.0995732484 | [0.0820315491, 0.1168413927] | 從 381 組差值重算 |
| D-A EGR-old − PCW_x30 | +0.0909757539 | [0.0714466757, 0.1105076065] | 從 381 組差值重算 |
| D-A RR − old | +0.0085974945 | [0.0002335753, 0.0170050316] | 兩個匿名組向量相減；須假設相同排列 |
| D-A RR − shuffle | +0.0044053082 | [−0.0025694053, 0.0113263064] | 只有摘要，未獨立重算此 CI |
| INCART RR − old | −0.0366896411 | [−0.0663268138, −0.0085786061] | 從 27 病人差值重算 |
| INCART RR − PCW_x30 | +0.0237609801 | [−0.0089997620, 0.0591344555] | 從 27 病人差值重算 |
| INCART-S RR − PCW_x30 | +0.0203697829 | [−0.0212216964, 0.0676937416] | 從 15 病人差值重算 |
| MCM RR − PCW_x30 | +0.0237265738 | [−0.0267030931, 0.0788077250] | 從 8 domain 差值重算 |

RR−old 雖然 CI 略高於零，點估計仍未達 +.01；RR−shuffle 既未達 +.01，CI 也含零；INCART RR−old 則為負。EGR-old 在 UCR 的差為 **−.0749608440 [−.1340020797, −.0214721595]**，未通過 G1 的點估計 −.03 與 CI 下界 −.10 守衛。因此 RR 不符選擇條件、old 不符 G1，STOP 正確。D-B 的 G2 通過是預定守衛通過，不能稱為新外部優效或正式非劣性成立。

**來源：** stage5/PREREG_S5_P5.md §6；stage5/agents/S5_P5/results_final/p5_dev_decision.json:15；DA.G1、DA.RR_selection_DA；DB.contrasts[*].unit_differences、DB.RR_selection_INCART；stage5/STAGE5_LOG.md:68。

**重算差異：** P5 共 130 個含完整組／病人向量的已報對比，均值與 CI 最大絕對差為 **0**。另重建的 RR−old 均值差約 1.7×10⁻¹⁸。這是對公開組級差值的核對，不能寫成已從逐點分數重新計算所有 VUS。

#### P5-2【中】【推論】論文應保留開發增益，也保留 RR 增量失敗

可用的表述是：

> 在已曝光開發池的來源組外測中，三種子 EGR-RR 集成相對 PCW_x30 的 VUS-PR 增益為 .0996；但相對同監督基準與打亂 RR 對照的增量未達預定條件，且相對 old 在已曝光 INCART 上退化，故依預登記停止此路線。

不能把 +.100 全歸因於 RR；也不能把 STOP 寫成「監督讀出無用」。EGR-old 已有 +.091，但它同時包含外觀監督與專家混合，現有比較也不能把這 .091 全部因果歸給「閘控本身」。

還有值得保留的**探索性正向訊號**：DA.contrasts 中，UCR 的 RR−shuffle 為 **+.072534 [.039390, .104132]**，RR−old 為 **+.080322 [.044621, .117110]**，gate-only−old 為 **+.063369 [.024312, .099472]**；全體 RR−gate-only 則僅 **+.001404 [−.004716, .007634]**。這些分層數字本次只核對摘要，不能救回 P5，但提示參考訊息在部分來源可能有用，值得讓 W2-R 檢驗更具內容的配對訊息。

**來源：** DA.contrasts 中 stratum=UCR／ALL 的相應對比；stage5/STAGE5_LOG.md:83。

#### P5-3【輕】【事實】H5a 很有說服力，且不是小 IQR 製造的方向

| P-REF 對比 | 固定 A-IQR 尺度平均 | 95% CI | 組方向 |
|---|---:|---:|---|
| PCW_k3：D5−C5，分散不相似 vs 相似副本 | +8.236887 | [5.465558, 11.255199] | 16/16 正 |
| PCW_k3：DF5−F5，相鄰不相似 vs 相似副本 | +7.665856 | [5.007112, 10.627680] | 16/16 正 |
| PCW_k3：F5−A，實際遮蔽 | −9.202822 | [−12.892125, −5.949667] | 16/16 負 |
| RAW_k3：D5−C5 | +4.946047 | [3.401893, 6.626853] | 16/16 正 |
| RAW_k3：DF5−F5 | +4.609556 | [3.123790, 6.233664] | 16/16 正 |
| PCW_x30：F8−F5 | −4.173856 | [−6.007314, −2.509125] | 16/16 負 |

以上均值與 CI 重算差為 0。「16/16」是三種形狀先在組內平均後的結果，不代表所有組×形狀格子各自成功。

原始 PCW d3 尺度同樣支持：D5−C5 **+.08368550 [.07413397, .09263897]**、DF5−F5 **+.07881255 [.06596869, .08969562]**、F5−A **−.09689613 [−.10928978, −.08178434]**。因此相似性特異的遮蔽方向不依賴 IQR 正規化。

**來源：** PREF.H5a_E1F、PREF.raw_distance_contrasts 中的 group_values；stage5/PREREG_S5_P5.md §5.1、E1-F。

**【中】【推論】可主張的因果範圍是管線輸出：**在這 16 個真實背景、指定注入形狀、固定 query／幾何／參考數量下，參考內容的受控替換造成分數改變。不能直接升格為所有自然長事件的完整成因；逐槽獨立渲染的干預也不一定對應物理上一致的單一原始序列。更不能主張首次發現近鄰法的重複異常遮蔽；HYDRA 原文已明確討論 twin-freak 與污染參照〔文獻 L2〕。

#### P5-4【嚴重】【事實】H5b「未通過」被寫成「距離剖面無法區分」，證據不支持這個跳躍

| 標準化代理對比 | 重算平均 | 95% CI | 正／負組 |
|---|---:|---:|---:|
| TDR：異常副本反應 − 不相似異常反應 | +2.685164 | [1.729636, 3.732460] | 14／2 |
| TDR：異常副本反應 − 正常重複反應 | +1.267088 | [−1.234477, 3.315261] | 14／2 |
| ΔR3：異常副本反應 − 不相似異常反應 | +0.295568 | [0.072838, 0.562327] | 12／4 |
| ΔR3：異常副本反應 − 正常重複反應 | −0.857499 | [−1.726655, −0.161562] | 6／10 |

表中的「反應」是相對基準的絕對變化：前一類對比為 |F5−A|−|DF5−A|，後一類為 |F5−A|−|E5−A0|；不是直接相減兩臂的代理值。以上重算差為 0。主要 TDR 的 CI 同時容許負效果與相當大的正效果，且 14/16 組為正。這是**未確立預定特異性**，不是等效於無資訊，更不是資訊不可能性定理。ΔR3 的反方向結果則是這個特定代理的具體反例。

正常重複比較也同時改變多項因素：F5 是相鄰槽中的異常形狀副本；E5 是分散槽中的完整正常 query 複本。因此「正常／異常語義」並未與布局、複製內容完全交叉控制。

**需改寫：**「所測 TDR／ΔR3 代理未共同通過異常副本相對正常重複的特異性判準；尚未證明這類距離資訊普遍不可辨識污染。」

**來源：** PREF.H5b_standardized_proxies；stage5/STAGE5_LOG.md:80、:83；stage5/PREREG_S5_P5.md §5.1 的 F5／E5 臂定義。這項修正不改 H5b 原始未支持判定。

#### P5-5【中】【事實】H5c 第 4 類判定正確，但「正常重複傷害」須帶尺度與對照

預定尺度下，RR 遮蔽量減 shuffle 為 **+18.966163z [2.561689, 40.748548]**，方向與修復相反；正常重複增量之差為 **+3.057700z [.377393, 7.471382]**，超過 .25 容許值，故第 4 類與 H5c 不支持均正確。

但後一差值僅 **8/16 組正、8/16 組負**。將每組 z 乘回該方法的 max(A-IQR, ε)，還原原始輸出機率差，得到以下**事後敏感度**：

| 原始機率尺度 | 平均 | 95% 組 bootstrap CI |
|---|---:|---:|
| RR：E5−A0 | −.00270711 | [−.02523653, .01806772] |
| shuffle：E5−A0 | −.02531710 | [−.04920070, −.00588879] |
| RR−shuffle 的 E5−A0 差 | +.02261000 | [−.01095024, .05884427] |

原始平均下 RR 自己並未提高正常重複分數；相對 shuffle 的差也未確立。相較之下，原始遮蔽量 RR−shuffle **+.08814903 [.03678964, .14431661]**，仍支持遮蔽更重。

**【推論】應寫：**「RR 未修復副本遮蔽，且未守住相對打亂對照的固定 A-IQR 正常重複容許值。」不要寫成尺度無關的普遍傷害，也不要把分數增量直接稱為實際 FPR；這裡沒有固定操作門檻下的誤報率試驗。raw 敏感度不能回頭改預登記 FAIL。

**來源：** PREF.H5c_E1F 的 RR_masking_minus_shuffle_masking、RR_minus_shuffle_normal_repetition_increment；各方法 normal_repetition_increment.group_values、fixed_a_anchor_calibration／epsilon_m_by_method；stage5/PREREG_S5_P5.md:459。

#### P5-6【中】【事實】P-REAL 的整體相關不能單獨證明污染辨識能力

TDR 與污染率的整體 rho 約 .3009，但 MULTI 內僅 **.07784，名目 p=.1702**；G3 整體 .4275、MULTI .2226；ΔR3 整體 .3057、MULTI .1546。污染率與事件數整體 rho=.8984，顯示來源／事件組成值得控制。並且污染率的定義是近鄰**視窗**與標註異常重疊，不是實際匹配到的 patch 必為異常。

這些 rho 只核對公開摘要，因底層 P-REAL 組表未提交。可以作曝光資料上的描述，不能用整體 .30／.43 直接支持「已能辨識實際污染參考」。

**來源：** PREAL.overall.ALL.correlations、PREAL.strata.MULTI.correlations；stage5/PREREG_S5_P5.md §5.2。

#### P5-7【嚴重】【事實】指定 commit 缺少最終執行碼與逐序列工件，限制實作驗收

精確 git tree 中找不到稽核引用的 p5_development.py、p5_evaluation.py、p5_db_evaluation.py、p5_external.py、p5_probe.py、p5_pref_analysis.py、p5_real.py、p5_decision.py，也沒有最終逐序列 VUS CSV、P-REF 原始長表與 P-REAL 組表。results_final 只有 7 個摘要／收據檔；其中 5 個 JSON 的 SHA 與最終收據相符。現有 p5_pref.py 仍是較早介面，不能當作最終流程替身。

已公開的 rr_features.py 不以標籤作 RR 特徵，標準化函式也有組等權設計；但是缺少實際 trainer caller，無法核實每次 scaler fit 的輸入範圍、OOF 的全鏈路及 S1 修正版確實如何被呼叫。因此本次**不能聲稱已獨立完成 P5 防洩漏與 S1fix 的執行碼驗收**。這不表示結果造假或必然錯誤。

最小補件不必含原始 ECG 或巨大 token cache：提交實際訓練／推論／分析版本與 hash、sequence→group→fold 對照、逐序列指標、帶 group ID 的差值、P-REF 每組×形狀×臂分數及尺度、P-REAL 聚合表即可。

**來源：** stage5/agents/S5_P5_AUDIT/S5_P5_CODE_AUDIT.md:25、:28、:51 的實作引用；DA 的輸出路徑欄；DB.per_record_metrics_path；PREF.raw_output_paths；PREAL 的組表路徑；stage5/agents/S5_P5/rr_features.py:330、:461；stage5/agents/S5_P5/results_final/p5_development_final_receipt.json.artifacts。

### 2.2 Stage 6 W1／W1c：數字成立到哪一層

#### W1-1【輕】【事實】主要算術與既定分流可重現

本次從 raw_scores、11 個 A-arm anchor_scores 獨立重建每組 IQR、方法 ε、介入差與 10,000 次來源組 bootstrap。**39 個既有主／敏感度摘要的均值和 CI，最大差 1.776×10⁻¹⁵**；另計算 raw、跨方法配對及共同分母敏感度，合計產生 98 個對比。沒有把新增敏感度當成預登記終點。

| PCW-k3 主要量 | 重算平均 | 95% CI | W1J 欄位 |
|---|---:|---:|---|
| T-normal ΔQ | +1.3583718150 | [1.0383347904, 1.7366757037] | results.pcw_k3.w1a.targets.normal.delta_q |
| T-weak ΔR | −3.7695589649 | [−4.8447485392, −2.8034217656] | …targets.weak.delta_r |
| T-weak DF−R1 | +2.5393615896 | [1.6648893053, 3.5377043829] | …targets.weak.df_minus_r1 |
| W1b C_ctx，23 組 | +.8330696986 | [.2773423748, 1.4915236382] | results.pcw_k3.w1b.primary.estimates.c_ctx |
| C_ctx−C_ctx_mask | +.6786881137 | [.2345032772, 1.2004577193] | …estimates.c_ctx_minus_mask |
| T-weak interaction I | −.3460277324 | [−.5984713034, −.1178953293] | …targets.weak.interaction |

Q 的 component 最大單尾 p=.0008999100；R 為 .0000999900；Holm 後 Q=.0008999100、R=.0001999800。因此 **FULL_W2_Q、W2_R 確實是凍結分流規則的輸出**。這是 bootstrap-tail 近似檢定，不是有限樣本 exact test。

**來源：** W1J 上述欄位及 results.pcw_k3.routing；stage6/agents/S6_W0/s6_analysis.py:200、:249、:745；stage6/STAGE6_PLAN_DRAFT.md:133、:315。

#### W1-2【嚴重】【事實】W1b「局部完全相同」檢查未涵蓋主要讀出的完整 patch 支援

這是本輪最重要的實作／識別問題。

W1b 把 donor 放在 [96,144)，[96,100) 與 [140,144) 做 context-dependent crossfade，真正複製不變的是 [100,140)。W0 只核對第 7 欄像素 [112,128) 相同，但正式分數仍使用 P-only 在 [108,132) 的平均。

P-only 在 patch center 7.5+16j 間做欄插值。直接計算可得，[108,132) 的平均線性插值權重為：

| 零起算 patch 欄 | 像素支援 | 平均欄權重 | 是否含會改變的 crossfade |
|---|---|---:|---|
| 6 | [96,112) | .1875 | 是 |
| 7 | [112,128) | .6250 | 已檢查相同 |
| 8 | [128,144) | .1875 | 是 |

因此 37.5% 的**插值支援權重**來自未保證像素相同的兩欄。這不是宣稱「37.5% 的最終效果由偽影造成」；後續 top-row 操作非線性。但直接輸入差異確實進入評分，不能把 C_ctx 全數歸因於「相同局部 patch 下的遠端 context」。

**來源：** stage6/agents/S6_W0/w1_probes.py:253、:260；stage6/agents/S6_W0/w0_checks.py:53；stage6/agents/S6_W0/run_s6_w1.py:484、:498；stage4/agents/S4_MAIN/lab.py:151；repo 根下 research/i96_r1_temporal_refinement_2026_11_27/code/i96_core.py:40、:148、:177。

**處理：**保留原結果與原分流，新增 probe-validity 問題紀錄。新版本可選「只計真正像素相同的中央 token 欄，不做橫向插值」，或「將 crossfade 移到完整 contributing-patch 與渲染鄰近支援之外」。事先指定主版本，逐一檢查所有進入讀出的 patch，不可看完兩版結果才挑一版。

#### W1-3【嚴重】【事實】局部對照能區分相容／不相容條件，報告沒有呈現此關鍵結果

W1J.results.pcw_k3.w1b.primary.estimates.local_detectors.raw_patch_knn 顯示：

| 64 點局部 raw-patch kNN 對照 | 重算值 |
|---|---:|
| C_local，23 組 | +1.0988035595 |
| 95% 組 bootstrap CI | [.5199273260, 1.7747465055] |
| pooled incompatible-v-compatible AUC | .6715500945 |
| C_local 正／負組 | 20／3 |
| 組內正負配對 AUC 再組等權，新增描述 | .7717391304 |

均值與既有 AUC 差為 0，CI 差小於 3×10⁻¹⁶。這個 probe 只看 [88,152)，不需要遠端 context。計畫本來就將它列為拼接偽影檢查，但 W1 主報告的結果段沒有交代它。

**【推論】不能據此斷定 ViT 完全使用接縫，也不能把所有局部差異都判為人工偽影；它可能包含近端相位不相容。可以確定的是，局部替代解釋尚未排除，而且局部辨識訊號確實存在。** C_ctx−C_ctx_mask>0 也不會自動解除問題：接縫仍在遮罩保留的 [60,180) 內，遠處圖樣可以調制模型對接縫的反應。遮罩臂保留中央 120 點，只測更遠 context 的增量，亦不是完全移除 context。

完整 W2-Q 若直接把目前四格當作 L_context 的真值，便有學習拼接辨識的具體風險。應先修正配對與讀出，再以凍結的新驗證檢查其有效性；無須因此重跑已成立的 W1a 或撤回 R 路徑。

**來源：** W1J 上述 local_detectors 欄位；stage6/agents/S6_W0/w1_probes.py:434；stage6/STAGE6_PLAN_DRAFT.md:118；stage6/agents/S6_W1/S6_W1_REPORT.md:89。

#### W1-4【中】【事實】23 組不是任意小樣本，但其適用性與效果異質性很強

40 組中 33 組達 ACF 條件、24 組通過接縫條件、32 組通過渲染條件，交集為 23 組；全適用 33 組的 C_ctx 為 1.142、遮罩差 .925，方向同主子集。因此不能單憑 n=23 否定其點估計。

但主子集 **13/23 的最佳 lag 是搜尋下界 P=30**；這 13 組 C_ctx 平均 **−.112399**，另 10 組平均 **+2.062179**。整個 23 組只有 13 正、10 負。ACF 在 [30,240] 取最大值且 ≥.5，也可能選到慢變／強自相關，不必然代表可解釋的週期及半週期相位。

**【推論】「已在週期情境中一般成立」太強。**上述分層是本次事後診斷，不能排除 P=30 後改寫舊成功。未來用作訓練標籤時，應另定可辨識週期／相位契約；不適用的來源不要強造 incompatible 語義，或改用有獨立 regime 定義的素材。

**來源：** W1J.results.pcw_k3.w1b.primary.groups 的 period、c_ctx；stage6/agents/S6_W0/w1_probes.py:51；stage6/agents/S6_W1/S6_W1_REPORT.md:94。

#### W1-5【中】【推論】兩條管線路徑有證據，弱目標的非加性也存在；attention 層的統一機制尚未建立

W1a 的 normal ΔQ 為 39/40 組正，weak ΔR 為 40/40 負，DF−R1 為 34/40 正。固定 query／參考 bank／PCW 的控制使其遠強於單純相關。可以寫成「在所選真實正常背景的人工介入上，query context 會提高正常位置分數，而相似參考副本會降低弱目標分數」。

弱目標 I 在 raw 尺度仍為 **−.00217231**，新增探索 CI **[−.00362868, −.00076679]**，故非純 IQR 假象。但 I 的含義應展開：

| 弱目標的 Q 效果 | PCW-k3，固定 A-IQR 單位 |
|---|---:|
| R0 下：C−A | +.30043947 |
| R1 下：D−B | −.04558826 |
| R1 下 D−B 的新增探索 CI | [−.30295381, +.21396020] |
| 差中之差 I | −.34602773 |

PCW 的結果主要是「Q 原有的分數增加在副本參考下消退」，尚未確立 Q 在 R1 下進一步造成負效果。I 只有 24/40 組負，並非所有來源同向。k-th order statistic、cosine normalization 與 top-row readout 都可能產生非加性；因此 **pipeline score interaction 已有證據，單一 attention 傳遞機制仍是假說**。I 的多方法探索 CI 也不能冒充 Q／R 分流校正過的第三項正式主假說。

**來源：** W1J.results.pcw_k3.w1a.targets.weak.groups 的 z.A/B/C/D、raw_scores；stage6/agents/S6_W0/s6_scoring.py:340；stage6/STAGE6_PLAN_DRAFT.md:99。新增 CI 均使用 10,000 次來源組 bootstrap；D−B 使用 seed 20262215，raw interaction 使用 seed 20261228，未改分流。

#### W1-6【中】【事實】CLEAR 的取捨在原始分數下仍存在，但它不是完整 ClearCLIP，也不是純粹移除 context

| 效果 | PCW-k3 自己的 IQR 單位 | CLEAR 自己的 IQR 單位 | PCW 原始分數 | CLEAR 原始分數 |
|---|---:|---:|---:|---:|
| normal ΔQ | +1.358372 | +.742644 | +.01310443 | +.00579607 |
| weak ΔR | −3.769559 | −9.809076 | −.02792404 | −.07377395 |
| 主子集 C_ctx | +.833070 | +.090736 | +.00602408 | +.00061606 |

正常 ΔQ 的 raw 均值降低約 **55.8%**；弱目標遮蔽的 raw 均值幅度比為 **2.642**，各自 IQR 的比為 **2.602**。改用共同 PCW 分母的探索敏感度亦為 2.632。因此不能反過來將取捨說成只是尺度假象。

新增組級配對 bootstrap 的 raw CLEAR−PCW：

| 配對差 | 平均 | 95% CI |
|---|---:|---:|
| normal ΔQ | −.00730836 | [−.01110094, −.00399262] |
| weak ΔR | −.04584991 | [−.05787667, −.03426403] |
| 主子集 C_ctx | −.00540803 | [−.01046196, −.00122496] |

這些是未作多重校正的探索對比。各方法 ε 不同、CLEAR 亦重擬自己的 PCW，raw 比較支持端到端取捨，仍未把表示幾何變成相同。

更關鍵的是 clearclip.py 呼叫原 block.attn，移除末層 residual 與 FFN，前 11 層保留，沒有實作原 ClearCLIP 的 self-self attention affinity。attn(x,x,x) 表示標準 self-attention 的共同輸入，**不等於**把投影後的 QK affinity 換成 QQ／KK 類 self-self affinity。原論文列三項修改；本專案是其中部分的 **ClearCLIP-style 末層刪除消融**。

**【推論】數據支持「這種末層改動伴隨 halo、遮蔽、拼接情境對比的取捨」，尚不足支持「context mixing 同時造成三者」的單因果解釋。** C_ctx 的下降本身還承受 W1b 的識別限制；不能寫成模型已失去所有有用 context。

**來源：** W1J.results 各方法的 w1a／w1b 與 epsilon_m_calibration；stage6/STAGE6_PLAN_DRAFT.md:295、:322；stage6/agents/S6_W0/clearclip.py:7、:23、:112；ClearCLIP 原文 §3〔L1〕。

#### W1-7【中】【事實】95% 是被截斷的組比例；不是 95% 的資料或像素消失

每個 target 有 38/40 組的尖峰被 ylim 截斷，平均 clipped-point fraction 約 .01036。報告與 S6-A4 對此已有揭露，並在結果前決定不排除；不應現在刪除這些材料。只有兩組未截斷，無法用它們排除 clipping 對主要效應的影響。

**【推論】目前可說「固定乾淨 y-scale 下的觸頂尖峰」造成 Q 效應，不能說已得到完整無截斷 6σ 的劑量反應。** 最有價值的補充是小型共同寬 y-scale、正／負擾動與幅度敏感度；每個比較內仍固定 renderer 並檢查目標支援像素，而不是重開整套結果。1σ 也以整段 1,740 點 SD 定義，不代表每個局部背景有相同難度。

**來源：** stage6/agents/S6_W1/S6_W1_REPORT.md:39、:98；stage6/STAGE6_PLAN_DRAFT.md:348；stage6/agents/S6_W0/run_s6_w1.py:432。

#### W1-8【中】【事實】W1c 方向相容，但自然資料的重放尚不能當作機制的獨立確認

從 W1cJ.groups[*].events[*] 重算，原報告均值／中位數一致：

| 方法 | 隨機正常替換：事件等權 raw Δ | 其他事件替換：事件等權 raw Δ | 新增組等權兩者 |
|---|---:|---:|---:|
| PCW | +.00472935，340 事件 | −.03299193，334 事件 | +.00362935／−.04676353 |
| CLEAR | +.00992522，340 事件 | −.07000688，334 事件 | +.00899469／−.11065066 |
| DENOISE | +.00437068，340 事件 | −.03337157，334 事件 | +.00366812／−.04710090 |

Operation I 的 pooled 有／無其他事件差，PCW 為 +.01770884；真正同一事件同時有兩種覆蓋視窗的只有 **42 事件／11 組**。這部分 event-paired 差為 +.01754708，組等權 +.01914836；仍只是描述，視窗位移也改變 patch 位置、其他波形與參考條件。

一個具體反例是 HYDRA：同一時間點分數被複製到所有覆蓋 view，所以 within-event 差恆為 0；pooled 表卻有 **+.29422345**。這證明 pooled co-event 差可以單由事件組成產生，不能當 halo 獨立確認。

Operation II 實際替換的是**時間最近**的五個合法參考窗，並非 embedding 最相似五個；最多 22 個參考，PCW 由 oracle 乾淨段擬合。HYDRA 的 replay Δ=0 是程式沿用不依賴此參考 bank 的同一分數，不是對原始序列污染免疫的證據。

**可保留的結論：**自然事件上改換參考來源會改變分數，方向與相似副本遮蔽相容。不能稱為已追蹤並移除最相似污染 patch，也不是免標籤去污方法的效能驗證。

**來源：** W1cJ.groups[*].events[*].covering_view_scores／replay_scores；stage6/agents/S6_W0/s6_w1c_scoring.py:22、:112；stage6/agents/S6_W0/run_s6_w1c.py:183、:331、:345；stage6/agents/S6_W1/S6_W1_REPORT.md:182。

### 2.3 W2 方法 pilot：保留哪些設計、調整哪些目標

#### W2-1【嚴重】【推論】完整 W2-Q 先修 context 配對；不必停止所有方法工作

Q0–Q3 的骨架值得保留：Q1−Q0 檢驗多層特徵，Q2−Q1 檢驗額外目標，Q2−Q3 檢驗異常特異的約束是否優於一般一致性；各臂共享增廣後的正確 AD 標籤、固定 loss reduction、同折教師與不跨組折的設計，均比無匹配對照的 head 改造更可解釋。

但現在不宜直接以舊 W1b 程序啟動完整 L_context。必要前置是 W1-2／W1-3 的局部支援與接縫問題；這屬於訓練標籤有效性，不是再要求一次全面文件審查。可以先完成普通 head、資料管線、nuisance／preserve 的技術驗證，或以具名新修正案界定狹義 anti-halo pilot；不要把原 FULL_W2_Q 的歷史輸出抹除，也不要把修正後的已曝光素材稱為新獨立確認。

Q3 的 benign context 替換也要同樣檢查標籤保留與拼接品質，否則「正常 context」對照本身可能產生真正的不相容情境。實作前應把全部 hinge 所用的是 logit 或機率、配對方向及 valid mask 固定，避免不同單位與有效點數改變 λ=1 的實際意義。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:185、:193、:199、:206；本報告 W1-2／W1-3 的程式證據。

#### W2-2【中】【推論】W2-R 更值得繼續；P5 不支持放棄所有參考資訊

P5 否定的是這組摘要代理在指定訓練與守衛下的成功，沒有否定參考 token 內容。W2-R 的 C−C-shuffle 與 C−B 能問更精確的問題：**正確匹配的參考內容，是否超過同容量、同監督的距離摘要與打亂配對？**

建議保留 A／B／C／C-shuffle 一輪固定 pilot；執行前補足以下具體契約：

- q、r、q−r 究竟取原始、PCW 或正規化後哪個空間；選近鄰的空間與送入 head 的空間分開寫清楚。
- shuffle 的單位、是否同序列／同組、是否保持距離 rank／Δt／參考個數的邊際分布、固定 seed，以及訓練與推論一致的實作。不可只寫「固定規則打亂」。
- 所有訓練配對、scaler、teacher 與選擇步驟只用外折以外的來源組；P-REF／W1 計分模型須排除該組。測試序列自身的無標籤 reference bank 可按既定轉導式契約使用，不能混入該組標籤。
- 繼續保留 C−B 與正常重複守衛；補 raw 分數、固定候選預算／操作端點。P5 的 H5c 已示範單靠方法各自 IQR 的「正常傷害」敘述會失真。

這些是把既有設計變成可驗證程式所需的細節，沒有要求擴大模型搜尋。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:215、:223、:229、:230；PREF.H5c_E1F；DA.contrasts 的 UCR 配對訊號。

#### W2-3【中】【事實】query-only head 對 reference 更換自然不變，不能把這種不變直接稱為修復自參照

W2-Q 的輸入只有 query 的第 4／8／12 層 token。固定 query 時，R0 與 R1 不改變 head 輸入，因此輸出本來就相同。這種模型能避開 reference masking，但也可能完全沒有利用參考的能力。

**【推論】若主張同時保留參考價值並抵抗污染，必須有讓忽略參考的模型失敗的對照。**例如相同 query 在兩種有明確正常規則的參考下，標籤確實應不同；同時再加入不改正常規則、只增加異常副本的參考擾動。前者要求對正確參考敏感，後者要求對污染穩健。這個概念本身已有 Anlu 的反事實參考監督先例〔L4〕；本專案可研究的是其在視覺自參照污染與時間定位上的聯合限制。

因此「把抗遮蔽直接加入 W2-Q」若只測 query-only 輸出不變，會是空洞成功。比較三項性質時應使用有參考輸入的 W2-R／聯合模型，並保留 A 作必要對照。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:186、:218；Anlu 摘要〔L4〕。

#### W2-4【中】【推論】不建議立刻用 attention／PEFT 取代所有 head 對照

CLEAR 給的是有價值的取捨訊號，不是「必須從 head 改到 attention」的證據。完整 W2-Q／R 的對照能回答凍結表示中是否已含足夠訊息；若先跳到大範圍 PEFT，表現提升會混入表示、容量、訓練資料與損失改變，反而難以知道學到了什麼。

較好的順序是：**修正 probe → 小型末層分解 → 一輪同容量 head／配對比較 → 有明確瓶頸時做受限 PEFT。**若 Owner 優先創新，最值得提前的是小型機制分解與一個聯合選擇性目標，不是把 31 個元件逐一微調。第 3 節給出可凍結的最小實驗。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:210、:213；stage6/agents/S6_W0/clearclip.py:7；stage7/COMPONENT_CATALOG.md:23；本報告 W1-6。

### 2.4 Stage 7：巢狀組合、交互作用與 EDB

#### S7-1【輕】【事實】來源組切分與外折選擇資料流正確，589／286 可重現

從既有 manifest 與 lineage exclusion 重建得到 **589 個 logical IDs、286 個來源組、排除 11 個 IDs**：

| 外折 | 序列數 | 來源組數 | UCR 序列 | TSB-MULTI 序列 | TSB-SINGLE 序列 |
|---|---:|---:|---:|---:|---:|
| 1 | 94 | 61 | 29 | 32 | 33 |
| 2 | 175 | 54 | 101 | 33 | 41 |
| 3 | 128 | 58 | 60 | 40 | 28 |
| 4 | 110 | 56 | 37 | 39 | 34 |
| 5 | 82 | 57 | 19 | 38 | 25 |
| 合計 | 589 | 286 | 246 | 182 | 161 |

fold 公式與預登記一致，差為 0。分層分別涉及 47／158／112 組；30 組跨分層，不能把分層組數相加當成獨立樣本數。

程式先建立 test IDs，再只把補集交給 nested_select。event_count 用於分層守衛與報告，未作測試時方法路由。固定零樣本元件的全池 score／metric cache 本身不是洩漏，關鍵是選擇時只能讀訓練折 IDs。對這種固定候選的選擇器，外折包住選擇已構成所需的 nested 評估，無須只為名稱另加第三層 CV。

**來源：** stage7/agents/S7_P1/s7_p1.py:1712、:1717、:1863、:2017；stage4/data_manifests/dev_series_v1.csv 的 id／dataset／eva_member／event_count；stage4/data_manifests/groups_v1.csv 的 series_id／dataset／group_id；stage5/p5_training_lineage_exclusion_v1.csv 的 group。

#### S7-2【嚴重】【事實】Eva 350／343 比較母體必須先修正，現有 helper 可以造成虛假平均增益

11 個 lineage-excluded IDs 中有 **7 個 TSB-AD-U Eva IDs、4 個 UCR IDs**，新組合最多只能評 **Eva 343**。但 PREREG §5 仍稱官方 Eva 350；表格 helper 對每個方法各自略過 missing／NaN，沒有固定共同母體。

已用純數值反例檢查：baseline 在 a=.6、b=.2，final 只有 a=.6，同傳 eva_ids=[a,b]，函式會列 baseline=.4、final=.6；兩列 n_eva_series 都是 2，n_valid 分別 2、1。共同序列 a 沒有任何增益，表格卻看似 +.2。**這是已確認的 helper 行為，不是聲稱本研究已發布這張錯表。**

正式主表應先固定 lineage-eligible Eva 343，再取所有比較臂的共同有效集合。完整 Eva 350 舊表可另列歷史參照，不可與新 343 直接相減或排名。不要為補滿 350 而重納入被排除的 7 條。

**來源：** stage7/PREREG_S7.md:85、:121；stage7/agents/S7_P1/run_s7_phase1.py:203；stage7/agents/S7_P1/s7_p1.py:2194。

#### S7-3【中】【事實】目前的評估鎖有效；解除時仍須接上新串流 store 的完整流程

run_s7_phase1.py 的 run 目前明確拋出 PermissionError，禁止候選指標、選擇與評估；這是依 S7-A3 刻意暫停，不是因為「尚無結果」而扣分。串流 store 也檢查 score 集合、dtype、shape、hash，B0 指標守衛會核對實際分數 SHA。

但舊 runner helper 仍引用 token cache／meta.json；新做法已改成 point-score store。因此不能只刪掉 PermissionError 就開跑。最小端到端檢查應涵蓋：

1. 正式 point-store loader → 共同失敗 mask → 五折選擇 → OOF → 全池 final selection → 同母體 Eva 表。
2. 改動某外折標籤不改變該折選出的組合，只改變其評分。
3. H1 gate-off 的 no-op 語義：儲存的 H1 分數可能是 B0，不能讀回後當作真 expert 再與「當前已選組合」融合。
4. 主要候選白名單與敏感度分離；儲存 338 臂不代表可以從 338 臂自由選。
5. 空集合／NaN 在判定前 fail-closed。現有 classify_primary_result(nan,nan,nan,{}) 會落入 POSITIVE_SMALL，已以純函式重現，須封堵。

既有 51/51 是提交報告中的執行紀錄，本次沒有重跑 CUDA，不宣稱獨立重現它。這裡要求的是實際將要執行的接線驗證，毋須再做一輪泛泛的文件審查。

**來源：** stage7/agents/S7_P1/run_s7_phase1.py:109、:237；stage7/agents/S7_P1/s7_p1.py:1805、:2270；stage7/agents/S7_P1/s7_streaming_scores.py:329、:361、:505；stage7/agents/S7_P1/S7_P1_REPORT.md:15、:73、:82。

#### S7-4【中】【事實】H1 准入條件可能在看效能前就結構性排除有用的少數族群專家

H1 在 ACF gate-off 時令 expert=current，correlation 記為 1；全體逐序列 Pearson 的中位數又必須 <.5。只要超過半數序列 gate-off，H1 必定不被准入。

純數值反例：10 個獨立組中 6 個 gate-off，另外 4 個 active expert 各比 visual 高 .10，且分數反相關。全體 oracle gap=.04，達到 .03，但 median Pearson≈1，仍被拒絕。

**【推論】這不違反現有預登記，但可能違反「讓少數週期來源受益」的原意。**應在指標出現前決定政策：若保留現規則，負結果只能說此 gate 未准入，不能說 MP 無互補性；若要調整，可把 correlation 改在 gate-on 子集估計、報 active 組數，仍用全體訓練資料計算 gap、Δ 與分層守衛。相關性也只是粗略 proxy，不能保證秩融合有效。

**來源：** stage7/PREREG_S7.md:50、:54、:107；stage7/agents/S7_P1/s7_p1.py:1636、:1920。

#### S7-5【中】【推論】R→T 貪婪可保留為有界工程策略，但不能把獨立元件的增益當可相加

現有順序與門檻忠於文字：先取該槽平均增益最大者，再檢查 +.01、CI 與守衛；最大者不合格就留空，不改挑次大者。這是合法的預定演算法，不是實作錯誤。

其限制是：R 單獨未達 .01、但 R×T 有效時會被漏掉；R 在原表示下有利，也可能在 T 改變表示／近鄰幾何後反轉。W1 的非加性與 CLEAR 取捨讓此問題有實質動機，但 **Phase 1 正式 T 槽只有 T7，沒有 CLEAR**，不能因新結果就把 CLEAR 插入已凍結候選。

建議對 S7-A3 規定將計算的 **5 個 R 水準（含 none）×2 個 T7 水準**，事前加一張描述性交互作用表：

**J(R,T)=M(R,T)−M(R,0)−M(0,T)+M(0,0)。**

它不改主要 greedy 結果。若希望改成 10 格 joint inner selection，現在具名修正也合理，但外折須完整包住新選擇器；沒有必要把改 joint search 強列為本輪開跑條件。後續納入 CLEAR／PEFT 時，R×表示必須重算，不能移用原 CLIP 下的「最佳 R」。

**來源：** stage7/PREREG_S7.md:13、:43、:56；stage7/agents/S7_P1/s7_p1.py:1669、:1902、:1977；本報告 W1-5／W1-6。

#### S7-6【中】【事實】block-min 不等於統計獨立，現有 W1 素材甚至會使它完全不啟動

block-min 用 starts // 960 分組。它限制同一固定區塊的重複計數，不能保證區塊獨立，也不能保證一個長事件只算一次：跨三區塊的長事件仍可提供三個近鄰。元件目錄目前的說法太強。

另外，W1 的 reference starts 為 0,60,…,1260，共 22 槽；除以 960 後只有 block 0、1。Stage 7 少於三個有效區塊就 fallback B0，因此**若直接搬用 W1 探針測 R1b，它必定退回 B0**。此行為已用實際 reducer 的純數值輸入重現，輸出逐值等於 B0。

機制驗證前應凍結更長的 reference 支援，讓所有指定干預都有足夠有效 blocks；同副本群在單區塊／跨區塊、正常重複／異常副本應成對比較，並報 effective blocks、每 block 參考數、fallback 比例。這不需要改 Phase 1 benchmark primary，也不能事後挑容易成功的 probe。

**來源：** stage7/COMPONENT_CATALOG.md:91；stage6/agents/S6_W0/w1_probes.py:17；stage7/agents/S7_P1/s7_p1.py:368、:389、:1086；stage7/STAGE7_BRIEF.md:31。

#### S7-7【中】【推論】目前的 OOF CI 是條件性探索區間，不涵蓋整個 selector 的不確定性

summarize_oof 直接對已產生的 OOF 組差值 bootstrap，沒有在 bootstrap 內重新選組合。這能呈現固定 folds、固定 OOF 預測下的來源組變異；重疊訓練集合與硬閘門的選擇變異未完整納入。

應保留預定點估計及判定，同時把 CI 的條件性、已曝光性寫清楚，報五折選擇頻率。若要更強的選模流程泛化主張，可利用已快取的逐序列指標做重抽／重選敏感度，不需重跑 encoder。內層未校正所有候選的 CI 本身不構成外折洩漏；它只是選擇規則，不能另當作元件的正式顯著性檢定。

**來源：** stage7/agents/S7_P1/s7_p1.py:1677、:2155；stage7/PREREG_S7.md:25、:68、:76。

#### S7-8【輕】【事實】P5 STOP 後將 EDB 分配給 Stage 7 有合理程序依據

分配記錄在 P5 STOP 後、Stage 6 W2 結果前，沒有證據顯示以 EDB 效能選擇受測方法，故不應撤銷分配。但「從未使用／從未讀標籤」應精確化：custodian 已解析 annotation 作格式稽核，主模型已看到 87 筆 ambiguous exclusions、0 unpaired exclusions、2 個有效群等彙總。

正確說法是：**尚未產生模型效能、未向建模端釋放逐點標籤；已做保管區格式稽核並披露彙總資訊。**這種格式曝光本身不等於效能洩漏，但也不是完全零曝光。EDB 的歷史血緣不確定性仍在，結論維持 TRANSFER_。

**來源：** stage5/STAGE5_LOG.md:85；stage5/PREREG_S5_P5.md:527；stage5/agents/S5_DATA/EDB_EXPOSURE_LOG_V1.md:6、:8。

#### S7-9【嚴重】【事實】EDB 稽核器、正式標籤轉換器與凍結收據尚未構成同一套 Stage 7 契約

目前 E1-G 的 raw-aux 稽核器與真正解封用的 converter 不是同一解析核心：前者按 (type,direction) 計數，契約允許計數大於一；後者使用 normalized-signature schema，遇同 family nested start 會拒絕。因此 E1-G regex 修正後通過，**不能自動推出正式逐點標籤也符合相同語義**。

正式 unseal 仍固定 13 個 P5 方法與 P5 receipt schema；Stage 7 的 final composition、B0、次要臂需要自己的精確 universe。舊 roster receipt 也仍是較早狀態，不能當作本次最新通過證據。

**EDB 評分／解封前必須完成：**

- 共享同一 frozen codebook／解析核心，驗證型別、方向、其他 lead、nested 計數與跨 40,000 點分段的邊界。
- 新 Stage 7 外部預登記：受測組合／選擇流程、primary comparison、病人等權 estimand、最小效果、共同有效 segments 與排除規則。
- 對應最新非識別 roster、全部實際依賴程式與設定、checkpoint／組合、逐檔分數的凍結收據；收據先推送，再解封。
- 維持既有 fail-closed 門檻；若仍不足有效群，報 CONFIRM_BLOCKED／契約阻擋，不以放寬排除追回樣本。

這些是 **EDB 階段的阻擋項**，不是要求暫停 W2／Stage 7 的 DEV 工作。

**來源：** stage5/agents/S5_DATA/edb_e1g_contract.py:158；stage5/agents/S5_DATA/unseal_edb_p5_after_score_freeze.py:36、:82、:775、:913；stage5/agents/S5_DATA/wfdb_st_episode_labels.py:193、:348；stage5/PREREG_S5_P5.md:476；stage7/PREREG_S7.md:86。

### 2.5 論文主軸、主張帳本與拒稿風險

#### PAPER-1【中】【推論】目前最站得住的是受控診斷與取捨，方法成功仍待建立

最可辯護的主軸是：

> **視覺時間序列異常偵測中，視窗內證據傳遞與跨視窗自參照如何共同影響分數，以及降低一種錯誤為何可能惡化另一種。**

可考慮的標題方向：*Temporal Attribution and Self-Reference in Visual Time-Series Anomaly Detection: Controlled Interventions and Transfer Limits*。

目前可支撐三項貢獻：

1. **受控介入協議：**在真實正常背景上分別操作 query context 與 reference copies，固定幾何／參考配置，並以正常重複、不相似參考與原始尺度交叉檢查。W1b 在修正前不能納入「乾淨的有用 context 識別」貢獻。
2. **具體的取捨證據：**Q 膨脹與 R 遮蔽的管線非加性，以及部分末層刪除讓 halo 降低、遮蔽加重的現象。此貢獻可超過單純「近鄰會被副本遮蔽」，但需與已知 twin-freak、dense CLIP 先例分開。
3. **有條件的負結果與方法邊界：**RR 增量不足、正常重複特異性未建立、外部／回歸失敗與守衛未通過。價值在於對照、可重現性與限定清楚，不在審查輪數或嘗試數量。

Stage 7 若有效，可成為強工程基線與實用增益；只有再證明其改善對應的失效，才宜稱「機制導向優化成功」。若 W2 最終同時改善機制與真實任務，才把新方法升為主要貢獻。

**來源：** PREF.H5a_E1F、PREF.H5b_standardized_proxies；W1J.results；stage7/STAGE7_BRIEF.md:8；paper/CLAIMS_LEDGER.md:139；文獻 L1、L2、L3、L6、L7。

#### PAPER-2【中】【事實】CLAIMS_LEDGER 仍停在結果前，必須更新狀態而不是直接把 pending 全改 supported

建議在保留原始日期的基礎上，追加本 commit 的證據欄：

| 帳本項目 | 應更新為 | 必須保留的限制 |
|---|---|---|
| I01：H5a | 所測 P-REF 支持相似性特異的分數遮蔽 | 16 組、人工參考介入、非所有自然事件；不是首創 twin-freak |
| I02：H5b | 未達預定特異性判準 | 不等於距離剖面不可能區分；保留 TDR CI 與 ΔR3 反例 |
| I03：RR 方法／H5c | P5 STOP；增量條件未通過；P-REF 未修復 | +.0996 開發收益仍保留；H5c 正常重複是固定尺度相對守衛 |
| I04：P5 外部主試驗 | 因 STOP 未執行，非外部 FAIL | EDB 另分配 Stage 7，尚待專用規格 |
| I05：TD／LBO 等診斷臂 | 最終報告稱已納入 | 完整逐序列數值／執行碼尚未公開，勿稱本輪已重現 |
| I06：W1a Q×R | Q 膨脹與 R 遮蔽支持；I 有探索性非加性 | 真實背景的半合成介入；不是自然發生率或 attention 唯一因果 |
| I07：W1b | 數值判準通過；probe-validity 有待修正 | 完整讀出含變動 patch，局部負對照陽性 |
| I08：W1c | 已完成描述性重放，方向相容 | 配對不足、時間最近參考、oracle 正常 PCW、HYDRA 技術零差 |
| I09／I10：W2 | 尚未開始；設計須按本報告局部修正 | 不可提前宣稱方法有效 |
| I11：W3-mini | 因 DENOISE 規格缺口停止，尚無完整結果 | 不推定骨幹優劣；技術修正／恢復與結論分開 |
| 新增 CLEAR 項 | 部分末層消融呈現三項取捨 | 非完整 ClearCLIP；非純 context 介入；C_ctx 本身有混淆 |
| Stage 7 新項 | 固定候選的巢狀工程探索，尚未評估 | 已曝光 DEV、Eva 343 共同母體、EDB 僅轉移 |

帳本 §3「P-REF 未出」「Q×R 未並測」「目前零真實資料證據」也要更新：已有**真實素材上的受控半合成證據**，但尚無自然情境下的獨立因果確認。這兩種說法都要精確，不宜從一個極端跳到另一個極端。

**來源：** paper/CLAIMS_LEDGER.md:121、:145、:163；stage5/agents/S5_P5/results_final/p5_development_report.md:39；stage6/agents/S6_W1/S6_W1_REPORT.md:218。PR 首頁摘要與元件目錄宜同步追加最新狀態，保留結果前設計的歷史資訊。

#### PAPER-3【中】【推論】最可能的拒稿理由及優先補實驗

| 拒稿理由 | 現有證據為何仍不夠 | 最值得補的對應工作 |
|---|---|---|
| **核心 contextual 識別被局部訊號混淆；三效應共因只是故事** | W1b 的直接輸入支援不一致；CLEAR 聯合改多個部件與 PCW | 修正版 W1b＋少量末層／傳遞路徑分解，見實驗 E1 |
| **方法新穎性不足，或只是既有元件在弱基線上堆疊** | 近鄰污染、query–reference 殘差、content/context 分解均有先例 | 同容量、同資料的聯合選擇性目標，對強 B0／Stage 7 比較，見 E2 |
| **對曝光 DEV 的多輪適應，不能支持泛化或實用價值** | P1–P5、W1、W2、S7 共用研究歷史；EDB 只是一個 ECG 轉移環境 | 一次凍結的自然事件任務／外部轉移，候選預算與成本並列，見 E3 |

不建議以增加更多相似的 DEV 消融回應第三點；新增十個表示或閘門，不能創造新的獨立驗證資料。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:13、:235；stage7/STAGE7_BRIEF.md:25；本報告 W1-2、W1-6、S7-8；文獻 L1–L7。

### 2.6 研究流程：審查確實改善品質，但仍有哪些自由度

#### FLOW-1【中】【事實】「全部錯誤都在結果前修正」的總括聲明不準確

stage5/STAGE5_LOG.md:67 說所有修正發生在任何評估產物之前；但 stage5/agents/S5_P5/results_final/p5_development_report.md:34 明記 D-A 完成後的 D-B APP forward 修正，:35 記 evaluator return 修正，:36／:37 記 P-REF 與 P-REAL 後續機械問題。

這不等於效果驅動調參。較精確的說法是：S1 等主要規格偏離在 D-A／D-B 指標前被發現並修復；後續錯誤按報告所列時點修復，保留舊工件與限定重跑範圍。每次還須說清楚**主模型與實作代理各自已能接觸哪些結果**，不能只用「主模型尚未收到」代表全團隊零資訊。

**來源：** stage5/STAGE5_LOG.md:59、:67；stage5/agents/S5_P5/results_final/p5_development_report.md:12、:29、:34。

#### FLOW-2【中】【推論】逐輪預登記控制當輪選擇，不會消除跨輪適應

同一批 DEV 被反覆用來改研究問題、選取探針、決定 loss、來源子集與下一階段候選。每輪在數字前寫規則是有價值的，但其效果是限制**當輪**自由度；不會使新的 DEV-B、OOF 或新 fold salt 成為獨立資料。

目前正確的做法是繼續稱「已曝光 DEV 上的巢狀／組外探索」，凍結一個有限的候選白名單與停止條件。敏感度臂可完整報告，不可看完後升為 primary。Stage 7 的 338 臂 score store 尤須與可選集合明確分開。

若未來在看到 W2 與 Stage 7 後才選一個送 EDB，必須事先把這個選擇流程也寫入外部規格；否則不能把「最終方法事前凍結」誤寫成「方法本身未經多輪適應」。這不要求放棄 EDB，而是限定其估計對象。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:13、:235；stage7/PREREG_S7.md:5、:66、:76、:131；stage7/agents/S7_P1/S7_P1_REPORT.md:15。

#### FLOW-3【中】【推論】九輪審查與不同模型審查不是九次獨立實驗

本輪已看到程式審查有實際價值：S1 專家輸入、CUDA 參考子集、校準來源、輸出契約等錯誤被攔截。但審查者可以共享同一錯誤前提；例如 W1b 的中央欄檢查與完整讀出支援不一致，仍穿過多輪審查。

應把「通過哪個檢查」與「科學上識別了什麼」分開。最有效的改善是把研究假說的關鍵契約做成可失敗的檢查：完整像素支援、局部替代解釋、same-group fold 邊界、真正執行碼 hash、共同比較母體。不要用通過測試的數量替代這些條件。

**來源：** stage5/agents/S5_P5_AUDIT/S5_P5_CODE_AUDIT.md:14、:18、:51；stage6/agents/S6_AUDIT/S6_PRE_RUN_AUDIT_3.md:16、:24、:27；本報告 W1-2、P5-7、S7-2。

#### FLOW-4【中】【事實】不同尺度、讀出與指標契約仍須隔離主張

P5／W1 的 lab 契約與 Stage 7 官方 harness 不同。Stage 7 明定 whole-series、官方 find_length_rank 的 VUS 視窗與組等權選擇；W1 以 oracle 乾淨素材、22 個參考與固定錨點尺度進行局部介入。W1 的 2.6 倍或 P5 的 +.100 不能直接移作 Stage 7 官方表預期收益。

**【推論】若一項元件要叫「修復某機制」，至少要同時交代其受控探針與自然任務效應；兩者不一致也是可寫的結果。**排序改善不等於定位改善，分數增量不等於 FPR，點守衛不等於非劣性。這些不是額外的安全門檻，而是避免同一數字回答了不同問題。

**來源：** stage7/PREREG_S7.md:15；stage7/COMPONENT_CATALOG.md:17；stage6/STAGE6_PLAN_DRAFT.md:42、:60、:77；PREF.H5c_E1F。

## 3. 值得優先發展的創新點與最小實驗

### 3.1【中】【推論】真正值得爭取的新意：選擇性使用關係證據，而非再做一個泛用 gate

值得追的是以下可被否證的命題：

> **相同局部內容的分數，應對無關共窗事件穩定、對有意義的正常規則差異敏感，而且不因參考池新增異常副本就被抵銷。這三種要求能否在同一視覺 TSAD 模型中同時達成？**

它比「halo 越低越好」或「重複的參考都應去掉」更有辨識力。CLEAR 表明單一改動可能有相反後果；P5 表明冗餘代理不等於語義上的可靠度；UCR 的正向 RR 分層訊號又表明不能直接丟掉參考資訊。這是繼續研究的實質理由。

不過，概念零件已有直接先例：

| 已核對先例 | 不能據為首創的內容 | 本專案仍可問的問題 |
|---|---|---|
| ClearCLIP〔L1〕、DeCLIP〔L6〕 | 改末層改善 dense 特徵；分開 content／context | 時間位置錯誤傳遞、context 保留與副本遮蔽是否有可分解取捨 |
| HYDRA〔L2〕 | repeated anomalies／twin-freak、污染參照與階層處理 | 視覺 token 的情境與參考交互、正常重複保護 |
| InCTRL〔L3〕 | query–reference 殘差、凍結視覺骨幹上學異常分數 | 受污染自參照中的配對正確性與時間關係 |
| Anlu〔L4〕 | 以同一 query 配不同參考規則、強迫模型使用參考 | 同時容忍污染副本、保留有效規則差異及位置歸屬 |
| CAPS〔L5〕 | context-dependent anomaly、配對式反事實監督 | 經驗證的診斷契約，以及 Q×R 聯合訓練是否超出一般增廣 |
| BoundarySupport 作者實作〔L7〕 | 利用像素保留位置的 altered-context 特徵增補正常支持 | 這種支持在長時間事件與自參照污染下會不會轉為遮蔽 |

**新穎性判斷是有限文獻核對後的推論，非「未搜到即首創」。**本輪特別補查了 DeCLIP：它已直接分離 content/context，故「雙分支、解耦或 attention gate」本身不宜當方法主要新意。較可守的是具體的**聯合選擇性契約、可識別的配對控制與新方法確實跨過取捨的證據**。Stage 7 組合既有元件也可有實用價值，無須為追求全新架構而無限延後，但不能僅靠組合名稱主張概念首創。

**來源：** W1J、PREF、DA.contrasts；下列已核對的一手文獻 L1–L7。

### 3.2【中】【推論】E1，最高優先：修正 context 識別並拆開 CLEAR 的取捨來源

**要回答的問題：**目前的取捨究竟來自末層 residual、FFN、attention affinity、距離幾何，還是讀出／拼接訊號？

**最小設計：**

- 先凍結修正版 W1b。固定所有真正進入讀出的像素支援；保留原 probe 作歷史敏感度，不從效果挑組。局部控制陽性時，報其含義，不以「CI 含 .5」認定無捷徑。
- 用同一小批素材，做 residual 保留／移除 × FFN 保留／移除的 2×2，attention affinity 先固定原 QK；另加一個忠於原作者規格的完整 ClearCLIP 參照。不要一次掃很多層與 head。
- 用兩個預先區分的分析契約：固定乾淨基準幾何作歸因；各表示重新擬合合理 PCW 作完整管線比較。記錄最近參考身分、距離及切換頻率。
- 若要進一步說是 context 傳遞，補小型已知干預位置的 key-block／activation-patching 診斷，配同數量的無關位置控制。這類 oracle mask 只用來識別機制，不包裝成可部署方法。
- 同時報正常 ΔQ、修正版 C_ctx、弱目標遮蔽、正常重複與 raw 分數；Q/R 指標不分散到不同素材上挑最佳。

**成功判準：**先判定原取捨能否在修正讀出、raw 尺度及匹配對照下重現；再判定哪個單因子／交互項能解釋三項改變。若 residual-only 便重現效果，而 attention affinity 無額外證據，論文歸因應指向 residual 路徑；若所有變體只沿取捨曲線移動，也是一個清楚的機制結果。這一實驗不要求立即找到新最佳偵測器。

**來源與動機：** 本報告 W1-2、W1-3、W1-6；stage6/agents/S6_W0/clearclip.py:7；文獻 L1、L6。它能直接解決目前最容易被拒稿的因果識別缺口，優先於再增加多個 backbone。

### 3.3【中】【推論】E2，方法優先：在有參考輸入的模型上加入「污染不應抵銷異常」的選擇性目標

**要做什麼：**以 W2-R 的 query／reference 配對 head 為基底，保留局部內容與情境關係，將 W2-Q 的有效配對目標與參考側目標放進同一個有界 pilot。凍結 backbone 先做；不必先投入全模型微調。

在訓練折內建立正常／異常目標 × 正常重複／異常副本 × 相鄰／分散布局的控制，形狀、數量與擾動程序匹配。除了現有 L_AD、L_nuisance、修正後的 L_context，可定義：

- **異常副本保留：**對已知異常目標，懲罰 s(q,R_clean)−s(q,R_copy) 超過預定容許值。
- **正常重複保護：**對已知正常目標，懲罰 s(q,R_repeat)−s(q,R_clean) 的不必要上升。
- **必要的參考敏感性：**加入正常規則確實不同、同一 query 標籤應改變的對照，避免模型以完全忽略參考取得表面上的抗遮蔽。

所有臂都看到相同增廣資料及 AD 標籤；新增的是配對約束。保留 A、B、C、C-shuffle，若增加聯合目標，只加 **C-joint 與同容量 C-joint-shuffle** 這一對；權重、reduction、訓練預算及停止條件在新數字前凍結，不展開架構搜尋。若單純 head 已成功，就不需把 PEFT 當成必要賣點；若內容資訊在中層可讀出、但現有讀出仍有明確瓶頸，再登記有限層／有限 rank 的 PEFT 與同容量 head 對照。

**建議的成功判準：**以下是下一輪可採用的契約，不是回溯改寫 P5／W1 門檻。

| 要證明的性質 | 最低必要比較 |
|---|---|
| 非一般增廣或容量效果 | joint 勝相同資料的 C；正確配對勝 joint-shuffle |
| 正常位置不被強事件拖高 | 正常 ΔQ 或自然 halo 指數的配對下降 CI 排除 0 |
| 異常不被其副本抵銷 | 遮蔽損失下降，同時報原始距離／分數與固定尺度 |
| 正常重複仍被接受 | 正常重複守衛通過；若寫「不劣」，使用事先 margin 的單尾 CI，而非只看點估計 |
| 真正保留有用關係 | 修正版 context／參考規則任務有正向辨識能力，query-only 不能輕易通過 |
| 不只修好人造探針 | 固定 p=1% 候選預算事件召回改善，長事件覆蓋與官方 VUS／AP 守衛同時滿足 |

margin 必須依測量尺度與實用容許損失事先選定。可沿用現有覆蓋點守衛作探索門檻，但若要升格成「保留能力」的統計主張，需另有非劣性規則及足夠精度。不能以一個 method-specific z 成功取代全部六項。

**來源與新意邊界：** W2-R 計畫 §5；PREF.H5c_E1F；DA.contrasts；文獻 L3–L6。值得爭取的是污染／正常重複／情境敏感性的聯合選擇性，而非殘差、gating 或反事實監督概念首創。

### 3.4【中】【推論】E3，投稿前最有價值：同契約的自然事件效用與一次凍結轉移

Stage 7 可作強工程基線；W2 若提出新方法，應與 B0、合理的 Stage 7 組合、query-only、距離摘要 B、正確／打亂配對共同比較，使用相同資料、官方 harness、共同有效 IDs 與計算成本。

主要實用終點宜接回 ViT4TS 的候選篩選角色：固定 p=1% 的事件召回，並報 p=.5／1／2／5／10% 完整曲線、唯一時間點覆蓋、長短事件、誤報負擔及推論成本。短事件上的 VUS 增益若以漏掉長事件交換，應完整呈現。

EDB 契約完成後可測**一個事前凍結的 Stage 7 組合或預先登記的選擇流程**，保留 TRANSFER_ 與 ECG 範圍。若追求一般跨領域方法主張，仍需要不反覆參與設計的新來源／新領域；EDB 成功也無法單獨完成這件事。現階段不必為等新資料停止 DEV，但投稿文字要按實際證據範圍寫。

**成功判準：**方法在來源組外測與凍結轉移上的預定端點均有可用增益、沒有觸發保護條件，且在成本相當時仍勝強基線。若只有人造探針改善、自然效用不改善，就收斂為機制診斷論文，保留負結果。

**來源：** stage6/STAGE6_PLAN_DRAFT.md:60、:67；stage7/PREREG_S7.md:68、:84；stage5/STAGE5_LOG.md:85。

## 4. 三份執行清單

### （1）W2 與 Stage 7 開跑前必須修正

以下按真正依賴關係列出；不是要求所有工作一起停下等待 EDB。

1. **【嚴重】【推論】完整 W2-Q 訓練前：修正 W1b 的完整 patch 支援與配對標籤有效性。**固定新 probe 版本、呈現局部對照、驗證週期／相位適用性。保留原 FULL_W2_Q 與舊結果，另記 validity 限制；不事後重挑 23 組。來源：W1-2／W1-3；stage6/agents/S6_W0/w1_probes.py:253、stage6/agents/S6_W0/w0_checks.py:53、stage6/agents/S6_W0/run_s6_w1.py:484。
2. **【嚴重】【推論】凡重用 P5 訓練／評估管線之前：補實際執行版本與必要小型工件。**至少能驗 S1fix、fold/scaler、配對來源與指標。若 W2 採全新程式，直接查核新路徑，不必因 P5 歷史補件暫停無依賴工作。來源：P5-7。
3. **【中】【推論】W2-R 訓練前：凍結配對座標、shuffle 規則、fold 排除與成功終點。**保留 B、同容量 shuffle、正常重複與 raw／候選預算檢查；不要讓 query-only 的天然 reference 不變性成為空洞成功。來源：W2-2／W2-3；stage6/STAGE6_PLAN_DRAFT.md:215。
4. **【嚴重】【事實】Stage 7 正式評估前：固定共同 Eva 343 及共同有效 mask。**舊 Eva 350 另列歷史參照，禁止不同母體直接比較平均／排名。來源：S7-2；stage7/agents/S7_P1/s7_p1.py:2194。
5. **【中】【事實】Stage 7 正式評估前：接好 point-store runner 並驗證整條資料流。**包含 fold 隔離、H1 no-op、primary whitelist、非有限／空集合拒絕、B0 parity 與 hash；不能只刪 PermissionError。來源：S7-3；stage7/agents/S7_P1/run_s7_phase1.py:237、stage7/agents/S7_P1/s7_p1.py:1805。
6. **【中】【事實】Stage 7 的 R1b 機制探針執行前：擴大固定參考支援並記錄有效 blocks／fallback。**舊 W1 的兩個 blocks 會使元件完全不啟動；這不阻擋官方 benchmark 的既定 Phase 1。來源：S7-6；stage6/agents/S6_W0/w1_probes.py:17、stage7/agents/S7_P1/s7_p1.py:389。
7. **【嚴重】【事實】EDB 評分／解封前另行完成：共享解析核心、codebook、最新 roster、Stage 7 外部規格與逐檔凍結收據。**維持排除門檻與 TRANSFER_，目前不得拿 P5 專用 receipt 直接解封。DEV 工作可先進行。來源：S7-9；stage5/agents/S5_DATA/edb_e1g_contract.py:158、stage5/agents/S5_DATA/unseal_edb_p5_after_score_freeze.py:82、stage5/agents/S5_DATA/wfdb_st_episode_labels.py:348。

### （2）建議修改

1. **【嚴重】【事實】修正 H5b 的不可能性敘述。**改為「所測代理未達特異性判準」，保留 TDR 的寬 CI、14/16 正與 ΔR3 的反例。來源：stage5/STAGE5_LOG.md:80、:83；P5-4。
2. **【中】【事實】H5c 帶上對照、尺度與原始敏感度。**不把分數容許值未守住寫成普遍 FPR 傷害。來源：PREF.H5c_E1F；P5-5。
3. **【嚴重】【事實】W1 主報告補局部對照與完整讀出支援問題。**保留正向數字及正式分流，同時標明尚不能乾淨歸因於有用遠端 context。來源：W1J.results.pcw_k3.w1b.primary.estimates.local_detectors；W1-2／W1-3。
4. **【中】【事實】CLEAR 改稱部分末層刪除消融，補 raw 配對比較。**「取捨存在」可寫，「完整 ClearCLIP 無效／context 已被移除」不可寫。來源：stage6/agents/S6_W0/clearclip.py:7；W1-6；L1。
5. **【中】【事實】W1c 補 within-event 配對數、時間最近參考與 HYDRA 零差語義。**不能把 pooled 表當 halo 獨立重現。來源：W1-8；stage6/agents/S6_W0/s6_w1c_scoring.py:22、stage6/agents/S6_W0/run_s6_w1c.py:331。
6. **【中】【推論】在 H1 數字前決定 correlation gate 的政策。**可維持保守原規則，或具名改成 active 子集 correlation、全體 gain／guard；不可看完效果再改。來源：S7-4；stage7/agents/S7_P1/s7_p1.py:1636。
7. **【中】【推論】加固定 R×T7 描述性交互作用表，保留既定主要搜尋。**block-min 改稱不同固定時間區塊，不稱統計獨立或每長事件只算一次。來源：S7-5／S7-6；stage7/COMPONENT_CATALOG.md:91。
8. **【中】【事實】更新 CLAIMS_LEDGER、PR 摘要及歷史時態。**P5 STOP、W1 支持範圍、W1b validity、W3 尚未完成與 S7 未評估並列；不再留「全部 pending」或「全部已建立」兩種失真。來源：PAPER-2；paper/CLAIMS_LEDGER.md:121。
9. **【中】【事實】更正修正時序與 EDB 曝光措辭。**區分 S1 在 D-A 前修復、後續機械修正、主模型／worker 已見資訊；EDB 是未出效能與未釋放逐點標籤，不是完全沒解析過 annotation。來源：FLOW-1、S7-8。
10. **【中】【推論】停止條件與統計解讀寫清楚。**內層 CI 是 selector 規則；固定 OOF bootstrap 是條件性探索；點守衛不是非劣性。來源：S7-7、FLOW-2。

### （3）可留到之後

1. **【中】【推論】大規模 PEFT／多 backbone 搜尋。**先完成 E1、單輪 E2；W3 的既定技術修復可繼續，但不必把更多表示加進主要搜尋。來源：W2-4；stage6/STAGE6_PLAN_DRAFT.md:213。
2. **【中】【推論】完整 selector-aware 重抽與重選、多種 fold 分割。**可在快取分數上做敏感度；不應因尚未完成就否定目前有明確限定的 DEV 點估計。來源：S7-7。
3. **【中】【推論】正常／異常 × 相鄰／分散的完整可識別性研究，以及摘要碰撞反例。**可用同距離摘要但不同正確標籤的例子證明某個摘要映射丟資訊；不能外推成所有 label-free 方法不可能。來源：P5-4、W2-3；L4。
4. **【中】【推論】CLEAR／attention 與 R 槽的全面交叉 Phase 2。**有 E1 指向後再擴充，不沿用原 CLIP 的 R 排名。來源：S7-5、E1。
5. **【中】【推論】新領域的真正未曝光外部確認與正式操作點保證。**是較強泛化／部署主張的必要證據，但不必阻擋目前被明確標示為探索的研究。來源：E3；stage7/PREREG_S7.md:86。

## 附錄 A：重算範圍與可重現性說明

**【輕】【事實】本次重算分為四層，沒有混稱為完整模型重現。**

| 項目 | 實際讀取與計算 | 能驗證什麼 | 不能驗證什麼 |
|---|---|---|---|
| P5 130 個對比 | DA 的 2 個組差向量、DB 的 13 個病人／domain 差向量、PREF 的 115 個組值對比 | 已提交差值的平均、bootstrap CI、方向與判定 | 未公開逐點／逐序列 VUS、最終 trainer 與 evaluator |
| P5 RR−old | 兩個匿名組差向量相減，與已報 CI 對照 | 在相同排序假設下的配對算術 | 缺 group IDs，不能獨立證明配對身份 |
| W1 | raw_scores、anchor_scores、逐組四格，重建 IQR／ε與效果 | 39 個已報摘要、分流、尺度與新增配對敏感度 | 未重新 encode；不能用算術一致證明 probe 語義有效 |
| W1c | 每組每事件的 covering-view 與 replay scores | 報告均值、真正配對數、組等權敏感度 | 原始自然資料上的全部反事實或完整模型效能 |
| Stage 7 | manifest cohort、fold 公式、選擇資料流、小型函式反例 | 589／286、Eva343、fallback／table／NaN 行為 | CUDA、整池 B0 parity、新 runner 完整執行與候選效果 |

P5 沿用其公開 seeds：D-A 202712100501、D-B 202712100504、P-REF 202712100503；10,000 次組／病人重抽。W1 已報摘要沿用原分析 seed；新增 CLEAR 配對與 D−B CI 使用 20262215；raw interaction 的所列敏感度 CI 使用 20261228。所有新增分析均標為事後探索，未改動預登記判定。

組級 paired bootstrap 的核心為：先在序列內算相同兩臂之差，再組內平均，對來源組的差值向量有放回抽樣，取每次組平均的 2.5／97.5 百分位。若輸入本來已是 group_values／unit_differences，本次從該層開始；P5 不冒稱從缺失的逐序列表重新建立分組。

## 附錄 B：本輪核對的一手文獻

以下只引用實際讀到的一手內容。文獻缺少某功能的判斷限定於所讀範圍，不以搜尋缺席證明不存在。

| 編號 | 一手來源與本輪讀取程度 | 本報告使用的事實 |
|---|---|---|
| L1 | [ClearCLIP，arXiv:2407.12442v1 全文](https://arxiv.org/html/2407.12442v1)，§3 與摘要 | 原方法列移除 residual、self-self attention、移除 FFN 三項；目的為 dense segmentation |
| L2 | [HYDRA，作者提供 PACMMOD／SIGMOD 2026 論文](https://paparrizos.org/papers/HuangSIGMOD26a.pdf)，摘要、導論與方法描述 | 明確討論 repeated anomalies／twin-freak、污染與階層參考／多尺度方法；DOI 10.1145/3802074 |
| L3 | [InCTRL，CVPR 2024 官方論文](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhu_Toward_Generalist_Anomaly_Detection_via_In-context_Residual_Learning_with_Few-shot_CVPR_2024_paper.pdf)，摘要及方法節 | 以 few-shot 正常 sample prompts、patch／image residual 與少量可訓練模組作泛用 AD |
| L4 | [Anlu，arXiv:2610.06180](https://arxiv.org/abs/2610.06180)，arXiv 索引摘要；全文擷取未成功 | 同一 query 配支持不同正常規則的 references，以相異標籤迫使模型使用參考；本輪不據此聲稱已核實會議收錄或全部實驗 |
| L5 | [CAPS，arXiv:2609.33610](https://arxiv.org/abs/2609.33610)，官方摘要 | 用 context-anchored 正常／異常配對、反事實重組與背景一致性恢復監督；本報告不依會議頁的不可讀內容作判斷 |
| L6 | [DeCLIP，CVPR 2025 官方論文](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_DeCLIP_Decoupled_Learning_for_Open-Vocabulary_Dense_Perception_CVPR_2025_paper.pdf)，摘要／導論；[IEEE 出版頁](https://ieeexplore.ieee.org/document/11092583/) | 明確分離 content/context 特徵，分別以 crop 與視覺模型的空間關係指導；雙分支解耦不是本專案首創 |
| L7 | [BoundarySupport 作者程式庫 README](https://github.com/jw-chae/boundary_support/blob/main/README.md)，全文 | 用 altered-context 視圖的 pixel-preserved 位置作正常支持；memory budget 與 inference 保持契約。arXiv 全文本輪未成功擷取，不宣稱核對其全部實驗 |

**【中】【推論】優先順序：先修正可識別性，再用小型分解找出可選擇的作用路徑，接著驗證聯合目標是否同時改善定位、參考穩健性與自然事件效用。**這條線值得繼續；現有結果足以支持精準的下一輪問題，但不足以把所有 context 壓掉、把所有距離代理判死，或宣稱已得到可泛化的新偵測器。



