# G｜反方論文審查：七個候選的可識別性、增量與交付風險

## 摘要（≤15 行）

- **總判決：目前沒有一個候選已證明能同時改善弱局部可分性、降低 halo 誤報並保住原 LMP 長事件能力。**
- #103 I1 支持的是「固定 renderer 下的 query-side 視窗脈絡效應」；不是純 attention 因果，也不是可部署修正。
- 數字門檻很高：#103 的 ZFUSE/TILE 已達 WS weak-local AP 0.837/0.858；#97 的 `NUM_knn1_m4` 為 0.884；不少候選只勝 LMP、不勝 P-only 或更簡單控制。
- **H1 勘誤要優先併入：** adapter 的 Q 下降僅在共同 BASE-N0-IQR 尺度成立；按各臂自己的 N0-IQR，Q 反而全部上升，HALO 超門檻率也 6/6 上升。
- K1 有可否證、零新 encode 的 memory ablation 價值；但 H2 報告不存在，不能當成已有正向結果。
- K2 是普通 hard-negative／排序蒸餾組合，已有 adapter 安全性反證；目前不應升格。
- K3 值得作小型機制檢驗，不是 detector 方法；K4 是既有 mask/rescore 的 ViT4TS 移植且依賴不可靠事件提議。
- K5 只有在不覆寫 LMP 的「定位旁路」意義上保留長事件；若不抑制 LMP，halo 誤報並未解決。
- K6 是最可行的碩論主軸，但應定位為嚴格限定的機制／評估研究，不能宣稱新 detector 或普遍解法。
- K7 的 DiD/配對不變性目標把交互作用誤當 nuisance 的風險最大；建議淘汰為主方法。
- H2、E2 addendum 均未找到；本審查不替缺失報告補造結果。全篇不讀 CONFIRM、不新增 encode、不訓練模型。

## 0. 審查口徑與已知硬基準

本審查以 base 為統計單位，並區分排序、門檻後操作點、弱局部對比、強覆蓋及事件外 FAR；不同資料／夾具間的數字只作各自報告內的比較，不拼成一個跨資料排名。材料是已曝光 DEV 或既有 H1/H2/H3；不視作盲測。

### 對候選最不利、但不能迴避的現有結果

| 證據 | 數字與審查含意 | 來源 |
|---|---|---|
| I1 因果線索 | #103 LMP-OEWK 的 H1 halo +5.03 N0-IQR = renderer −1.34 + query +6.41 + reference +0.08 + interaction −0.12；6/6 base 的 query 項為正。SAME 弱事件 hit 0.33→0.92，但局部對比 4.05→2.27。這支持 query-context 機制，不證明任何修正有效。 | #103 README:18, 100–141 |
| 強讀出對照 | #103 phase 2：LMP weak-local AP/VUS 0.624/0.574；OVL_MIN 0.748/0.666；ZFUSE 0.837/0.669；TILE_P 0.858/0.689；LMP_DIFF1 VUS 0.653。CWD 的 0.806/0.585 雖勝 LMP，仍低於 ZFUSE/TILE。 | #103 README:153–178 |
| 更簡單局部基線 | #97 WS weak-local AP：BASE_P 0.810、TILE_P 0.858、`NUM_knn1_m4` 0.884；`NUM_diff1` 是 0.497，不能拿弱的差分基線代表數值方法整體。 | F_ALTERNATIVES_REPORT.md:23, 73 |
| adapter 對照 | #99 H3D-WS：C1−LMP weak-local AP −0.022 [−0.066,+0.019]，事件外 FAR 7.1% vs 4.1%；同組 `RK(LMP+NUM)` VUS 0.769、weak-local AP 0.888，C1 為 0.530/0.559。頻率增量是合成監督、限定於頻率夾具。 | P3_RESULTS.md:7–11, 34–55, 76–80, 102 |
| 滑動門檻 | 上游 `VLM_SLIDE` 在 #101 的 WS weak recall 0.818，但 strong coverage 僅 0.546，且 N/BEN false episodes 增加；門檻移動不是無代價解法。 | #101 README:124, 148 |
| F 的局部殘差 | 6 個 DEV base 上 CTX_ANCHOR weak-local AP 0.808，與 BASE_P 0.810 幾乎相同、低於 TILE_P 0.858；WS strong coverage 0.779 vs LMP 1.000，SHIFT128 coverage 0.585 vs 1.000。 | F_ALTERNATIVES_REPORT.md:53–66 |

**回答「簡單方法會不會涵蓋候選」的總判斷：**多個候選尚無同契約比較；但現在不能把「勝過原 LMP」當增量。最低比較組至少要含 P-only、TILE、ZFUSE、OVL_MIN、`NUM_knn1_m4`、`|diff|`/LMP-DIFF、STFT/SPEC_CENT 融合、局部門檻及上游 sliding threshold，並同報弱 AP、halo FAR、強／長事件 coverage。#99 的 FREQ/FREQX 是少數目前超過已列數值／STFT 融合的窄排序訊號，不是本共同問題的安全解。

## 1. K1｜Context-matched normal memory

1. **普通組合／最近先例。**把其他參考視窗的 token 加到 kNN bank，再以距離／k-th neighbor 評分，是既有 prototype/memory augmentation 與 kNN 記憶原語的直接組合；ViT4TS/OEWK 本身已是 memory matching。可守的新問題只能是「加入處於強事件 context、但局部標籤正常的 token 是否改善條件式比較」，而非新記憶演算法。近鄰包括一般 patch-memory/nearest-neighbor anomaly detection、OEWK 及 E2 所列的 memory/rareness 方法；K1 必須證明其不是單純增大 bank 或改變最近鄰集合。
2. **簡單法能否涵蓋。**尚無 H2 結果，不能宣稱勝過任何基線。先驗門檻是 #103 的 ZFUSE/TILE、#97 `NUM_knn1_m4`；即使 K1 使 weak AP 接近 TILE，仍要證明 halo FAR 有獨立下降且長 SHIFT coverage 不退。額外正常 token 也可能只改變 kNN 次近鄰而非去除 query context；應與等容量 N0/N1 隨機 token bank、原 OEWK、P-only、OVL_MIN 同比。
3. **監督／資料契約。**合成注入位置、事件跨度及 event-free base 可讓研究者知道哪些 donor token「遠離事件」；這是 oracle 排除遮罩，不等於部署時可無監督建成同樣 memory。更嚴重的是 H2 程式按 query 的 strong type/position 選 source：`AUG_XTYPE/XPOS/ORACLE` 的選取邏輯見 `H2_ctxmem/analyze_ctxmem.py:220–235`，`AUG_ORACLE` 明確使用同型同位置 donor。若主結果倚賴這類臂，即有測試條件資訊洩漏；應只用不看 query event label/type/position 的選擇器。加入的 token 也只是合成事件序列遠端位置的 token，不能由標籤保證它們在另一種 regime 下仍「正常」。
4. **是否解決共同目標。**未驗證，而且存在反方向風險：跨位置 min matching 會讓長 SHIFT 事件內部的「平線＋階梯 context」找到正常 donor，直接把長事件解釋掉。降低某些 halo query score也可能只是把相似常態擴入記憶；必須證明 strong/long event coverage 非劣，而不只報 query distance 或弱 AP。
5. **替代解釋。**增大 bank 導致 kNN 距離普遍下降；donor 的 renderer/global scale 相似；排除事件 token 的遮罩本身改了 bank 密度；來源臂用標籤選擇造成的特定幾何匹配；受試 6 base 的 donor 分布巧合。任一項都可造成表面提升，不必代表學到 context-conditioned normality。
6. **數月／GB10 可行性。**H2 程式設計為既有 token replay、0 encode、無訓練，算力不是阻礙；若只做一個事前指定版本，數日可有初判。論文級風險在於缺獨立 base/generator 和事件語義：沒有新來源測試，最多是合成 memory ablation。
7. **最有區分力的最小實驗。**先完成 H2 的現有 cache 重放，不加新臂：固定 bank 容量，對照 (a) 遠離注入區的 context donor、(b) 同容量 N0/N1 隨機正常 donor、(c) 原 bank；主臂不使用 query 的事件種類／位置。按 SAME/NEAR/FAR、SPIKE/SHIFT 分層，報 weak-local AP、H1/H2 FAR、strong/SHIFT128 coverage、N/BEN FAR；一併和 BASE_P/TILE_P/ZFUSE/OVL_MIN 比。**不需新 encode 或訓練**。若 context donor 不勝容量匹配控制，或 SHIFT128 coverage 超過預設 −5 pp 非劣界，停止 K1 方法主張；後續外部確認需另批新 base/來源。
8. **判決：附條件繼續（僅作低成本 memory 機制檢驗）。**H2 報告缺失，目前沒有支持方法的結果；先清除 label-aware donor 選擇問題並通過長事件守衛，否則降級為對照。

## 1A. H2 實驗報告補審（待續）

`H2_ctxmem/H2_CTXMEM_REPORT.md` 尚不存在，現在無法審查其實際結果、parity、效應量、base 級不確定性或其對照是否達標。上文 K1 只是依候選描述與可見分析腳本提出的先驗攻擊，不是對 H2 結果的判決。待主模型提供/要求補審時，至少重新核對：

- context donor 是否勝等容量 N0/N1 random donor，而非只勝原始較小 bank；
- donor 建立、事件遮罩、query 選臂是否讀取事件 type/position 等 oracle 資訊；
- weak-local AP/margin、H1/H2 halo FAR/episodes、N/BEN FAR 是否一致改善；
- strong-only/長 SHIFT coverage、P-only/TILE/ZFUSE/OVL_MIN/NUM_knn1_m4 的同契約對照；
- 配對 base 數、bootstrap/CI、資料曝光狀態及 hash/parity。

## 2. K2｜Halo-aware、readout-aligned adapter

1. **普通組合／最近先例。**LMP 對齊 ranking loss + hard-negative mining + baseline score/rank distillation，是度量學習、hard-negative learning 與知識蒸餾的標準組合。#99 本身已有 P1–P3 adapter；CAP 類讀出對齊與保留預訓練幾何先例已被 E/E2 列出（E_LITERATURE_REPORT.md:72、E2_NOVELTY_REPORT.md:45–48）。「把 halo 鄰點列為 hard negative」是任務化損失，不足以單獨支撐方法新穎性。
2. **簡單法能否涵蓋。**現況不利：C1 的 WS 表現低於 P-only/TILE/NUM；#99 H3D-WS 的 `RK(LMP+NUM)` 已有 VUS 0.769、weak AP 0.888。|diff| 有時能救 recall，但 LMP_DIFF1 weak AP 0.631/VUS 0.653，低於 ZFUSE/TILE；STFT 在 BURST 最好。硬負例方案須贏過簡單 P-only/TILE、NUM 和 STFT，而不只贏 P2 A4 或 LMP。
3. **監督／資料契約。**近強事件的「非事件負例」由合成事件標籤和 ±8/±16 排除規則定義；強弱型態、距離、共視窗在目前夾具互相混雜。若 H4 仍沿用 P3 的生成器家族，只換 seed 不能支持跨生成機制。BASE-LMP pairwise distillation 也要求定義哪些 query 對是正常、benign、非事件；這不是無監督部署。
4. **是否解決共同目標。**現有 evidence 直接否定「已經快解決」：C1 WS weak-local AP −0.022、CI 下界 −0.066 未通過原安全線；H3D-WS event-out FAR +2.94 pp，距強事件 17–32 點 +30.8 pp（C_ADAPTER_REPORT.md:8–11, 89–99）。此外 H1 勘誤顯示各臂自有 N0-IQR 下 Q 全升，不是 query halo 被實際縮小。蒸餾可能守住全域排序，卻不保證近事件局部排序、門檻校準或 false episodes。
5. **替代解釋。**共通分數尺度／閾值位移即可讓某些 halo 點越線；選 α 可改變排序與操作點，並非 hard-negative 的因果效果；R4 同時變更 train readout、幾何 loss 與 VAL selection（P3_RESULTS.md:102–105），故過往提升不可只歸因「readout alignment」。H1 的共同單位 Q 下降與自有單位 Q 上升，正是尺度解釋的警示。
6. **數月／GB10 可行性。**技術預算可控：C 報告估 4 臂×3 seed 訓練約 1.16 GPU-hour，H4 最多 2,772 encode、合計保守 1.5 GPU-hour（C_ADAPTER_REPORT.md:129–144）；單張 GB10 足夠。瓶頸是新 generator/真實頻率標籤與成對安全評估，不是 GPU。沒有外部／獨立生成器資料，碩論可以做合成研究但不能宣稱通用改良。
7. **最有區分力的最小實驗。**先做 **R4 重訓對照、R5 hard-negative、R6 BASE-LMP pairwise keep、R7 兩者合併** 的 2×2 factorial，固定模型、steps、seeds、α 選擇；用全新留出 generator 的 12 bases，按 C 的預登記 FAR/weak-local/strong coverage gates 判定，不再用已曝光 H3 選 λ。這需要 adapter 訓練及新 encode；現階段禁止，須另授權。編碼數量和停止界線可沿 C_ADAPTER_REPORT.md:131–144，但至少把「各臂自有 N0-IQR Q」和 false episodes 加為共同主終點。若 R7 不勝 R4 或 P-only/NUM，或任何長事件/halo gate 失敗，停止。
8. **判決：降級為對照；暫不續做主候選。**方法原語普通，安全性已有明確反證，H1 勘誤又推翻最容易被解讀為機制改善的 Q 敘事。只有上述 factorial 新資料通過全部 no-harm gates 才可重升。

## 3. K3｜Identity-attention 因果介入

1. **普通組合／最近先例。**identity/self-self attention、末層注意力手術不是新方法；E-READ 已做 K=1/3/6/12 identity attention，AnomalyCLIP 的 V-V/self-correlation 與 sparse/entmax CLIP attention 也是近鄰（B_ATTENTION_REPORT.md:129–133；E2_NOVELTY_REPORT.md:46）。可辯護點是把它用作 ViT4TS halo 的機制介入，而非新 detector。
2. **簡單法能否涵蓋。**B 的四種 training-free token projection 沒有 WS VUS 增益；最接近的 VIEWPC8 弱 AP改善仍比 ZFUSE_P 的 VUS低 0.074，且 recall 不變（B_ATTENTION_REPORT.md:103–127）。E-READ 在 Yahoo 上 ID1/ID3 VUS 分別 −0.012/−0.028（同報告:131）。目前沒有同 I1 配對條件的 identity-attention 結果，不能推論它會贏 P-only/TILE/ZFUSE/OVL_MIN。
3. **監督／資料契約。**不是訓練監督，但介入以事件移除配對、event support/halo 區域和 6 個已曝光合成 base 定義效果；它是 oracle 機制研究，不是部署方法。I1 固定 renderer 是優點，但強事件的精確遮罩仍是由合成生成器提供。
4. **是否解決共同目標。**至多識別路徑。把 attention 改 identity 會同時切斷所有跨 token 關係，不只強事件→halo 的有害訊息；可能一併損失 regime、頻率、長事件語義。B 的幾何證據顯示跨 patch token 受改變，但不表示 attention 是唯一可操作因素或 identity 是選擇性去污。
5. **替代解釋。**ID-K 效果可能源於表徵尺度改變、全域語義/長事件退化、正常 memory neighbor churn、readout threshold 失配，而不是特定 halo 路徑消失。既有 E-READ 末層 identity 負增量與這些解釋相容。
6. **數月／GB10 可行性。**B 估 4,536 張輸入、約 0.25 GPU-hour、無訓練，技術上很容易（B_ATTENTION_REPORT.md:157–181）。但本階段明令不做新 encode；6 個 base 也不足以支撐強泛化結論。若只做一個預先登記機制 pilot，時間上可交付。
7. **最有區分力的最小實驗。**沿 B 的 ID1/3/6/12 activation-fork 設計，主要看 ID3；對同一 c/c̃ 固定 renderer、memory、scorer，重算 P-only 與 LMP 的 query Q、token Δ、weak-local AP、H1 FAR、strong/SHIFT128 coverage、N/BEN FAR。並列 TILE_P/ZFUSE_P，避免把「削弱全域 context」說成新方法。機制 gate 可採 B 提案的 H1 Q 至少減半、≥5/6 base 同向；另外另設效能 non-inferiority gate。**需新 encode，無需訓練**；未獲授權不得啟動。
8. **判決：附條件繼續，但只作機制對照。**它能回答一個重要因果缺口，不是共同研究的解法；若只有 Q 下降、弱局部/長事件或 FAR 失守，仍不得作方法主張。

## 4. K4｜先偵測、再 counterfactual 重評（含 asymmetric event-masked attention）

1. **普通組合／最近先例。**MMA Dynamic Anomaly Filtering 已有偵測疑似異常區、替換為重建正常值、再評分以減少鄰域誤報；counterfactual mask/rescore 也有 input attribution 先例。E2 明確將單獨「mask-and-rescore」列為高新穎性風險（E2_NOVELTY_REPORT.md:48–49, 68–81）。K4 的不同處只能是 ViT4TS、逐點雙輸出與不對稱 attention mask 的受控評估。
2. **簡單法能否涵蓋。**如果 K4 只是對 stitch 後分數做局部重打分，#103 的 OVL_MIN/ZFUSE/TILE 已是強控制；若只改 threshold，上游 sliding threshold 已能把 recall 推到 0.818，但 strong coverage 只有 0.546。K4 要另外證明模型重評超過這些低成本 readout/threshold 操作。弱 AP 需高於 P-only/TILE/NUM，而不是只比 LMP。
3. **監督／資料契約。**I1 的 c̃ 是用合成已知事件做 gold removal；真實部署只有第一階段高信心提議，沒有正確事件 mask 或乾淨雙胞胎。提議器漏掉/切錯強事件，便會殘留 halo或將弱事件一併遮掉；若以 test 標籤給 mask，收益是 oracle 上界。修補值和固定 renderer 的選擇也必須預先鎖定，否則 renderer 改變混入效果。
4. **是否解決共同目標。**理論上可能重評事件外 query，並將事件內原分數保留；但「原始分數＋counterfactual 外部分數」是混合校準的 Frankenstein map。事件內長 coverage 保留只是設計上不覆寫，不代表整體 false alarms 降、弱事件可分性升；若候選事件由 LMP halo 自己提出，第一階段可能把正常 halo 一起當事件，沒有真正分離。
5. **替代解釋。**減少假警可能只因降低/刪掉高分鄰域，而非恢復局部證據；oracle mask 避開了邊界錯誤；renderer/threshold 重估造成尺度差；兩段式候選選擇產生 selection bias。若只報 event-out FAR、不報 weak margin、長事件 coverage 和新增漏報，結果沒有識別力。
6. **數月／GB10 可行性。**gold c̃ 的既有 I1 tokens/分數可零 encode 重放；它足以量 oracle ceiling，不能驗部署 proposal。真正 attention-masked inference 要新 CLIP forward/hook（可與 K3 共用 activation）；mask/repair 重繪也需 encode。算力可行，但需另授權；主要風險是候選提議品質及校準，不是硬體。
7. **最有區分力的最小實驗。**先用既有 I1 做 oracle upper-bound：比較原 LMP、gold event removal、同長度隨機 sham mask、對預先凍結的 LMP proposal 進行 removal；對 proposal 加 ±8/±16 邊界擾動。只允許改事件外分數，事件內保留原分數；固定 reference/readout，報弱 local AP/margin、事件外 halo FAR、強/長事件 coverage、BEN/N FAR/episodes。**這一步 0 encode**。如果 gold 有效而 proposal/sham 不分，K4 直接止步；只有 oracle 成功且 proposal 穩定才進一個需新 encode 的 identity/event-mask pilot。
8. **判決：降級為 oracle/讀出對照，不列核心方法。**既有先例密集，且最強支持來自不可部署的精確事件移除。先證明 proposal-driven 效果，不要以 c̃ 上界包裝為方法。

## 5. K5｜原 LMP 不變＋局部／預測創新雙頭

1. **普通組合／最近先例。**保留原 detector 並增加 forecasting/prediction-error residual 作局部頭，是標準 TSAD 多通道組合；raw difference、局部 kNN、STFT 均是直接基線。相對新意只能在「全域偵測 vs 局部定位分工」及不以局部低分取消 LMP 警報，不在雙頭或 innovation 本身。
2. **簡單法能否涵蓋。**目前替代實驗 CTX_ANCHOR（局部殘差 + LMP anchor）相對 BASE_P AP 差 −0.002，弱 AP 低 TILE 0.050；long SHIFT 覆蓋比 LMP 低 0.415（F_ALTERNATIVES_REPORT.md:53–66）。#97 `NUM_knn1_m4` WS AP 0.884/強覆蓋 0.829，明顯強於 `NUM_diff1` 0.497/0.318；「預測創新比 diff 好」尚無數據。#99 STFT 對 BURST 有優勢，NUM 對 WS 勝過 LMP/adapter。
3. **監督／資料契約。**若 predictor 只用正常歷史擬合、門檻只用正常資料，監督相對公平；但弱/強/benign 評估與模型選擇仍是合成標籤，且要有未見動態 regime 和週期 shift。任何把弱標籤拿來調 innovation 的做法都回到合成監督。真實資料若只有 anomaly labels 而無可靠正常狀態/週期資訊，外部驗證仍困難。
4. **是否解決共同目標。**原始 LMP 逐值保留，確實最能保長事件「原始輸出」；但若局部頭不 suppress LMP，halo FAR 在 LMP 主輸出仍存在，沒有同時降低誤報。若局部頭要控制告警，必須定義決策融合，便重新承擔強事件漏報／長事件退化；「雙頭」不能逃避決策契約。
5. **替代解釋。**局部頭可能只重現 P-only/NUM 的短支援優勢；預測殘差改善也可能是使用當前局部方差/週期 phase、基線 threshold 或資料生成器可辨識性，而非獨立時間動態。若只報 local AP，不呈現事件級告警、episodes 和 LMP 原輸出，無法證明共同任務成功。
6. **數月／GB10 可行性。**一個低參數 seasonal/AR predictor 幾乎不需 GPU；數月夠做成對評估。但要成為方法論文，必須證明超過 NUM kNN、STFT 與固定融合，還要具來源獨立巢狀事件標註，資料取得可能比實作難。
7. **最有區分力的最小實驗。**不先動 CLIP：固定一個正常訓練的 predictor（只選 AR 或 phase-conditioned prediction 一種），完全留出 generator/base；以 shadow mode 輸出局部候選，不改 LMP score/threshold。對比 LMP、BASE_P/TILE_P、NUM_knn1_m4/m16、|diff|、STFT/SPEC_CENT、固定 rank fusion；測 SAME/NEAR 弱 margin/AP、強/長 event coverage、halo FAR、BEN/N FAR/episodes。預先要求超過最強簡單基線且不新增 global alarms；無需 CLIP encode，可能需要少量正常資料擬合 predictor。若只勝 LMP、不勝 NUM/P/TILE，停止新方法主張。
8. **判決：附條件繼續（作局部定位旁路，不作單分數替代）。**比 K2/K7 更能保留原 LMP，且低成本；但目前有零增量於 P-only 的直接結果，且不 suppress 時 halo 不會消失。

## 6. K6｜分析型論文：renderer/query/reference/readout 分解＋評估規約

1. **普通組合／最近先例。**它不是單純元件組合，但「同一位置跨重疊 tile 預測差」已有 Buglakova tile-mismatch；MMA 有 mask/replace/rescore；Anlu 有 reference-conditioned counterfactual supervision；輸入 attribution 也有文獻。E2 把可守差異限在「同 timestamp × 每 covering view × 共窗事件因素」及 renderer、query、reference、readout 的固定契約識別（E2_NOVELTY_REPORT.md:44–49, 74–81）。這是中等而非低新穎性風險。
2. **簡單法能否涵蓋。**它必須把 P-only/TILE/ZFUSE/OVL_MIN、NUM_knn1_m4、|diff|/STFT、局部門檻/sliding 都納入，不能把 score 分解本身當 detector 增益。現有 #103 已顯示 ZFUSE/TILE/OVL_MIN 能以更簡單讀出取得高 WS AP/VUS；這些是分析論文的必要負控制，不是其「被涵蓋」的反證。若宣稱修復效果，數字必須勝它們。
3. **監督／資料契約。**分析法可不訓練，但 I1 用合成介入標籤和固定 renderer twin，僅 6 個已曝光 DEV base；同一批樣本參與機制發現與方法比較。#99 H3 是新 seed 但同生成器族；#101 的30 base也已曝光。這套材料適合提出有限因果案例，不是來源獨立驗證。真實序列通常沒有可觀測的 N0/c̃ clean twin。
4. **是否解決共同目標。**它能清楚描述何處失效，不能自行降低 halo 或恢復短弱事件。最強結論目前是「patch support、query context、全局 renderer、memory/readout/threshold 有不同作用」，不是一個同時保持 LMP 能力又改善表現的方案。作論文時要接受分析型貢獻而非硬造方法。
5. **替代解釋。**#103 query effect 的下游評分仍受記憶、top-row、stitch影響；B 的 token 位移證明 token 改變，尚未在同一 I1 set 用 identity intervention 證明 attention 對 halo 的選擇性必要性。事件種類/跨度/位置與合成規則有混雜；base bootstrap n=6 不會修復設計識別或外推性。
6. **數月／GB10 可行性。**最可行。無需訓練；現成 I1/adapter/score cache 足以整理一篇界限明確的案例論文。要到頂會級外部效度仍需多 base、新來源/生成器及一項關鍵機制介入；算力充足，資料和獨立標註才是瓶頸。碩論可以完成，但論文定位應誠實是系統分析/評估方法。
7. **最有區分力的最小實驗。**做一個預先登記的 2×2 路徑拆解，而非大 sweep：對同點同 view 固定 renderer，query c/c̃ × reference c/c̃；再固定 tokens 做 full vs P-only、原 stitch vs OVL_MIN，分辨 encoder/query、reference、readout；在另一批未參與 discovery 的 generator/base 重做，含同一個簡單 baseline table。主量為局部 marginal contrast、halo FAR/episodes、強/長 coverage；弱 hit 只列次要。既有 cache 的路徑拆解 0 encode；獨立 generator 需新 encode，無需 adapter training。若 query effect 不跨 base 重現或提升只由 TILE/門檻解釋，縮回 case study，不主張普遍機制。
8. **判決：附條件繼續；列為最可行論文主軸。**不是因為已有新方法，而是它能統整負結果並避免錯誤因果歸因。需縮題、補獨立 base/生成器驗證；否則以目前 n=6 的合成發現投頂會，說服力不足。

## 7. K7｜Counterfactual Context-Decoupled Adaptation（配對分數差目標）

1. **普通組合／最近先例。**以配對介入 loss 讓不同 context 下輸出相同，是 counterfactual consistency/domain invariance/IRM 類普通目標；Anlu 已有 reference-conditioned counterfactual TSAD，MMA 有 event mask-rescore，DiD 是標準交互作用估計。除非明確指出「哪種 context 是 nuisance、哪種保留 relation」，不具新穎性。
2. **簡單法能否涵蓋。**候選目前無實證。#103 中簡單 TILE/ZFUSE/OVL_MIN 和 #97 P-only/NUM 已提供更低成本的局部改善；K7 若只是壓低 WS−W 或 S−N0 差，必須勝過固定尺度/融合和 local threshold，且不得降低長事件。僅在 adapter 上勝 BASE 不是充分對照。
3. **監督／資料契約。**`S(W)-S(N0)` 與 `S(WS)-S(S)` 的配對差需要同 base 的乾淨雙胞胎、同噪聲、精確 W/S span；真實事件資料通常無此反事實。若用合成 injection 訓練，便是合成監督且對同事件族高度依賴；若 query/reference 或各臂 renderer 改動，差分又混入非目標效應。這不是「公平的無標籤 adaptation」。
4. **是否解決共同目標。**理論上不保證。D_counterfactual 已證明 DiD 是分數尺度交互，不是局部證據；非線性、attention、kNN neighbor switch、global min-max 均可令加法注入有非零 DiD（D_COUNTERFACTUAL_REPORT.md:34–57）。更致命的是，context 可能定義異常語義：玩具中嚴格 invariant 把短 spike W-only AP 0.205 降為 0.107，而 contextual relation oracle AP 1.00、local-only 約 0.55（同報告:59–69, 99–123）。全域令 context effect=0 可能同時刪掉長事件/regime 訊號。
5. **替代解釋。**「DiD 降低」可以只是分數壓縮、飽和、閾值改變、kNN neighbour 固定或把上下文影響平均掉；不代表弱事件 margin 增加。B 的 PCA/mean 投影失敗、H1 的 scale reversal也顯示消除某個方向不等於改善可分性。
6. **數月／GB10 可行性。**小 adapter 訓練在算力上可行；若只用現有 cache，可先做低成本 score-side 目標檢查。但完整論文必需保留 relation-critical/contextual anomaly 的反例，且需要跨 generator 新資料；不然只是已曝光合成配對上的目標函數調參。現行階段禁止訓練。
7. **最有區分力的最小實驗。**先不訓練：在既有 I1 配對 cache 算出逐點弱 span/ring 的兩個 marginal effects 與 DiD，確認 DiD 低是否真的提高局部 margin；再用 D 的 contextual-label toy 作明確反例。若要驗方法，最小後續是 adapter 控制 vs context-decoupled loss，留一 generator；同時設有弱局部 nuisance、contextual anomaly、長 SHIFT、BEN/level change 四類，固定 renderer/reference，報局部 margin/AP、contextual event AP、長 coverage、FAR/episodes。現有 cache 可作開發、不需 encode；全新生成機制的確認需新 encode和訓練，須另授權。若 context loss 降低 DiD 但弱 margin/關係異常退步，即停止。
8. **判決：淘汰為主方法；保留為損失函數反例／消融。**它把需要解釋的 interaction 直接設為 0，沒有充分識別「有害脈絡」與「必要脈絡」，且其公平資料契約在自然資料上難成立。

## 8. 報告中需勘誤、限縮或釐清的說法

1. **H1 的核心口徑反轉（必須補 append-only 勘誤）。**`H1_replay/REPORT.md:6–8, 44–68, 104–115` 將 adapter 說成「壓低 Q」，但該方向只在共同 **BASE-N0-IQR** 單位成立。主模型提供的修正為：改用各臂自己的 N0-IQR（實際 threshold 尺度），H1 區 Q 從 BASE 6.41 增加：P1 +9.97、A4 +3.05～+3.36、R4/C1 +3.12～+3.38，全部 6/6 base；orig halo 也 6/6 增加。故不能再把 H1 寫成「adapter 縮小 context effect」；最多是「在共同原始尺度上差分下降，但相對自身正常尺度與實際超門檻風險惡化」。H1 自己的 CSV 已把 `base_N0_IQR` 與 `arm_N0_IQR` 分列（`decomposition_summary.csv:12–21, 62–71`），應在正文與結論明確並列。
2. **不要把 H1 表中 HALO 聚合 Q=2.816 與 #103 H1 區 Q=6.41 當同一量。**前者是 `HALO` 聚合區域（H1–H3）的 Q（H1 `REPORT.md:38–40`；CSV:20–21）；後者是近距 **H1** 單獨區域（#103 README:114–118）。二者區域不同，不構成數據矛盾；但報告摘要若省略區域，會讓讀者誤以為 parity 失敗。
3. **B 的 identity-attention 提案是機制介入，不是「attention 必要性已證明」。**`B_ATTENTION_REPORT.md:39, 145–155` 正確指出架構上的跨 patch 路徑是 self-attention，但只有「發生跨位置變化」的 token cache；E-READ 對另一資料組的 identity 退步不能推翻或確認 I1 的因果效果。任何把 B 的 token 幾何直接寫成 attention-only causal proof 都過度宣稱。
4. **E 的 upstream memory 契約要與本研究 evaluator 分開。**`E_LITERATURE_REPORT.md:35–39` 說官方 ViT4TS 把同一測試序列所有窗放入 memory，這是 upstream code 的描述；本研究問題明示正常 memory/OEWK，不能把 upstream reference contamination 不加區分地移植成現有實驗的 memory 機制。E2 對 Anlu 的補充（未合併 PR 有 inference integration、training path 未釋出）較 E 報告的簡短「main 未找到」更精確（E2:51–56）；屬澄清/補充，不是相互否定。
5. **F 的 CTX_ANCHOR 正數不能被摘要成候選成功。**`F_ALTERNATIVES_REPORT.md:7–9` 的 +0.184 是相對 LMP，對 BASE_P −0.002 [−0.049,+0.048]、對 TILE_P −0.050，強覆蓋 −0.221、SHIFT128 −0.415；報告正文:53–66 已揭露。任何只引用摘要增益的二手說法都會造成選擇性報告。該報告:12 同時宣告未接觸 labels，:148 又揭露 source-level 保留 seed 宣告接觸；不矛盾於「未讀 CONFIRM label/資料」，但必須維持其程序偏差揭露，不能縮寫成完全未看任何保留資訊。
6. **「H2 有結果」目前不可寫。**`agents/H2_ctxmem/` 目前只有 `analyze_ctxmem.py`，沒有 `H2_CTXMEM_REPORT.md` 或結果表；腳本本身是計畫/分析程式，不是實驗結果。E2 addendum 也未找到。此處不是錯誤，而是材料缺口，K1 判決必須保持暫定。
7. **合成模擬的 theorem/toy 不等於 ViT4TS 實證。**D 報告本身多次標註此限制（D_COUNTERFACTUAL_REPORT.md:75–83, 120–130, 148）；引用其 λ=0.22 或 relation oracle AP=1.0 時必須保留「玩具模型／已知規則 oracle」限定，不可當真實 detector 成效。

## 9. 最終裁決摘要

| 候選 | 判決 | 一句理由 |
|---|---|---|
| K1 Context-matched memory | **附條件繼續** | H2 缺結果；只值得先做容量匹配、非 oracle donor 的零 encode 重放，長 SHIFT 是明確止損點。 |
| K2 Halo-aware adapter | **降級為對照** | hard-negative/蒸餾是常見組合；已有 WS/FAR 負遷移，H1 自有尺度勘誤使「Q 下降」不能成立。 |
| K3 Identity attention | **附條件繼續（機制限定）** | 能檢驗 attention 對 query halo 的因果必要性；不是方法，且有長事件/語義資訊損失風險。 |
| K4 Counterfactual 重評 | **降級為 oracle 對照** | mask/rescore 已有先例；I1 gold removal 不代表可部署 proposal，先做 0-encode 上界/邊界擾動。 |
| K5 雙頭局部創新 | **附條件繼續（旁路定位）** | 保留原 LMP 輸出但不自動消除其 halo；現有局部殘差沒有勝過 P-only/TILE。 |
| K6 分析型論文 | **附條件繼續** | 最能容納現有負結果與因果分解；需縮題並補獨立 base/生成器，不能冒稱新 detector。 |
| K7 Context-decoupled adaptation | **淘汰主方法** | DiD/invariance 不等於局部證據，可能抹掉 context-dependent 異常語義，且依賴不可得 clean twins。 |

## 10. 最重要五個攻擊點與首選區分實驗

### 最重要五個攻擊點

1. **公平比較失守：**弱局部問題上已有 P-only/TILE/NUM 等強基線；「勝 LMP」不等於有新方法增量。
2. **H1 尺度誤讀：**共同 BASE-N0-IQR 的 Q 降低被誤寫成污染減少；改用各臂自身正常尺度後所有 arm 的 Q 上升，且 halo exceedance 6/6 上升。
3. **因果範圍被放大：**I1 識別 query-side effect，不等於純 attention、更不等於 identity-attention 或任何去 context 方法會改善效能。
4. **合成 oracle 依賴：**clean twins、事件精確位置、標籤遮罩、已知 generator 的 hard negatives，在真實部署通常不存在；H2 部分 source selection 直接讀取事件 type/position。
5. **共同目標尚未達成：**局部提升普遍伴隨強/長 coverage 或門檻後 FAR 代價；雙頭若不改全域判斷就沒消 halo，若改則須承擔漏報風險。

### 最關鍵區分實驗

**先完成 H2 的容量匹配 memory replay，不新增 encode/訓練：**只比較原 bank、context donor、等容量 N0/N1 random donor；禁用任何 query label/type/position-based donor selection；固定 renderer、query、reference 規則及讀出。以 base 配對比較 weak-local AP/margin、強事件 H1/H2 halo FAR/episodes、strong/SHIFT128 coverage、N/BEN FAR，並對 P-only/TILE/ZFUSE/OVL_MIN/NUM_knn1_m4 作同表對照。

這是現階段成本最低、最能區分「context 條件化的 normality」與「單純 bank 容量/鄰居 churn」的實驗。若 context donor 不勝等容量 random donor，或長 SHIFT coverage 失守，就同時否決 K1 的主要機制敘事；不要再進 adapter 訓練或新 encode。attention 的因果介入另列為 K3 機制問題，不能用 K1 的正負結果替代。
