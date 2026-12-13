# ViT4TS 替代研究方向：保留原錨點、分離局部證據

## 摘要
- **結論：**目前不像是單一「特徵不夠強」問題；局部 query context、有效時間跨度、跨資料門檻轉移是不同失效源。
- **已驗證：**PR #103 I1 在 H1 把 halo 分成 renderer −1.34、query context +6.41、reference +0.08、交互 −0.12 個 N0-IQR（6 DEV base）。
- **已驗證：**PR #99 P3 的 frozen-CLIP adapter 對 FREQ/FREQX 有合成監督增量，但 WS 弱定位安全規則仍未過；不能當作通用解法。
- **新 CPU 重放：**6 個已曝光 DEV base、每 base 24 條件；每窗局部殘差＋LMP 錨點讓 WS weak-local AP 比 LMP 高 +0.184 [+0.050,+0.310]，4 正／2 負 base。
- **負面同樣重要：**此重放相對 P-only 幾乎持平，WS 強事件覆蓋 −0.221 [−0.283,−0.142]，SHIFT128 覆蓋 −0.415 [−0.533,−0.258]；不值得直接升格為方法。
- **首選方向：**不動原 LMP 全域偵測，另建時間序列預測創新通道做局部定位；採雙頭而非單一分數覆寫。
- **次選：**用跨尺度／跨視窗可重現性判斷「局部證據可信度」，但不可假設 halo 附近總有乾淨 view。
- **停止建議：**不再做硬 lag-band、CWD／overlap readout 掃描、單純 tile 替換或另一輪 attention/adapter sweep。
- 本報告只用既有、已曝光 DEV／結果；**0 新 CLIP encode、0 訓練，沒有存取任何 CONFIRM 資料檔、score/token cache、labels，也沒有生成或解封 CONFIRM fixture**。有一項下文揭露的 source-level 程序偏差。結果是探索性，不是確認集結論。

## 1. 問題拆解與證據分級

本任務不預設 Adapter 或 Attention 是解法。ViT4TS 的分數路徑是 renderer → frozen CLIP token → 正常記憶 kNN/OEWK → L/M/P 讀出 → overlap stitch。以下證據顯示，至少要把「局部證據被污染」、「讀出時間跨度」與「門檻／操作點」分開處理；單一 score-level 修正很可能在不同事件長度間搬移錯誤。

### 已驗證事實

1. **PR #103：強事件的 halo 主要由 query-side、同視窗 context 帶入。**固定 renderer 的 I1 在 LMP_OEWK/H1 得到原 halo +5.03 = renderer −1.34 + query context +6.41 + reference +0.08 + interaction −0.12 N0-IQR；6/6 base 的 query 項同號。WS SAME 的弱事件局部對比由 W 4.05 降至 2.27；只換 query 已降至 2.31，只換 reference 則 4.61。TILE 的 H1–H3 context DiD 接近 0，但這不表示 tile 可保留長事件。來源：`/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/README.md:100-141`。
2. **同一 PR #103：單純 readout 修正已被簡單臂支配。**CWD 的合法門檻 WS weak-local AP 0.806、VUS 0.585；ZFUSE 為 0.837/0.669、TILE_P 為 0.858/0.689、OVL_MIN 為 0.748/0.666（各數據見 README §3 表；CWD 的 VUS 在 6/6 base 低於 ZFUSE）。README 判定停止 CWD 與 readout/min/median 變體：`README.md:153-180, 217-227`。
3. **PR #97／E-CAUSE：有效 token 時間跨度比像素密度更關鍵，但有長事件代價。**在 R_PT 高幅 1/4 點事件，縮短每 token 有效跨度的主要估計 AP +0.450 [+0.429,+0.472]、30/30 序列同向；64 點事件則 TILE_P 相對 BASE_P weak-local AP −0.101 [−0.116,−0.083]。來源：`/Users/kuo/Desktop/code/tsrd-core/research/ecause_2026_11_14/ECAUSE_REPORT.md:22-28, 126-146`。
4. **PR #97：P-only / 細尺度能改善共存弱定位，但不能單獨作為完整 ViT4TS 替代。**30-base DEV WS 中 BASE_P 相對 BASE_LMP weak-local AP +0.137 [+0.110,+0.162]、強覆蓋差 −0.008；TILE_P 相對 BASE_P 強覆蓋 −0.247；JOINT_P 相對 BASE_P 弱定位 +0.054，但強覆蓋 −0.105。數值 `NUM_knn1_m4` weak-local AP 0.884、強覆蓋 0.723；它與 JOINT_P 的弱定位差接近 0，而 JOINT_P 強覆蓋高 +0.163。來源：`/Users/kuo/Desktop/code/tsrd-core/research/i96_r1_temporal_refinement_2026_11_27/RESULTS.md:33-84`。
5. **PR #99：目前 Adapter 證據是「頻率族 scoped 增量」，不是通用救援。**P3 的 R4 frozen-CLIP、synthetic-supervised adapter 在 H3 FREQ/FREQX VUS 相對 LMP +0.157 [+0.087,+0.226]/+0.155 [+0.087,+0.214]，但 WS weak-local AP −0.022 [−0.066,+0.019]，低於預登記不劣界；BURST −0.045（CI 含 0）。相對簡單的 NUM/STFT/SPEC_CENT 融合有頻率增量，但 WS/BURST 的數值融合仍較強。來源：`/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_RESULTS.md:7-11, 30-55, 91-104`。該數字只可支持合成頻率條件下的假說，不能外推到真實工業頻率異常。
6. **PR #101：局部 halo 與逐序列門檻轉移不是同一問題。**R6-B 勘誤把判定限縮為 `HALO_DOMINATED / TEMPORAL_SUPPORT_ASSOCIATED / MECHANISM_NOT_FULLY_ISOLATED`；BASE_LMP WS 的 ±8 外 FAR 4.843%，其中強事件 halo 區貢獻 4.724 個百分點、遠背景 0.0105 個百分點。逐序列 scalar threshold 在 S/WS 無法同時保 FAR 與弱 recall；不得把它說成局部問題已校正。來源：`/Users/kuo/Desktop/code/tsrd-i100/research/i100_r6b_calibration_shift_2026_11_30/reviews/R6B_REVIEW_ERRATUM_1.md:14-17, 62-70, 95-114`。
7. **硬位置限制缺乏現有支持。**Round 4 的 V2 lag-band 在已測 reordered-motif fixture 未改善 event recall/FPR/IoU，且 benign phase/period alerts 增加；reference-token collision share 0.0185，低於預設 OT gate 0.10，故沒有執行 OT/path。來源：`/Users/kuo/Desktop/code/tsrd-core/research/cross_paradigm_discovery_2026_11_23/ROUND4_INTEGRATED_FINDINGS_2026-11-24.md:17-21, 40-52`。
8. **PR 審查來源限制：**#99/#101 的審查意見與追加結果主要是 repo owner 在 PR thread 發布的 review/append-only 說明；#103 API 回傳無獨立 review，只有 owner 結果留言。以下不把 owner 靜態審查冒稱為獨立重跑或外部驗收。

### 合理推論

- **共同上游不是單純的「局部解析度低」**：視窗內 query context 會污染同一個 view 的遠端位置；patch span 再決定這種混合對短／長事件的取捨；score-level threshold 又會以 FAR/recall/強覆蓋重分配錯誤。
- 縮小時間跨度、min/median overlap 或單一局部正規化能在某些短弱事件上改善排序，卻可能失去長事件／強事件；它們不是保留 ViT4TS 長程能力的安全替代。
- 最可辨識的研究核心應是**原 LMP 全域輸出不可被新分支覆寫**，再檢驗一個來源不同、具局部性的時間證據通道能否增加弱定位；分類/告警和定位可以有不同輸出與操作點。

### 未驗證假說

- 基於「正常動態下一步應如何演化」的預測創新，可能比點差分或局部模板新穎度更不受視覺 query context 影響。
- 將預測創新只用於弱事件局部化、保留 LMP 的強／長事件 detector，可能避免目前單一 fused score 的長事件退化。
- 跨尺度與跨 view 的支持／不一致性可作為局部證據可信度，但在最近的 H1 halo 中只有少數超標位置有不含強事件的 view，因而可能僅適用於部分時間範圍。

## 2. 最小 CPU 重放：固定每窗局部殘差加 LMP 錨點

### 設計與契約

- 程式：[`run_alt_replay.py`](run_alt_replay.py)；單元測試：[`test_alt_replay.py`](test_alt_replay.py)。
- 唯讀輸入：`/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/results/factorial/*.npz`，6 個 DEV base × 每 base 24 條件，取 per-window `LMP_OEWK`（以及既有 `BASE_P`、`TILE_P`）向量；每檔 SHA-256、base 名稱及運行契約見 [`results/run_manifest.json`](results/run_manifest.json)。這是 score cache 重放，沒有取用遠端 token、沒有新 encode。
- 固定候選：每個 view 內以該 view 分數中位數置中、用該 view IQR 正規化，再 overlap stitch 得局部殘差；與按其他五 base 的 N0/N1 pooled median/IQR 標準化 LMP 分數作 **1:1、固定 unit-IQR 相加**。係數未以 event label 選擇，也未掃參。這是 transductive whole-series score transform，不是 online/causal detector。
- 對照：原 LMP mean stitch、overlap min/median、BASE_P、TILE_P、局部殘差單獨。threshold 使用其他五 base N0/N1 pooled 1% LOBO，嚴格 `>`；在留出 base 評估。AP 是排序指標；統計先在 base 內平均條件，再以 base bootstrap（20,000 draws）算 paired 95% CI。
- 主要指標：WS weak-local AP、±8 weak event recall、WS strong coverage、S-only strong-local AP/coverage、SHIFT128 S-only coverage、N0/N1 FAR、BEN FAR、WS event-outside FAR。數字不是時間點 iid 推論；n=6 且 DEV 已曝光，只作描述。

### 結果

| 指標 | LMP | BASE_P | TILE_P | OVL_MIN | CTX_ANCHOR | CTX_ANCHOR − LMP（paired 95% CI；正／負 base） |
|---|---:|---:|---:|---:|---:|---|
| WS weak-local AP | 0.624 | 0.810 | 0.858 | 0.748 | 0.808 | **+0.184 [+0.050,+0.310]；4/2** |
| WS weak recall@1% | 0.625 | 0.806 | 0.889 | 0.542 | 0.819 | **+0.194 [+0.083,+0.306]；5/0** |
| WS strong coverage@1% | 1.000 | 0.977 | 0.638 | 0.842 | 0.779 | **−0.221 [−0.283,−0.142]；0/6** |
| S-only strong-local AP | 0.953 | 0.936 | 0.883 | 0.954 | 0.920 | **−0.033 [−0.046,−0.019]；0/6** |
| S-only strong coverage@1% | 1.000 | 0.975 | 0.640 | 0.805 | 0.792 | **−0.208 [−0.266,−0.129]；0/6** |
| SHIFT128 S-only coverage@1% | 1.000 | 0.951 | 0.280 | 0.943 | 0.585 | **−0.415 [−0.533,−0.258]；0/6** |
| N0/N1 FAR | 3.16% | 1.89% | 1.24% | 2.10% | 1.12% | −2.04 pp [−8.49,+1.64]；5/1 |
| BEN FAR | 7.76% | 5.35% | 3.39% | 6.82% | 1.96% | −5.80 pp [−19.08,+1.19]；4/1/1 |
| WS event-outside FAR | 5.49% | 4.41% | 1.01% | 2.69% | 2.98% | −2.51 pp [−4.59,−1.09]；0/6 |

**判讀：**候選相對 LMP 有弱定位增量，但相對簡單 BASE_P 幾乎無差（AP −0.002 [−0.049,+0.048]；3/3），且低於 TILE_P（−0.050 [−0.105,+0.001]；2/4）。弱 recall 也沒有超越 TILE_P（差 −0.069 [−0.153,0.000]；0/2）。代價不是小幅波動：WS strong coverage 與 SHIFT128 coverage 在 6/6 base 下降，故這個固定加法**停止作為整體候選**。較低的 FAR 同時伴隨 event coverage 損失，不能單獨解讀成可靠性提升。

結果 CSV：[`metric_summary.csv`](results/metric_summary.csv)、[`paired_contrasts.csv`](results/paired_contrasts.csv)、[`condition_metrics.csv`](results/condition_metrics.csv)。本地測試：3 項通過；沒有做 token/score parity 之外的 GPU 實驗。

## 3. 替代方向（排序）

### 1. 雙頭式「全域 LMP 偵測 + 時序預測創新局部化」——優先

- **問題證據：**LMP 的同視窗 context 會把強事件抬升傳至鄰近弱事件；直接 per-window context residual 能降低 WS event-outside FAR，但 coverage 和長事件也下降（本報告 §2）。點差分不能代表完整時間動態：#97 的 `NUM_diff1` WS weak-local AP 0.497、強覆蓋 0.318；而 `NUM_knn1_m4` 已有 0.950/0.829，說明強數值基線必須先勝過。
- **具體差異：**不是第三個差分/小波分支、不是把 LMP 和另一個 score 盲目平均。預測器只根據正常歷史估計「給定局部狀態／週期相位的預期演化」，輸出 innovation 的事件候選與區間；LMP 仍原樣輸出全域/長事件 alarm 和 score。避免以新分支低分去取消原 LMP 的強事件告警。
- **保留全域／長事件：**架構上最高：原 LMP 頭不覆寫，新增頭只負責局部定位；但這只保留既有輸出，不表示部署後總決策已安全。要同時呈現原 LMP 與局部 evidence，不把兩頭合成單一阈值直到驗證。
- **必勝簡單對照：**`NUM_knn1_m4`、`NUM_knn1_m16`、`NUM_diff1`、`NUM_knn_ens`、`LMP+NUM` 固定 rank/robust-z fusion，以及 LMP 單獨；不以 LMP 作唯一弱事件基線。
- **最小驗證：**先鎖定一種無學習/低參數季節或局部 AR innovation；在 generator/base split 上完整留出一種動態族與一類事件長度，含 phase/period benign shift、BEN、強弱共存；報 weak-local AP、弱 recall、強覆蓋、長 SHIFT/BUMP 覆蓋、BEN/N FAR、episodes 與 event-outside FAR。對每個 base 報 paired CI；給相位錯位和白噪音殘差控制。候選只在 train/val 正常序列校準，不看 test labels。
- **碩論可行性：高（附條件）。**主題有明確異常機制和可解釋輸出，不需 CLIP 訓練；但新穎性取決於能否證明「條件式預測殘差 × frozen global visual anchor」超過現成數值 kNN／頻譜控制。若沒有增量，應收斂為基線比較，不稱新方法。

### 2. 全域事件提議與巢狀弱事件局部化分離

- **問題證據：**#103 SAME 弱事件的 LMP hit 可因 halo 從 W 0.33 上升到 0.92，但局部對比從 4.05 降至 2.27；#101 顯示逐序列 scalar threshold 無法同時保 FAR 與 WS weak recall。
- **具體差異：**先以凍結 LMP 維持長事件／全域候選，再在事件內外各自評估次事件，不降低全域告警也不把「整段強 halo 越線」誤當弱事件定位。局部頭最好使用 direction 1 的 raw-signal innovation，而不是同一個被污染的 LMP 分數再做 local threshold。它不同於 #101 被否定的「估計一個 τ(c) 修正整條序列」：這是兩個任務、兩個指標與可並存的輸出。
- **保留全域／長事件：**最高；主頭逐值保留。局部頭可錯但不得刪除主頭告警。
- **必勝簡單對照：**單一 LMP 門檻、同一 LMP 的局部 sliding threshold、BASE_P / TILE_P、`NUM_knn1_m4`，以及「每個 LMP event 區段內取最大分數」的 trivial localization。
- **最小驗證：**鎖定一個弱事件與強事件同時存在的 held-out generator；統計單位是 base；分開報全域強／長事件 event recall、弱 event local AP/recall、halo 誤報與事件外 FAR。每個弱定位結果須能在固定 LMP 輸出上逐點追溯。只要局部頭改善依賴重新選全域 threshold 或犧牲強覆蓋，就停止。
- **碩論可行性：中高。**評估設計可清楚識別「偵測 vs 定位」，但需真實資料具有巢狀事件或專家標註；只有合成可行性不足以支撐廣泛 TSAD 主張。

### 3. 凍結 P/M/L × overlap-view 支持的校準殘差

- **問題證據：**#97 的短跨度有效 patch 對高幅短事件有效，但長事件退化；#103 的 TILE 對 context DiD 接近 0，指出小時間支援降低同視窗污染。不過 #103 也發現 H1 超標點只有約 30% 有任何不含強事件 view，最近 halo 不能只靠挑乾淨 view 修補。
- **具體差異：**Round 4 只提出、未驗證的「各尺度先用正常序列分別校準，再看 P 相對 M/L 的細節 excess，並要求跨不同 view phase 重現」；它不是增加視角、改 attention，也不是以 TILE 取代 LMP。全域 LMP 保留為 anchor；新輸出只是 local-detail support 或 abstention signal。
- **保留全域／長事件：**若作為 confidence channel 而非分數扣除，可完整保留。任何加權融合都需另外報長事件 coverage，不能依本次 CTX_ANCHOR 的短弱 AP 增量宣稱無害。
- **必勝簡單對照：**`BASE_P`、`TILE_P`、`JOINT_P`、`ZFUSE`、`OVL_MIN`、固定 LMP+P rank fusion；尤其要超過 BASE_P / TILE_P，否則只是已知讀出 tradeoff。#103 同一 fixture 上 CWD 已被 ZFUSE/TILE/overlap 簡單臂支配，不能重做 center-surround。
- **最小驗證：**只用現有每尺度 score maps；對尺度先在 train normal 校準，view support 以不同 stride phase 的重複性衡量。分 H1/H2/H3、SAME/NEAR/FAR、事件長度及 patch phase 報點 AP / weak-local AP / strong coverage / N、BEN FAR。預註冊「無非事件 view 的點不得作為可修復成功」診斷；不靠標籤挑尺度係數。先在可用的已曝光 H3 檢查，再另立新 seed 才能確認。
- **碩論可行性：中。**計算便宜、機制連到 ViT4TS，但與多尺度 anomaly map、重疊集成的先例重疊較高。必須證明交互超越普通融合並在獨立資料重現。

### 4. 獨立頻率形狀／週期變化證據頭

- **問題證據：**#99 P3 的 FREQ/FREQX 有超越現成融合的 scoped VUS 增量，但依賴 synthetic-supervised adapter；PHASE 與 SPEC_CENT 融合持平、BURST 由 STFT fusion 勝出。可檢驗的是頻率不變／漂移證據本身，而非繼續訓練 Morlet/Haar adapter。
- **具體差異：**從原始值做固定 window 的 spectral concentration、主頻漂移／相位同步殘差，作獨立事件頭；不是把小波係數當 feature adapter，也不把頻率頭平均進 LMP。不同於 `NUM_diff1` 的瞬時斜率，關注頻域狀態／週期性。
- **保留全域／長事件：**完整保留 LMP 的時間域頭；頻率頭只報自身支持與事件族，不抑制長事件分數。若要融合作 decision，需固定校準並單獨報強覆蓋。
- **必勝簡單對照：**固定 STFT energy、`SPEC_CENT`、`GO_STFT`、NUM kNN ensembles、LMP+NUM/STFT rank fusion；#99 H3 已顯示不同事件族中簡單 STFT 控制可能最強，不能只和 LMP 比。
- **最小驗證：**零 encode 的 numeric-only 合成試驗可先測事件族／頻率外推與 benign 週期漂移；CLIP 相關融合只可在既有 H3 exposed score 上做開發診斷。真正確認需要預留獨立頻率 generator/實資料，且不把同生成器 FREQX 當跨域確認。
- **碩論可行性：中低。**容易做、事件定義清楚；但已知頻譜基線很強，真實頻率異常標註不足，創新和外部有效性風險最高。

### 5. 正常記憶支持穩定度作為不確定性（低優先）

- **問題證據：**Round 4 提過 leave-one-reference-out 的 score dispersion/rank stability 作診斷；#103 I1 H1 reference 污染 +0.08 相對 query +6.41，表示 reference 污染已識別但在最近 halo 是次要項。
- **具體差異：**不限制 NN 時間位置、不改 memory/feature；只量測異常分數對正常 reference window 的穩定度，作為「支持是否可靠」的旁路信心，不直接減分。這與硬 lag-band／transport path 不同。
- **保留全域／長事件：**原 LMP score 完整保留；若穩定度只附帶不確定性旗標，長事件能力不受影響。
- **必勝簡單對照：**同等 reference budget 的 OEWK 第三近鄰、M0 median、random equal-size bank、leave-one-reference-out dispersion、固定 bootstrap reference consensus。
- **最小驗證：**使用既有 token cache 做 0-encode leave-one-reference-out replay；以相同 query/reference visibility 和 memory size 測局部 AP、strong coverage、正常/benign FAR。若穩定度不能區分 W、WS strong halo、BEN，或 query context 固定下效果遠小於已有 readout，停止。
- **碩論可行性：低到中。**工程可行但目前沒有證據顯示主要痛點來自 reference；更像可解釋性診斷／可靠度量，不宜獨立當主論文。

## 4. 排序、止損與後續最小計畫

**排序：**① 時序預測創新頭（放入雙頭架構） → ② 全域偵測／巢狀局部化分離 → ③ P/M/L×view support residual → ④ 頻率形狀證據頭 → ⑤ reference stability。

**本輪明確淘汰／暫停：**

- **直接升格 CTX_ANCHOR：淘汰。**弱 AP +0.184 相對 LMP 的正面結果不夠；相對 BASE_P 沒增量，且強／長事件代價 6/6 同向。
- **直接替換成 TILE／短窗口：停止。**E-CAUSE 的短事件增量以長事件損失為代價，PR #97 已有更簡單相同元件。
- **CWD、min/median/挑 view 再掃參：停止。**#103 已示範 CWD 被 ZFUSE/TILE/OVL_MIN 支配；H1 多數點沒有可用的乾淨 view。
- **硬 lag-band、OT/monotone path：不做。**#89/#90 Round 4 的機制 gate 未過，硬限制的增量和 benign no-harm 均失敗。
- **再做泛化 Adapter/Attention sweep：本階段不建議。**#99 只有 FREQ scoped 候選且 WS 安全規則未過；#103 將主因定位於 query context，需先證明獨立增量信號，而不是再增加參數。
- **逐序列 scalar threshold／情境 τ(c)：不做。**#101 修正後仍是局部 halo 問題，標量門檻不足以同時保 FAR 和 recall。

### 若要進入下一階段，先凍結以下驗證契約

1. 只做 direction 1 + direction 2 的單一整合 pilot：原 LMP score 與 threshold 永不變；新增一個固定預測創新分支，只給局部候選／區間，不 suppress LMP alarm。先用已曝光 H3/既有 cache 診斷，但明標開發資料。
2. 主對照至少包含 LMP、BASE_P/TILE_P、NUM_knn1_m4、NUM_diff1、NUM ensemble、固定 LMP+NUM/STFT rank fusion；所有門檻只用合法正常校準，matched-realized-FP 僅作 oracle 診斷。
3. 預先登記成功條件：獨立 base 的 WS weak-local AP/弱事件 recall 超越所有相應簡單控制；LMP 長事件／強事件輸出逐值不變；新局部頭不能增加 BEN/N FAR、episodes 或 WS event-outside FAR 超過預定容差。以 base 配對 bootstrap 報 CI 和正／負 base 數，不能用重疊時間點作 iid。
4. 若現有 H3 score cache不能支援獨立 base/generator split，**本階段不再 encode**；下一輪另行授權時建議 12 個全新 DEV 合成 base（3 generator × 4 base），每 base 固定 10 個條件：N0、N1、BEN_LVL、BEN_AMP、W-SPIKE、S-SPIKE、S-SHIFT128、WS-SPIKE/SPIKE-SAME、WS-SPIKE/SPIKE-FAR、WS-VAR/SHIFT128-NEAR。共 12 × 10 × 21 = **2,520 張 global encodes**。預算上限 0.5 GPU device-hours（僅 smoke/parity/encode；score replay 在 CPU），事前 freeze generator、評估和 stop rule；不夠預算就縮小或停止，不重編全庫。需另行授權；CONFIRM 仍不碰。
5. 若簡單 `NUM_knn1_m4` 或固定融合已涵蓋增量、弱定位只在同生成器過關、或任一強／長事件 safety gate 失敗，停止主方法主張；可保留為 scoped diagnostic。

## 5. 重現方式與範圍

在本機、具備 `numpy/pandas/scikit-learn` 的環境：

```bash
python3 -m unittest -v test_alt_replay.py
python3 run_alt_replay.py
```

預設讀取既有 score cache，輸出至 `results/`。若 cache 位置不同，使用 `I102_FACTORIAL_DIR=/path/to/results/factorial`。本輪輸出僅小型 CSV／JSON，不寫回任何既有研究資料夾。執行資訊、cache 雜湊、bootstrap seed、確認資料封存旗標均在 `results/run_manifest.json`。

**程序偏差揭露：**初始標籤重建曾匯入 `i94_fixture.py`，該來源檔含保留 split 的 seed 宣告；匯入僅建立 cache 中的 DEV base，沒有呼叫 CONFIRM split、生成其 fixture，或存取其資料檔。為避免再次讀取該來源宣告，交付版 `run_alt_replay.py` 已移除 fixture import，僅由六個 DEV cache 檔名及公開的 DEV 幾何規則重建標籤。這仍是 source-level 接觸保留宣告的程序偏差，應由總研究者記錄；不能改寫成「完全未曾看到保留 seed 宣告」。

**其他限制：**cache 是 6 個 DEV base，已曝光且樣本非常少；不是盲測。bootstrap CI 只呈現 base 間不確定性，n=6 區間不穩。結果不可外推至真實工業事件，也未獨立重核相關方法的外部文獻新穎性。此報告是候選篩選，不是方法定案。
