# S4_CALIB：ViT4TS 前綴校準的 FAR 與召回

分析日期：2026-12-08（首輪計分於 2026-12-07）。

> **最終版：** 首輪全量後僅重跑 26 條 cache miss；共 196 條合格序列完成計分，未解決 cache miss 為 0。逐序列結果與 10,000 次 paired group bootstrap 已更新；未新做 token encode，GPU 使用為 0。Pilot 僅作流程／schema QC，不作方法選擇或效果推論。

## 研究問題

以乾淨的訓練前綴作無標籤校準，能否使 ViT4TS 的 test point FAR 接近名目 \(\alpha\)，且在四個 RAW／PCW × k3／x30 操作臂間維持穩定？在同一名目操作點上，PCW 相對 RAW 的事件召回差異為何？

## 資料與執行範圍

- 唯一資料來源為 S4_MAIN `e20_list.csv` 的 DEV-A；manifest 共 289 條序列、222 個來源 group；各層序列數為 UCR 75、MULTI 194、NONUCR 20。不讀 DEV-B。
- 序列須滿足 `_tr_` 前綴標籤全為 0；標籤僅用於此前綴資格檢查與 `t >= train_end` 的評估。測試區標籤不參與分數、校準或閾值。
- 只讀既有 layer-12 token cache；cache miss／讀取錯誤直接略過並稽核，不呼叫 encoder。全量計算在 `kuo` 的 CPU 執行，GPU 使用量為 0。
- E20 初始盤點指出有序列 token 尚未在遠端共用 cache；S4_ROBUST 補齊後，S4_CALIB 只讀既有 cache。首輪 289 條中，196 條通過乾淨前綴資格檢查；其中 170 條先計分，另 26 條因 cache miss 跳過。cache 完成後只重跑這 26 條，26/26 均成功，新增 832 列；合併後共 196 條 scored、6,272 列，未解決 cache entry 為 0。
- Pilot 最多 6 條 cache-hit 序列，只核對程式與輸出格式；已完成的 pilot 為 6/6 cache hit、192 列全有效，且六條皆屬 MULTI，故不作效果推論。

## 固定操作點

四臂為 `RAW_k3`、`RAW_x30`、`PCW_k3`、`PCW_x30`；視窗長 240、stride 60。`k3` 是第三小的可用參考距離（不足 3 個時用可用數），`x30` 是最小 `ceil(0.30×c)` 個距離的平均。乾淨前綴內的 train-contained 視窗作參考，最多取 400 個；RAW／PCW 共用同一視窗集合。PCW 依 S4_MAIN E20 的 `pw(tokens, .1)` 計算。

校準法為：

1. **Q-prefix**：stitch train-prefix 點分數後取線性插值 \(1-\alpha\) 分位數。
2. **Conformal window-p**：以 240 點向量最高 10% 平均作 nonconformity；校準與查詢窗的比較排除重疊窗，依預先固定規則以 `p < α` 標記，任一命中窗覆蓋即標記該 test 點。
3. **Robust-z**：`median + Φ⁻¹(1−α) × 1.4826 × MAD`。
4. **POT**：以前綴分數 90% 分位為尾端起點，對正 excess 擬合固定位置 0 的 GPD；正 excess 少於 30 個時列不可用。

\(\alpha \in \{0.01, 0.005\}\)。所有點級預測映射與閾值規則均在預登記中凍結。

## 指標與推論

- **Point FAR**：test 區正常點中的 false-positive 比例；每序列先算、組內平均，再跨來源 group 等權。
- **校準誤差**：主要指標為 \(|FAR-\alpha|\)。主要比較限於四臂、四方法、兩個 \(\alpha\) 全部有效的共同 complete-case groups；分層後 UCR／MULTI／NONUCR 等權。
- **Event recall**：test 區連續正標籤事件中，至少一個預測點重疊即算命中。組內以總命中事件數／總 test 事件數計，跨組等權。
- **False episodes／1k**：test 正常點 mask 上連續 FP 段數／正常 test 點數 × 1,000。
- 以來源 group 為重抽樣單位，按 UCR／MULTI／NONUCR 分層，固定 seed `202712070401` 做 10,000 次 paired bootstrap，報百分位 95% CI。PCW−RAW 召回對比使用配對 group。
- 若 test 點沒有任何含至少一個非重疊 train-reference 的可評分窗，固定映射視為未報警；該點仍在 test/FAR 分母、該事件仍在 recall 分母。`full_score_coverage_*.csv` 以相同視窗規則計幾何上的點／事件支援比例（不是另行擬合分數），避免將「無分數支援」誤讀為成功校準。
- Manifest 結構核對發現一個來源 group 同時跨 UCR／MULTI。為免將同一 cluster 在兩層獨立重抽，該 group 的所有層別列排除於 group-level 推論；逐序列結果保留，排除名單與覆蓋率會明列。此處理只由 manifest 分層結構觸發，不依結果值。

## 結果

最終 196 條計分序列產生 6,272 列（四臂 × 四法 × 兩 α）；共同 complete-case 為 134 個來源 group（UCR 17／MULTI 99／NONUCR 18），推論排除一個跨 UCR／MULTI 的來源 group。以下 FAR 誤差與 signed bias 為共同完整案例的分層等權 macro，95% CI 由 10,000 次 paired source-group bootstrap 得出；誤差單位為 FAR 比例（0.01 = 1 個百分點）。

| 校準法 | Macro \(|FAR-\alpha|\) (95% CI) | Signed FAR bias | complete groups (UCR / MULTI / NONUCR) |
|---|---:|---:|---:|
| Q-prefix | 0.1238 [0.0868, 0.1662] | +0.1202 [0.0827, 0.1630] | 17 / 99 / 18 |
| Conformal window-p | **0.0178 [0.0111, 0.0265]** | +0.0047 [−0.0024, 0.0140] | 17 / 99 / 18 |
| Robust-z | 0.1422 [0.1009, 0.1892] | +0.1396 [0.0979, 0.1870] | 17 / 99 / 18 |
| POT | 0.1243 [0.0874, 0.1666] | +0.1209 [0.0834, 0.1638] | 17 / 99 / 18 |

Conformal window-p 依預登記主要 estimand 排名第一，macro 絕對 FAR 誤差為 0.0178（1.78 個百分點；95% CI 1.11–2.65 個百分點）。然而其低誤差部分來自有限 p 值解析度造成的低報警：非重疊參考窗數中位數 38，最小可達 p 值中位數 0.0256；只有 25.0% 序列在 α=.01、2.6% 在 α=.005 時解析度足以拒絕。因此「預登記 FAR 誤差排名最佳」不等於兩個名目操作點都具實用偵測能力。

### 召回、false episodes 與跨臂穩定性

下表為四臂各自等權平均的輔助點估計（不是新增推論 estimand）；每一臂、分層的估計與 95% CI 見 `group_auxiliary_summary.csv`。

| 校準法 | α | 四臂平均 event recall | 四臂平均 false episodes／1k 正常點 |
|---|---:|---:|---:|
| Q-prefix | .01 | 0.822 | 2.006 |
| Q-prefix | .005 | 0.784 | 1.763 |
| Conformal window-p | .01 | 0.142 | 0.056 |
| Conformal window-p | .005 | 0.012 | 0.012 |
| Robust-z | .01 | 0.849 | 2.377 |
| Robust-z | .005 | 0.830 | 1.991 |
| POT | .01 | 0.832 | 2.054 |
| POT | .005 | 0.793 | 1.789 |

Conformal 的四臂分開事件召回：α=.01 時 RAW_k3 0.121、RAW_x30 0.092、PCW_k3 0.203、PCW_x30 0.153；α=.005 時四臂約 0.012。Q-prefix／POT／Robust-z 召回較高，但其實際 FAR 明顯高於名目值；各臂／分層及 CI 見 `group_auxiliary_summary.csv`。

此處「對齊」指預登記的同一校準法、同一名目 α 配對，並非按測得的實際 FAR 再配平。最佳 FAR 誤差法 conformal 的 PCW−raw 事件召回差（k3、x30 等權）在 α=.01 為 **+0.0715**（+7.15 個百分點；95% CI +2.88 至 +11.89 個百分點；134 paired groups）。拆開看 PCW_k3−RAW_k3 為 +0.0817 [+0.0258, +0.1475]，PCW_x30−RAW_x30 為 +0.0612 [+0.0163, +0.1184]。α=.005 的平均差為 +0.0004（+0.04 個百分點；95% CI −0.06 至 +0.18 個百分點），接近零且絕對召回都很低。其他校準法、alpha、分層配對結果見 `pcw_raw_recall_bootstrap.csv`。

四臂 macro FAR 的最大−最小範圍（α=.01／.005）：Q-prefix 0.1071／0.1006、Conformal 0.0171／0.0011、Robust-z 0.0188／0.0094、POT 0.1068／0.1000；完整 bootstrap CI 見 `arm_calibration_summary.csv`。

### 預登記判定

按預登記的共同 complete-case、跨三分層等權 Macro \(|FAR-\alpha|\)，**Conformal window-p 是最佳校準法**（0.0178 [0.0111, 0.0265]），明顯低於 Q-prefix、POT 與 Robust-z。然而它不能不加限定地推薦作兩個名目 α 的實用偵測器：非重疊窗解析度不足，α=.005 的四臂平均 recall 僅約 1.2%；α=.01 也只有約 14.2%。結論是「FAR 目標最接近」與「保留事件偵測能力」存在取捨；本研究未預登記 recall 約束下的替代排名，不事後改選方法。

### 覆蓋與 conformal 解析度

最終 audit 為 93 條前綴不乾淨、196 條 scored、0 條未解決 cache miss；所有 196 條 scored 序列皆有 100% test 點、正常點與事件的幾何 score-window 支援（不是 FAR 預測覆蓋），涵蓋 788 個 test 事件。按分層，完成共同案例／乾淨前綴 group 數為 UCR 17/18、MULTI 99/99、NONUCR 18/18；共同 complete-case 總計 134 組。完整覆蓋率與 conformal 解析度見 `coverage_summary.csv`、`full_score_coverage_summary.csv`、`conformal_resolution_summary.csv`。

## 解讀界線

- 這些是固定名目 \(\alpha\) 的操作點比較，不以測試標籤選閾值，也不等同於任何方法在相依資料下的有限樣本 FAR 保證。
- 以窗為單位的非重疊篩選不會使校準分數獨立或可交換；重疊時間窗、分布漂移與「任一視窗覆蓋即標點」均可能使實際 point FAR 偏離 \(\alpha\)。尤其 conformal p 值的解析度受非重疊參考窗數限制。
- 本文 POT 是固定前綴的 90% 門檻 GPD 尾部擬合，不是具有線上更新／漂移處理的原始 SPOT／DSPOT。
- 閾值只以乾淨前綴分數擬合；但 E20 前處理 `lab.own(x)` 會對全序列 detrend／min-max 正規化，PCW whitening 也依全序列 tokens 計算。因此這是「前綴閾值校準」實驗，不是端到端因果／線上程序。
- 完整案例分析會因資料可用性而縮小母體；覆蓋率與各分層組數須與主要排名一併解讀。Pilot 不代表各資料層，也不作方法效果結論。

## 可重現性與產物

最終報告為 `S4_CALIB_REPORT.md`（本檔為同內容繁中稿）。完整合併逐序列 CSV、稽核、首輪快照、miss-only repair metadata、score-support audit、10,000 次摘要與 ledger 均置於本目錄 `results/`；每輪輸入／輸出及程式雜湊記於對應 JSON。重現入口包括 `run_remote.sh`、`run_repair_remote.sh` 及 `run_coverage_audit_remote.sh`。修復只重跑首輪 26 條 miss，26/26 成功；CPU 執行、0 encoder forward、0 GPU 秒。未 commit／push。

## 參考資料

1. Laxhammar, R. & Falkman, G. (2015). “Inductive conformal anomaly detection for sequential detection of anomalous sub-trajectories.” *Annals of Mathematics and Artificial Intelligence*, 74, 67–94. [doi:10.1007/s10472-013-9381-7](https://doi.org/10.1007/s10472-013-9381-7).
2. Xu, C. & Xie, Y. (2023). “Conformal Prediction for Time Series.” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(10), 11575–11587. [doi:10.1109/TPAMI.2023.3272339](https://doi.org/10.1109/TPAMI.2023.3272339).
3. Chernozhukov, V., Wüthrich, K. & Zhu, Y. (2018). “Exact and Robust Conformal Inference Methods for Predictive Machine Learning With Dependent Data.” *Proceedings of COLT 2018*, PMLR 75, 732–749. [PMLR](https://proceedings.mlr.press/v75/chernozhukov18a.html).
4. Siffer, A., Fouque, P.-A., Termier, A. & Largouët, C. (2017). “Anomaly Detection in Streams with Extreme Value Theory.” *Proceedings of KDD 2017*, 1067–1075. [doi:10.1145/3097983.3098144](https://doi.org/10.1145/3097983.3098144).
5. TSB-AD evaluator source: [`TSB-AD/evaluation/metrics.py`](https://raw.githubusercontent.com/TheDatumOrg/TSB-AD/main/TSB_AD/evaluation/metrics.py). 本分析直接計算固定閾值的 point FAR／事件指標，不使用 evaluator 的 oracle threshold fallback。
