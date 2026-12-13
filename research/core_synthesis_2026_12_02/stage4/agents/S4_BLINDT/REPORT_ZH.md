# DEV-A 真實異常形態探索：ViT4TS、CPU 基線與三種候選法

## 摘要

- 只使用凍結的 DEV-A 選集：79 個獨立 `group_id`（TSB-AD-U 62、UCR-Archive-2021 17），共 21,275 views。
- 三種探索法為 multiwindow innovation、prefix phase residual、rank-2 fusion；比較 Matrix Profile、Sub-PCA、NUM、POLY、IForest、ViT4TS M0/FIXED 與 OEWK。
- 主要指標 TSB-AD 官方 VUS-PR：TSB-AD-U 以 FIXED 最高（0.674），rank-2 fusion（0.670）與 OEWK AP-k3（0.667）接近。
- UCR-Archive-2021 以 OEWK AP-k3 最高（0.444）；rank-2 fusion 為 0.277，沒有跨來源的一致增益。
- UCR 單事件 top-1 ±100 點命中：Matrix Profile 與多尺度 discord 各 11/17（0.647），OEWK AP-k3 為 10/17（0.588）。
- Multiwindow innovation 與 phase residual 的跨資料集平均 VUS-PR 偏低；phase residual 只在 77/79 組可用。
- 遠端 CUDA 因 free memory <10 GiB 在任何 forward 前退出；最後由本機 Apple MPS 完成 79/79 anchors。
- 結果是 DEV-A 探索性結果，不是獨立確認或泛化證據。

## 1. 資料、方法與執行

### 選集與邊界

選集由 `selected_dev_a.csv` 固定，TSB-AD-U 62 組、UCR-Archive-2021 17 組，每組一條代表序列。所有偵測器選分數時不使用 labels；labels 僅於事後 metrics 評估讀取。未讀 DEV-B、確認集或其他代理資料。資料形態盤點只用於提出方法假說，不作為打分或調參依據。

### 候選方法

1. **Multiwindow innovation**：寬度 5、17、65、257 的置中局部中位數殘差，除以只由 `train_end` 前綴估出的 robust scale，再跨尺度取最大值。屬全序列可用的自參照分數，非線上因果分數。
2. **Prefix phase residual**：只由正常前綴估週期、線性趨勢、週期相位中位數模板與殘差尺度。`TSBADU::163_Stock_id_15_Finance_tr_500_1st_3` 與 `TSBADU::259_TAO_id_3_Environment_tr_500_1st_7` 週期估計不可用；這兩組不計入 phase 指標，也不進 fusion（phase 覆蓋 TSB-AD-U 60/62、UCR 17/17）。
3. **Rank-2 fusion**：逐點平均五個可用候選分數中最高的兩個經驗百分位：上述兩法、Matrix Profile、Sub-PCA、OEWK AP-k3。使用整段分數分布，屬 transductive 排序分數，不是線上 p-value；不可把其操作點解讀為線上保證。

**比較方法：** MatrixProfile、多尺度 discord、train-prefix AB-join、Sub-PCA、POLY、IForest、NUM_knn1_m4、level deviation、DIFF；ViT4TS M0 的 ORIG、FIXED、P-only 診斷，以及 OEWK AP-k3／P-only。KShapeAD 因首條長序列耗時逾 10 分鐘且 RSS 約 4.4 GiB 而停止；Sub-KNN 未納入。

### Anchor 與評估設定

- 上游 VLM4TS commit：`0be0fc57112debc488b646202884547465d4a0fa`、source tree SHA-256：`db2eb1d7aaa174e8d416933be551b81eccc6bac6fe3c1820e4de823dc40a28c2`；公開 CLIP 權重 SHA-256：`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`；視覺寬度 896。
- 每個 view 為 240×240、240 點窗、stride 60；最多 768 views 時使用全部 refs，較長序列使用均勻抽樣 128 refs；OEWK `k=3`、重疊排除距離 240。
- 遠端 NVIDIA preflight free memory 低於 10 GiB，零 forward 退出，沒有取得 slot4 lock。隨後以本機 Apple MPS 執行；MPS 不支援 float64，harmonic aggregation 的 double 累加改在 CPU 執行，其他 encoder 與 memory scoring 在 MPS。
- 完成 79/79 個 score archives，成功 encoder forwards 為 21,275。Ledger 納入早期失敗 smoke forwards 後淨計 21,355，低於 40,000 上限；遠端與本機 Stage 4 ledger 均有紀錄。
- 主指標為 TSB-AD `get_metrics(version="opt_mem")` 官方 VUS-PR；AUC-PR、test-only VUS-PR/AUC-PR、UCR top-1 ±100 點命中為輔助指標。79/79 序列有評估、0 skipped，共 21,745 長格式 metric rows。`opt_mem` 在 seed `202712060001` 的短 parity fixture 上，與預設 `opt` 的共同比標量完全一致。
- Group summary 以 `group_id` 等權彙總，bootstrap 2,000 次並報 95% CI。操作點門檻為每序列 `train_end` score 的 99.5 百分位；event recall 容許 ±8 點，false episode 間隔 8 點。VUS/AUC whole-series 是標準排序指標，不是 test-only 指標。

## 2. 主要結果

### 官方 VUS-PR（平均與 group-bootstrap 95% CI）

**TSB-AD-U（62 groups）**

| 方法 | VUS-PR |
|---|---:|
| ViT4TS FIXED | 0.674 [0.593, 0.754] |
| Rank-2 fusion | 0.670 [0.602, 0.738] |
| OEWK AP-k3 | 0.667 [0.589, 0.742] |
| ViT4TS ORIG | 0.655 [0.577, 0.732] |
| NUM_knn1_m4 | 0.513 [0.428, 0.597] |
| Sub-PCA | 0.508 [0.419, 0.604] |
| Multiwindow innovation | 0.445 [0.356, 0.530] |
| Prefix phase residual | 0.398 [0.313, 0.487]（60 groups） |
| Matrix Profile | 0.365 [0.284, 0.450] |
| Multi-scale discord | 0.353 [0.274, 0.433] |

FIXED、rank-2 與 OEWK AP-k3 的 group-bootstrap 區間高度重疊；rank-2 相對 FIXED 的平均差僅 −0.004。此結果不支持 rank-2 在 TSB-AD-U 上有明確 VUS-PR 增益。

**UCR-Archive-2021（17 groups）**

| 方法 | VUS-PR |
|---|---:|
| OEWK AP-k3 | 0.444 [0.280, 0.601] |
| Multi-scale discord | 0.391 [0.244, 0.536] |
| OEWK P-only | 0.381 [0.244, 0.529] |
| Train-prefix AB-join | 0.327 [0.187, 0.471] |
| Matrix Profile | 0.314 [0.179, 0.456] |
| Rank-2 fusion | 0.277 [0.158, 0.405] |
| ViT4TS FIXED | 0.207 [0.074, 0.353] |
| Sub-PCA | 0.117 [0.030, 0.227] |

OEWK AP-k3 在 UCR 的平均 VUS-PR 高於 rank-2 fusion 0.167；兩法 17 組配對 bootstrap 差值 95% CI 為 [0.061, 0.287]（事後探索比較，20,000 次重抽）。OEWK AP-k3 與 multi-scale discord 的差值 CI 跨 0，不能據此斷言普遍優於 discord。完整比較見 `results/paired_vus_differences.csv`。

### 輔助排序指標

- **官方 AUC-PR：** TSB-AD-U rank-2 fusion 最高（0.604 [0.530, 0.678]），高於 FIXED 0.538 [0.445, 0.626]、OEWK AP-k3 0.539 [0.448, 0.624]；但主要 VUS-PR 並未同步提升。UCR 以 OEWK AP-k3 最高（0.468 [0.283, 0.651]）。
- **Test-only VUS-PR：** TSB-AD-U rank-2 0.697、OEWK AP-k3 0.684、FIXED 0.683；UCR OEWK AP-k3 0.500、OEWK P-only 0.474、discord 0.429。
- **UCR top-1 ±100 點：** Matrix Profile 與 multi-scale discord 各 11/17（0.647 [0.412, 0.882]）；OEWK AP-k3 10/17（0.588 [0.353, 0.824]）；rank-2 6/17（0.353 [0.118, 0.588]）。

### Train-prefix 合法門檻操作點

以下為 group 等權平均；event recall 的分母只包括有 test event 的組。rank-2 score 使用整序列百分位，雖然 threshold 只由 train prefix 決定，仍非線上可得分數。

| 資料集 | 方法 | Event recall ±8 | Test point FAR | False episodes / 1,000 點 |
|---|---|---:|---:|---:|
| TSB-AD-U | FIXED | 0.728 | 0.041 | 0.539 |
| TSB-AD-U | OEWK AP-k3 | 0.713 | 0.067 | 0.633 |
| TSB-AD-U | Rank-2 fusion | 0.841 | 0.050 | 3.068 |
| TSB-AD-U | Multiwindow innovation | 0.769 | 0.020 | 2.687 |
| TSB-AD-U | Prefix phase residual | 0.910（59 groups） | 0.323 | 4.409 |
| TSB-AD-U | Train-prefix AB-join | 0.857 | 0.478 | 3.900 |
| UCR-Archive-2021 | OEWK AP-k3 | 0.824 | 0.014 | 0.530 |
| UCR-Archive-2021 | Rank-2 fusion | 0.706 | 0.017 | 1.496 |
| UCR-Archive-2021 | Matrix Profile | 0.706 | 0.022 | 1.006 |
| UCR-Archive-2021 | Multi-scale discord | 0.765 | 0.017 | 0.967 |
| UCR-Archive-2021 | Prefix phase residual | 0.588 | 0.125 | 4.490 |
| UCR-Archive-2021 | Train-prefix AB-join | 1.000 | 0.674 | 2.207 |

高 event recall 並不保證低誤報：例如 prefix phase residual 與 AB-join 的 FAR／false episodes 偏高。ViT M0/OEWK 是零樣本 self-reference 分數，並非只用正常前綴建立的 detector；此處只將 train-prefix threshold 作為固定 operating-point 診斷。

## 3. 結論

- **【事實】** 在 TSB-AD-U，FIXED VUS-PR 0.674 略高於 rank-2 0.670 與 OEWK AP-k3 0.667；bootstrap 區間重疊。rank-2 的 AUC-PR／test-only VUS-PR 較高，但不能代表主要 VUS-PR 的穩定增益。
- **【事實】** 在 UCR，OEWK AP-k3 VUS-PR 0.444 居首，top-1 命中 10/17；Matrix Profile 與多尺度 discord 的 top-1 各為 11/17。rank-2 的 VUS-PR 0.277、top-1 6/17，未能保留 OEWK 的 UCR 優勢。
- **【事實】** Multiwindow innovation 的整體 VUS-PR 為 TSB 0.445、UCR 0.025；它在 Stock（4 groups，0.979）、TAO（1 group，0.992）、Yahoo（5 groups，0.871）有高 family 平均，但不能推成跨家族優勢。Prefix phase residual 覆蓋 77 組，整體排序結果偏弱，且操作點 FAR 偏高。
- **【推論】** 本選集較支持「方法效能依來源／異常形態異質」而非單一 detector 勝出。Rank-2 在 TSB 的輔助指標有訊號，但 UCR 反例明顯；目前不應視為可靠融合方法。
- **【假說】** ViT patch-memory 對部分 UCR 波形形態有幫助，而低成本局部創新分數可能適合少數具穩定尺度特徵的家族；需在未曝光、預先分組的確認資料上再檢驗。

## 4. 限制與交付

- 這是 DEV-A 探索集，已曝光且參與方法設計；不得當作獨立確認或泛化證據。UCR 僅 17 groups，family-level 小樣本 CI 很寬。
- Rank-2 是 transductive；multiwindow 使用置中鄰域；ViT self-memory 使用整段 views。它們都不能不加限定地描述成純線上方法。
- `prefix_phase_residual` 兩個 unavailable TSB groups 未計入該法 metrics；test-only VUS 在 TSB 有一組因 test suffix 無 anomaly 而不定義。
- KShapeAD 因資源限制排除，Sub-KNN 未納入；因此比較不涵蓋所有可能強基線。
- 本機 MPS encoder 套件：PyTorch 2.15.0、open_clip_torch 4.2.2；正式 evaluator：TSB-AD 1.5、NumPy 1.26.4、scikit-learn 1.7.2。Metrics code SHA-256 `707942041922a6a0d36d5b47fc1714c77d4526a1929de4bf58ef934fa785d607`；完整 evaluator provenance 與 output hashes 見 `results/evaluation_run.json`。
- Anchor archive 的 scorer SHA-256 分別為 `2ffddf24…`（pilot 1 組）、`877d1fc7…`（72 組）、`d7ae665c…`（6 組）；分段重播期間只改 preflight／ledger 控制碼，scoring 路徑與設定不變；每個 archive 保留其完整 hash。
- Candidate archives 的 code SHA-256 為 `d97b8a0e…`（79 組）；目前 `dev_a_candidates.py` 為 `bd6f6eda…`，僅再省略 unavailable phase 的零值 placeholder。舊 archive 的這兩列已由 evaluator 依 metadata 排除。
- 交付包含 `results/per_series_metrics.csv.gz`、`results/grouped/per_sequence_scores.csv`、`group_summary.csv`、`group_family_summary.csv`、`group_coverage.csv`、`paired_vus_differences.csv`、`evaluation_run.json`，以及選集、重播腳本、協定、波形檢視圖與兩份 Stage 4 ledger。逐點原始 score archives 保留在遠端 `~/core2612/S4_BLINDT/`。
- 未執行 commit、push 或 merge。
