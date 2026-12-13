# S4_POP 預登記：族群參照記憶庫

建立時間：2026-12-07；所有結果均限 DEV-A 開發資料，不作獨立確認證據。

## 假說與邊界

【假說】ViT4TS/OEWK 的同序列參照可能把重複異常吸收進「正常」記憶。改用同 `group_family`、不同 `group_id` 的 DEV-A 其他序列 `_tr_` 前綴視窗作弱標註正常庫，可能恢復對該型態的敏感度；代價可能是跨序列正常變異、來源漂移或前綴污染增加誤報。族群與自參照分數的分歧可能提供 label-free 型態診斷，但本輪不以此挑選或路由模型。

此實驗沿用 layer-12、P patch tokens、240 點窗／stride 60、`Own`（全序列 detrend＋min-max）、跨所有 reference patch 取 cosine 距離最小值、每 query patch 跨 reference window 取第 3 小距離、i96 P-only readout、點分數 view-stitch。Reference 數 `R≤400`；pool 大於 400 時依排序後 `(series_id, window_start)` 的候選序列，以等距 `linspace` 索引固定抽 400 個，不足則全取。Target group 的所有序列均排除於該 target 的族群 pool。

族群 pool 僅由同一 `group_family` 且不同 `group_id` 的 DEV-A 序列之 train-contained windows 組成。train-contained 定義為在固定 240/60 全序列視窗起點集合中，滿足 `start + 240 ≤ train_end` 的視窗；`train_end` 只從 `_tr_<n>_` 檔名讀取。方法建庫不讀任何 Label、不依標註清理或排除前綴；所有前綴一律視為弱標註正常，污染如實揭露。沒有其他 group 的 target 依規格退回 self-reference，並保存 fallback 標記。

RAW 為原始 layer-12 token。PCW 的白化統計**只由當次 target 可用的族群 reference pool**估計：先按 patch 位置扣 reference token 均值，再對池化中心化 token 估 shrinkage ZCA（λ=0.1）；相同變換套用 query 與 references。無族群 pool 時以 target 自身全部 query tokens 估統計，並標記 fallback。這個選擇避免用 query suffix 擬合族群白化統計，但 reference prefix 對 anomaly label 仍不保證乾淨。

## 固定樣本

Pilot 最多 40 條，固定抽 40 個不同 `group_id`，seed=`202712070401`。從 `e20_list.csv` 與 `dev_split_v1.csv` 以 `series_id` 精確連接，僅 DEV-A；跨 cohort 共用的來源 group 優先歸入 MULTI，避免同一 group 重複計數；group 內代表序列也只從該優先 stratum 的成員中抽。按下列 bucket 各不放回抽 group，再在 group 內抽一條代表序列；每個 bucket 均先依字典序固定候選，再由同一 Python `random.Random(seed)` 抽樣：

| Bucket | 名額 |
|---|---:|
| MULTI、存在不同同家族 DEV-A group | 25 |
| MULTI、沒有不同同家族 DEV-A group（自參照 fallback） | 2 |
| UCR（不與上兩桶共用 group） | 10 |
| NONUCR（不與上兩桶共用 group） | 3 |

選取程式為本目錄 `select_pilot.py`；生成的 `pilot_manifest.csv` 與 `selection_metadata.json` 是凍結樣本。選樣只用來源、分層、group、split 及 reference 覆蓋 metadata，不讀 Label 或分數。若任何 bucket 候選不足，停止而不改 quota 或 seed。

## 預先固定分數（不超過三個）

1. **族群 OEWK-k3（兩個空間）**：`POP_RAW_k3`、`POP_PCW_k3`。主臂為 `POP_RAW_k3`；PCW 統計量使用上述族群 pool。
2. **排名平均診斷分數**：以每條序列內 empirical percentile rank 將 `POP_RAW_k3` 與同序列 `SELF_RAW_k3` 轉為 `[0,1]`，逐點等權平均為 `POP_SELF_RANK_MEAN`。此為事前指定的描述性候選，不作選模。
3. **分歧診斷（非 detector／不選模）**：`route_gap = mean_t |rank(POP_RAW_k3)_t − rank(SELF_RAW_k3)_t|`；另存有號平均差 `route_signed = mean_t(rank_POP − rank_SELF)`。只描述其與兩臂配對 VUS 差的關聯及分位組摘要，不以 Label 設閾值、不據此選臂。

## 對照、指標與分析

- 主要指標：與 E20 同契約的 S4_MAIN mini-lab VUS-PR（`sw=100`）；另報 AUC-PR。對完整 target 序列評估，完全沿用 E20 的時間座標及讀出契約；因此此為離線排序比較，不宣稱 prefix-only 因果部署效能。為保持與歷史 E20 臂可比，對照數值取已保存 E20 per-series metrics；`RAW_x30`、`RAW_k3`、`PCW_k3` 都是 self-reference、R≤400。
- 預先指定配對對比（左減右）：(i) MULTI pilot 的 `POP_RAW_k3 − RAW_x30`（主對比，另報只含有外部 pool 的 MULTI）；(ii) UCR 的 `POP_PCW_k3 − PCW_k3`；(iii) Pilot 全部 40 組的 `POP_RAW_k3 − RAW_k3`。並按 MULTI/UCR/NONUCR 分層報 group means、覆蓋數及 fallback 數。`POP_SELF_RANK_MEAN` 僅報分層摘要，非確認性選模證據。
- 每個 group 先合併其序列（pilot 每組一條），配對 group bootstrap 10,000 次、seed=`202712070402`、percentile 95% CI。逐序列保存 VUS/AUC、pool size、外部 reference series/group 覆蓋、是否 fallback、使用 token forwards。
- Label-free 的建庫、抽樣、token whitening、分數與分歧特徵都不讀標註。標註只在分數固定後由 evaluator 計算 VUS/AUC 及事後前綴污染稽核。不得把標籤用來篩掉 reference windows。

## Pilot 後全量判準

僅當「MULTI 且有外部 pool」的 pilot `POP_RAW_k3 − RAW_x30` VUS 點估計至少 `+0.020`，且 group-bootstrap 95% CI 下界 `>0`，才對 `e20_list.csv` 的全 289 條 DEV-A 清單執行相同固定分數與 reference 規則；否則停止於 pilot。全量執行前須確認額外 layer-12 forwards 預估不超過 25,000，超出則不改 R、不換取樣規則，記為配額阻擋而不全量執行。全量 bootstrap seed=`202712070403`。這是探索性升級 gate，不是獨立確認或論文主張成立的門檻。

## 主要限制

TSB-AD `_tr_` 是資料切分欄位，不可等同乾淨正常段。S4_ONLINE 在其固定 59 條多事件樣本中事後發現 22/59 條 prefix 有異常標籤（942 點、98/4,156 train windows）；這是污染風險先例，不代表本 pilot／整個 DEV-A 的污染率。若另做前綴乾淨子集，僅作清楚標記的事後敏感度分析，不能替代未清理主分析。

## 可重現性及參考文獻

方法程式、固定 manifest、遠端／本機 ledger、逐序列 metrics 及輸入 hash 均保留在 `S4_POP` 交付目錄；token 只寫入遠端代理目錄。核心論文先例與差異另見 `S4_POP_REPORT.md`。

- PatchCore：Roth et al., CVPR 2022, [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)；few/many-shot PatchCore study：Santos et al., [arXiv:2307.10792](https://arxiv.org/abs/2307.10792)。
- WinCLIP / WinCLIP+：Jeong et al., CVPR 2023, [arXiv:2303.14814](https://arxiv.org/abs/2303.14814)。
- AnomalyDINO：Damm et al., WACV 2025, [arXiv:2405.14529](https://arxiv.org/abs/2405.14529)。
- MuSc：Li et al., ICLR 2024, [arXiv:2401.16753](https://arxiv.org/abs/2401.16753)。
- TS foundation comparators: MOMENT, Goswami et al., ICML 2024 [PMLR](https://proceedings.mlr.press/v235/goswami24a.html); TimeRCD, Lan et al., ICLR 2026 [OpenReview](https://openreview.net/forum?id=yXqnyIvGAy); PaAno, Park & Kang, ICLR 2026 [OpenReview](https://openreview.net/forum?id=NXThkM7Iym).
- TSB-AD: Liu & Paparrizos, NeurIPS 2024 benchmark [paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf); project dataset/code [TSB-AD](https://github.com/TheDatumOrg/TSB-AD). `_tr_` split lengths and local S4 prefix audit are recorded separately from any claim of label cleanliness.
