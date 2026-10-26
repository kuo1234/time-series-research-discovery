# PaAno／TimeRCD／HYDRA：一次選題決策

2026-10-26｜[Issue #33](https://github.com/kuo1234/time-series-research-discovery/issues/33)｜`DESIGN_ONLY / NO_MODEL_EXECUTION`

## 決策

**`NOVELTY_OR_BASELINE_SUBSUMED_STOP`，`NO_DEFENSIBLE_METHOD_YET`。** 三篇方法及官方來源均已定位，但這輪候選分別落在 paper-code fidelity、普通 context overlap、作者已比較的 score aggregation，尚無具體機制能同時越過最簡修正／最近先例與真實資料可識別性要求。這不是三個方法的品質負實驗，也不主張不存在可改良模組；不因本輪禁止執行而把可取得程式／權重誤標成不存在。

**本輪不推薦任何方法進入論文實作。** 若 owner 要在三者中優先投入下一筆「釐清」成本，首選 **PaAno／negative-candidate sampling 的 paper-code 契約**，備選 **HYDRA／ANN neighbor topology 的 reproducibility 契約**。這是追查優先序，不是兩條實驗線或已通過的新方法題目；TimeRCD overlap 保留為必備簡單 baseline，不能單獨當貢獻。

只新增本文件。#20/H5 仍由 Claude 獨立推進；#31/PR #32 的 `MEMORY_NOVELTY_TOO_LOW_STOP` 與 #26/PR #27 的 `METHOD_NOT_ACCEPTED` 不變，不借用其 caches、test labels、門檻或 confirm。

## 查核身分與 source-level 機制

以下日期為查閱日 2026-10-26；SHA 是 reviewed snapshot，不是未來最新版保證。論文主張、source 行為與研究假說分開標示。

| 方法／正式來源 | 固定官方 source | 可用性／重訓需求 |
|---|---|---|
| [PaAno，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5991785875cf5eee9c29e2ed7d26d1c0-Abstract-Conference.html) | [`jinnnju/PaAno@d4c67116190efa4592dc6a8a157ced0def68b6af`](https://github.com/jinnnju/PaAno/tree/d4c67116190efa4592dc6a8a157ced0def68b6af)，2026-05-15 commit | 不是可直接套用的 pretrained foundation model；官方入口每序列 train，CPU/CUDA 自動選擇。quick-start 單 seed，不能冒充 paper 的多 seed 實驗 |
| [TimeRCD，ICML 2026，PMLR 306](https://proceedings.mlr.press/v306/lan26b.html) | [`thu-sail-lab/Time-RCD@372bb980426b2f67007311c6f3165ab789c79bef`](https://github.com/thu-sail-lab/Time-RCD/tree/372bb980426b2f67007311c6f3165ab789c79bef)；benchmark integration 另釘 [`768bb4e2b019280bd47eb116ef976ca1b8360b0f`](https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f) | 有公開 inference API 與 HF checkpoint metadata；本輪不下載／讀取 weights。既有權重理論上可免重訓，CPU 路徑存在但時間／記憶體未測 |
| [HYDRA，P. ACM Manag. Data 4(3)，Article 197，SIGMOD 2026](https://doi.org/10.1145/3802074)；[作者 paper](https://paparrizos.org/papers/HuangSIGMOD26a.pdf) | [`TheDatumOrg/HYDRA@4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b`](https://github.com/TheDatumOrg/HYDRA/tree/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b)，2026-06-14 commit | 此處是 hierarchy-driven anomaly detector，不是同名分類器。無神經訓練／weights；`fit` 可指 ANN 建索引，不能說成零計算。CPU 可設計執行，未實測 |

### PaAno：training／sampling 是真正要隔離的模組

- **Source：** [preprocessing L28–53、L107–125](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/utils/data_preprocess.py#L28-L53) 從檔名讀 train boundary、stride-1 切 patches；[main L66–132](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/main.py#L66-L132) 使用 train statistics 或 RevIN、每序列訓練，建 train memory，對 concatenated full series 評分。輸出包含 train 部分不等於已證 test leakage；須先固定真正的評估 support，不能混比較只評 test suffix 的分數。
- **Source：** [model L7–46](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/model.py#L7-L46) 是四層 1D CNN、64-D encoder、256-D projection 與 binary pretext head。[train L15–30、L60–103、L141–161](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/train.py#L60-L103) 以 ±1/±2 shift 當 positive，preceding-patch 關係／random pairing 作 pretext，pretext 權重在前 20% iterations 衰減。scripts 使用 patch96、batch512、100 iterations、AdamW/lr1e-4，並開 RevIN；這些不是已驗證的當前環境執行結果。
- **需要釐清的 fidelity 差異：** [train L116–132](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/train.py#L116-L132) 計算 `z_anchor @ z_pos.T`，遮 diagonal，再選 cosine 最遠的其他 **shifted positives**；paper §3.3 的文字描述為 minibatch 其他 patch。先保留原碼作 O baseline，再把 `anchor @ anchor.T` 作 paper-faithful control P；未經作者確認，不宣稱 P 才是唯一正解，也不稱已發現性能 bug。paper Appendix D 已比較 farthest／closest／median／random／InfoNCE，泛稱「換負樣本」不足以成題。
- **Source：** [memory L12–65](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/utils/utils.py#L12-L65) 對 normalized train embeddings 作 MiniBatchKMeans，再取各中心最近實際向量；0.1N 的目標被至少 min(500,N−1) 的 floor 覆蓋，短序列不一定是 paper 的 10% bank。[evaluation L6–50](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/utils/evaluation.py#L6-L50) 用 top-3 cosine 距離平均，再將 covering-patch 分數平均回各點；main 呼叫 TSB 類 metrics，沒有獨立正常 calibration 管線。bank floor 修正只能先當效率／parity control，不能混入 sampling 改動。
- **依賴：** [requirements](https://github.com/jinnnju/PaAno/blob/d4c67116190efa4592dc6a8a157ced0def68b6af/requirements.txt) 有版本條件；未安裝或 import。未在檢視入口發現通用 pretrained-weight 載入路徑；不等於保證任何地方都沒有作者另發權重。

### TimeRCD：context-relative classification，不是 reconstruction residual

- **Paper：** synthetic trend／seasonality／noise 與依賴結構生成 context-relative temporal／relational anomaly supervision；Transformer 從 query patch 與周圍 context 辨識 normality。main protocol 固定 context5000，附錄已研究 context 長度，不能說作者忽略 context。
- **作者 integration 的訓練元件：** [TimeRCD_pretrain_multi L79–126](https://github.com/thu-sail-lab/Time-RCD/blob/768bb4e2b019280bd47eb116ef976ca1b8360b0f/models/time_rcd/TimeRCD_pretrain_multi.py#L79-L126) 提供 masked reconstruction MSE 與 anomaly cross-entropy；這是訓練目標，不代表 inference 用 reconstruction residual。reviewed tree 未找到 README 命令所指的 `training.py`，完整 optimizer／joint-loss recipe 標 **`CODE_OR_METHOD_UNVERIFIED`（僅完整 pretraining loop）**；不能把已公開 inference source 也一併稱未驗證。
- **Source：** [detector L12–17、L63–85](https://github.com/thu-sail-lab/Time-RCD/blob/372bb980426b2f67007311c6f3165ab789c79bef/time_rcd/detector.py#L63-L85) 是 window5000、patch16、uni batch64／multi batch1；[_inference L17–46](https://github.com/thu-sail-lab/Time-RCD/blob/372bb980426b2f67007311c6f3165ab789c79bef/time_rcd/_inference.py#L17-L46) **先對整個輸入算 mean/std**，再作 non-overlap partition、末尾 repeat-last padding。不是每 chunk 分別正規化。[_inference L88–117](https://github.com/thu-sail-lab/Time-RCD/blob/372bb980426b2f67007311c6f3165ab789c79bef/time_rcd/_inference.py#L88-L117) 使用 anomaly head、平均 variate 維 logits、softmax 輸出 scores；短於5000的輸入採實際長度。
- **閾值／evaluator：** main 是 inference API；[README L121–126](https://github.com/thu-sail-lab/Time-RCD/blob/372bb980426b2f67007311c6f3165ab789c79bef/README.md#L121-L126) 指向獨立 integration branch，不能用 main 缺 eval 推論官方無 evaluator。[Tutorial](https://github.com/thu-sail-lab/Time-RCD/blob/372bb980426b2f67007311c6f3165ab789c79bef/Tutorial.md#L133-L146) 的 .995 quantile 是 calibration 範例，不是已有效的通用 threshold。paper 報 Affiliation-F、F1-T、Standard-F1、VUS-PR；本輪未重現其數字。
- **作者 benchmark 入口：** [models/TimeRCD L367–405](https://github.com/thu-sail-lab/Time-RCD/blob/768bb4e2b019280bd47eb116ef976ca1b8360b0f/models/TimeRCD.py#L367-L405) 明確以 stride=win_size 呼叫[dataset](https://github.com/thu-sail-lab/Time-RCD/blob/768bb4e2b019280bd47eb116ef976ca1b8360b0f/utils/dataset.py#L6-L20)，是non-overlap；[evaluation/metrics L257–297](https://github.com/thu-sail-lab/Time-RCD/blob/768bb4e2b019280bd47eb116ef976ca1b8360b0f/evaluation/metrics.py#L257-L297) 混合threshold-free與threshold-dependent輸出，pred=None可走oracle threshold，不能將那些test-threshold結果當部署效果。main與integration commit均為2026-08-01（UTC）。
- **可得性：** [HF metadata](https://huggingface.co/thu-sail-lab/Time-RCD) 列出 uni／multi `.pth`，各約445 MB；只查 metadata，不驗證檔案 bytes、checkpoint 載入與 model-code parity。[pyproject](https://github.com/thu-sail-lab/Time-RCD/blob/372bb980426b2f67007311c6f3165ab789c79bef/pyproject.toml) 要 Python≥3.10、torch／numpy／einops／HF 等；pretraining generation 有[作者另庫](https://github.com/thu-sail-lab/TSAD_dataset_gen_public)，不以重做預訓練當低成本第一步。
- **發布權重身分：** root再次讀取HF JSON metadata，revision=`0880420070a524efe14d7e163b34dcca90d2be1b`，ungated；uni 444,828,860 bytes、LFS宣告SHA256=`be8906c6a62f16cedd8fe0fe48ef11c4363099633ed6ba8780af819337f7ffaa`；multi 444,841,116 bytes、`a497ac910f24f8fb347d690a21b60d74bc04785ebc777880553c158dea4434d0`。這是server metadata，不是對下載權重實算hash。
- **普通 overlap 不足以新穎：** 現行 [TSB-AD adapter L60–95](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/Time_RCD.py#L60-L95) 的 dataset 接受 stride，但 [caller L450–457](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/Time_RCD.py#L450-L457) 固定 stride=window。因此**不能說完整 overlap ensemble 已是公開 API 功能**；能說的是「改 stride＋overlap averaging」是普通 inference control，沒有提出新的 relative-context 比較算子。這個第三方 adapter 也不能冒充作者兩個 branch 的 exact parity。

### HYDRA：hierarchy 是 reference 集縮減，不等於改 window resolution

- **Source：** [loader L5–15](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/HYDRA/HYDRA_loader.py#L5-L15) 在 exact／approx 間選擇；[approx](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/HYDRA/models/HYDRA_approx.py#L201-L280) 以 overlapping flattened raw windows 作 Euclidean NN，multivariate 先 whole-series channel z-score，univariate 不另做此步；無 per-window norm。每層 self-excluded 1NN graph、reverse indegree／parent grouping、代表點遞減，再對全部原窗口算各層 reference distance。層級是 bank 粗細，不是自動改變 subsequence 長度。
- **聚合：** [approx L267–280](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/HYDRA/models/HYDRA_approx.py#L267-L280) 每層全序列 z-score，取 level-wise **max**，再 overlap-average 回 timestamp。作者 paper 已有 single-level／Outlier Ensemble 聚合對照，不能把「沒有強 aggregation baseline」當前提。
- **確認的契約差異：** paper tie 用 min index，程式 seeded random tie；paper z denominator 有 delta，source sd>0 才標準化、否則 zeros。[HNSW_index](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/HYDRA/models/HNSW_index.py) auto 取決於 hnswlib 是否安裝，否則 sklearn；[requirements](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/requirements.txt) 未保證安裝 hnswlib，loader 的 ef=40／construction100 也須獨立凍結。這些會影響重現契約，沒有量測就不能說改了 accuracy／latency。
- **入口不能混稱：** README package loader 使用 `ensemble_maxpool_windows`；repo 內[舊 TSB wrapper](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/TSB-AD/TSB_AD/model_wrapper.py) 呼叫不存在的 `ensemble_scores()`，不能拿它直接當可重現入口。[main L40–62](https://github.com/TheDatumOrg/HYDRA/blob/4e487b7ee1339ae985b2f0a5e874bbc31f99bc0b/HYDRA/main.py#L40-L62) 雖建 data_train 卻未用，實際 full-series 建階層；MinMax＋mean+3sd 是 demo 後處理，非已核准正常 alarm-budget 評估。Label 是 evaluator 輸入，不是已證 detector 使用 labels。

## 每法最多兩個假說，及真正可能否決它的反例

| 方法／出錯層 | 候選假說（未證實） | 最強反例／反證與目前處置 |
|---|---|---|
| PaAno／sampling | 邊界附近 ±2 shift 跨事件，或不同正常 mode 被選為 farthest negatives，造成錯誤 supervisory pair | 遠離邊界、shift-invariant embeddings 時 positive 合理；normal modes 雖在 embedding 被分離，各自存在於 normal bank 時仍可全被判正常。訓練分離不等於 detection 失敗。CARLA／PCRTA 已有 semantic selection，paper 自己 farthest ablation 也反對先換掉策略 |
| PaAno／candidate tensor | shifted-positive negative pool 與 anchor pool 不同可能改變梯度 | 若 shifted features≈anchor features，兩者負樣本排序完全相同；source-paper mismatch 需作者釐清。即使 P 更好，也先是 fidelity 修正，不能直接升為新穩健訓練法 |
| TimeRCD／context origin | 同一事件跨5000 seam時可見 context 改變，可能造成 score 不穩 | stationary/repeating context、所有 phase 都提供同等背景時 overlap 只增成本；長事件若佔所有 contexts，平移不會新增乾淨參考，平均還可能沖淡短事件。source 全序列正規化也反駁「chunk norm跳變」的錯誤診斷 |
| TimeRCD／context support | benign regime transition 或 context contamination 可能改變 relative normality | transition 可能正是 context模型已學到的正常變化，或同一形狀真的是故障；無 mode／事件語意 GT 時不能區分 false alarm 與真事件。本輪沒有第二個改法，不能加 gate／重訓湊題 |
| HYDRA／ANN topology | approximate NN miss 經多層 grouping 放大，改變 representatives | 若 exact／ANN neighbor 一致、代表集與排序穩定，就無可改缺陷；paper exact-vs-approx ablation 已支持近似效率，不能先假定不可靠。固定後端／提高 ef 是最簡 control，不是新算法 |
| HYDRA／normalization/aggregation | 大 tail score 影響全層 mean/sd，可能改變中等事件排序 | `max_l Z_l(t)` 不會壓低已存在的任一標準化 level 值；加 level 可改 ranking/校準但不等於「有效層被平均吃掉」。作者 z-max 對照已強；median/MAD、rank/max/mean 是普通校準基線，沒有本題獨有算子 |

一個純代數 sanity check（本輪可執行；不含模型或真實 labels）：

```python
# Shift-invariant features make the two PaAno candidate pools identical.
A = [(1., 0.), (0., 1.), (-1., 0.)]
P = A.copy()
def farthest(pool):
    return [max((j for j in range(len(A)) if j != i),
                key=lambda j: 1-sum(x*y for x, y in zip(a, pool[j])))
            for i, a in enumerate(A)]
assert farthest(A) == farthest(P)
# HYDRA's max cannot attenuate an already standardized level value.
levels = [[0., 2., -1.], [1., -1., 3.]]
combined = [max(col) for col in zip(*levels)]
assert all(combined[t] >= row[t] for row in levels for t in range(3))
print('algebra sanity checks passed')
```

這些只否決過強的「一定失敗」敘述，不表示任一模型有或沒有真實品質改善。

## 最近先例：每法至少三項，排除的是機制而非 benchmark 名稱

| 對象 | 原論文／官方來源 | 與候選模組的直接關係與區別 |
|---|---|---|
| PaAno | [PCRTA，IJCAI 2024](https://ijcai.org/proceedings/2024/548) | perturbation classifier pseudo-labels 指導 positive/negative selection，直接涵蓋泛稱「依語意選 pair」；不同於 PaAno 的 cheap temporal shift，不是說兩者 loss 完全相同 |
| PaAno | [CARLA，2023 preprint／2025 journal，作者 code](https://github.com/zamanzadeh/CARLA) | 指出 augmentation 不必保持 positive、temporal distance 不等於 negative；注入異常及 neighbor/farthest 信息選樣。僅加 clean/robust sampling 不能跳過此基線 |
| PaAno | [COCA](https://arxiv.org/abs/2207.01472) | reconstruction-derived positives、one-class contrastive objective，避開顯式 negatives；是「移除不可靠 negative」的替代機制，非同一模型，完整替換不是單模組公平比較 |
| TimeRCD | [NCAD，IJCAI 2022](https://ijcai.org/proceedings/2022/394) | overlapping fixed windows 的 context/suspect discrepancy，synthetic anomaly supervision；直接使普通重疊 contextual scoring 成為強簡單 baseline。非 TimeRCD 的大規模 zero-shot pretraining |
| TimeRCD | [Anomaly Transformer，ICLR 2022，作者 code](https://github.com/thuml/Anomaly-Transformer) | prior/series association discrepancy 已用相對關係作 anomaly signal；不是 TimeRCD query-context分類，不能把「relative comparison」本身當新穎 |
| TimeRCD | [DCdetector，KDD 2023，作者 code](https://github.com/DAMO-DI-ML/KDD2023-DCdetector) | patch／in-patch dual-attention discrepancy、contrastive representation；與 context尺度變換／多比較有接近之處，但非證明 context offset ensemble 已完整相同 |
| HYDRA | [Matrix Profile II／STOMP，ICDM 2016](https://doi.org/10.1109/ICDM.2016.0085) | nearest-neighbor subsequence discord；單尺度 rare-pattern reference baseline，重複異常可互相匹配正是 HYDRA 已針對的限制 |
| HYDRA | [SAND，PVLDB 2021](https://www.vldb.org/pvldb/vol14/p1717-boniol.pdf) | recurring normal patterns 的 cluster reference、frequency/temporality 加權與 online adaptation；不能把 recurrence weighting 當未有人做。不是 HYDRA 靜態 representative hierarchy |
| HYDRA | [Series2Graph，PVLDB 2020](https://www.vldb.org/pvldb/vol13/p1821-boniol.pdf) | subsequence graph density／variable-length anomaly scoring；是 graph/hierarchy相關強對照，非相同 z-max bank hierarchy |

此 targeted search 不足以證明世界上沒有新機制，也沒有把「作者沒有在某子集測過」當 novelty。HYDRA 自身 SL／Outlier Ensemble 對照與 PaAno 自身 sampling 對照必須保留，不能只列較弱外部模型。

## 真實資料：先追原始 release，再承認未知

固定 [TSB-AD `303dffbfc11612995b17b06633f8c9d0ea0e38e5`](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5)。[Datasets README L9–13](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/README.md#L9-L13) 只授權整理流程 Apache2.0，原資料回溯原作者授權；filename 內嵌 train index 與 first-anomaly index。因此未來 selector 只能使用預先清理的 source/run/domain manifest，**不能把 `_1st_` 等 label-derived metadata 當選案／切分依據**。
本輪未打開研究 CSV 的資料／label values，也未打開 per-record GT 表；tree/README 可能顯示檔名及 schema，不能宣稱整個 benchmark metadata 都從未曝露。

| 可追溯候選 | source/license 與 GT 粒度 | fit/dev/calibration/test 與模式限制 |
|---|---|---|
| **Facility：Exathlon 原始 run → TSB 衍生序列** | [原 README](https://github.com/exathlonbenchmark/exathlon/blob/4101f6087f902fa150e392b65c957976faa84e40/README.md#L56-L58) 明載資料 CC BY-NC-SA4.0，與 code Apache2.0 不同；[官方 dataset schema](https://github.com/exathlonbenchmark/exathlon/wiki/Dataset) 有 root_cause_start/end、best-effort extended_effect_end，真實 Spark 執行中注入故障。這是實體系統 trace，不是自然故障發生率樣本 | 原 release 分 undisturbed／disturbed runs，可規劃 fit、獨立正常 calibration、dev、test 的整 run 分組；本輪未核對 TSB→原 trace mapping，也未選任何 test run。app/input-rate metadata 可提供 workload strata，**不是完整健康 mode GT**。best-effort effect end 與根因區間不得混評 |
| **Sensor：SMAP／MSL 原始 release → TSB 衍生通道** | [Telemanom README](https://github.com/khundman/telemanom/blob/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/README.md) 說明匿名 telemetry、train/test 與異常區間 schema、匿名 commands；pre-scaled 使用 test min/max，不能假稱 fit-only preprocessing。[LICENSE.txt](https://github.com/khundman/telemanom/blob/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/LICENSE.txt) 為 Caltech 條款，與 README Apache 敘述／TSB license概括不完全一致；資料 release 適用條款仍須封存確認 | 按 spacecraft/subsystem/channel provenance 分組；不同通道可能共享事件，不能當獨立任務。已有 train/test 不自動提供獨立正常 calibration；匿名時間／commands 不足以證明 mode transition。此前專案涉及 NASA benchmark，fresh-confirm 身分 **UNKNOWN，預設只可 historical/dev** |

Exathlon 優先於 Sensor 候選進一步查 mapping，因事件因果／影響語意較明確；但此輪未批准任何可用的 fresh test manifest。TSB 的 tuning/eval lists 是 benchmark 既有分組，不能取代 source/run 去重與本研究 fit/dev/calibration/test 契約。
對每個原始事件須封存 source ID、run ID、時間範圍、衍生通道與 transformation、license/release hash、曝露用途。未來用 raw-support hash／時間 overlap 查精確重複，近重複先以原始 provenance 合併；分割後再開窗，gap 至少覆蓋所有 context/patch support，禁止相鄰跨 split windows。
「無 label」不視為已確認 normal；即使 undisturbed 設計也須列排除規則／人工健康證明的缺口。無 mode GT 就只報 workload/資料 domain strata，不宣稱跨 mode 可靠性改善。上述去重、coverage、授權與曝露審計均未做資料掃描，狀態 **NOT_VERIFIED**。

## 公平 baseline、成本及最小消融

三方法的比較用來選題，**不要求彼此同 encoder**；任何改良的歸因比較則必須在該方法內固定 input、split、normalization、encoder、training steps／seed、score support、evaluator。零樣本 transductive HYDRA／TimeRCD 不得偷切成 normal-only reference 再把資訊差算成模組收益。

| 候選模組 | 必留原法 O／最簡修正 P／最近先例 | 最少歸因消融、成本與停止條件 |
|---|---|---|
| PaAno sampling | O = 原 shifted-positive negative pool；P = anchor-pool fidelity control；semantic pair rule 必對 PCRTA／CARLA 式 selection，不能只勝 random | 一次只改 candidate pool；其餘 loss、pretext、coreset floor 全固定。若排除 pairs 使有效訓練量改變，同時配 matched pair-count control。shift-invariant fixture 已足以反駁必然收益；若效果等於 P 或只修 bank比例則停止方法 claim |
| TimeRCD context origin | O = non-overlap5000；P = 固定 half-stride＋uniform overlap average；若提 center-weighting，必對 uniform與同窗口工作量／batch設定的 offset control，不只對 O | 同 weights、整序列 normalization、context長度、末端 padding/mask、token-to-point support；只改 context admission/aggregation之一。half-stride 的 context-window 工作量約加倍，實際批次呼叫／成本須量測，不能稱免費 gain；phase本已穩定或普通 P覆蓋效果即 STOP |
| HYDRA level calibration／ANN | O = pin-backend z-max；P = exact NN或固定較高ef（只作 topology診斷）；聚合 baseline保留 HYDRA-SL／HYDRA-OE，再含普通 robust/rank normalization | topology與aggregation分兩個互斥對照，不能同改。K／window／tie與backend不變的 aggregation才可歸因。只換 max權重／median-MAD、只消除後端fallback，或作者對照已覆蓋，即工程／baseline，停止方法 claim |

**成本帳（本輪全部 wall time／峰值為 NOT_MEASURED）：** PaAno 每序列需 training，batch pair similarity 約 O(B²×projection_dim)，matching約 O(N_query K_bank×64)，建庫還有 KMeans／距離矩陣成本；不能只報 CNN 小就稱總成本低。TimeRCD 原 context-window 數約 ceil(T/5000)，half-stride 的窗口工作量約翻倍；實際 model forward 依 DataLoader batch 打包，原呼叫數約 ceil(ceil(T/5000)/batch_size)，不能將窗口數當 forward 次數或保證時間翻倍。445MB是發布檔案大小，不是實際 RAM/VRAM。HYDRA不需GPU／weights，但 flatten windows 至少 O(NwC)，每層建索引與對全窗口matching；exact NN可能二次成本，ANN速度取決後端／維度／ef，不把paper speedup套成本機保證。

每個未來 arm 分列 training/index-build／inference／matching／calibration wall、CPU/GPU hours、peak RSS/VRAM、持久bytes、batch/context數、threads與cold/warm狀態。成本 frontier 是同資訊可見性下的品質—成本配對，不能把更長context／更多training量藏在模型名稱後。

**評估契約：** point AP僅於完整有效GT區域計算；event AP須先封存 event proposal／matching／一對一規則，沒有可靠ranking就不硬報event AP。主要 thresholded metric為獨立正常calibration凍結的每小時告警預算下 event recall與FP/h，同報 point FPR；原始GT粒度無法支持者標 unavailable。可補 VUS-PR、事件長度／domain分層，禁止 PA-F1、test-selected F1max與事後調alpha作成功條件。事件長度 bins 用 fit/dev 的物理時長規則事前凍結；匿名 Sensor沒真實時基就只用samples並揭露。
延遲從可取得完整 score support 時起算；offline全序列方法含look-ahead，不能宣稱 online detection delay。統計按原始run／事件來源配對，非stride窗口獨立樣本；所有 seeds／losses均保留，不以平均掩蓋某domain失敗。

## 報酬／風險拆開排序

這是 qualitative audit priority，非未跑實驗的效能排行榜。「高」可實現性只指source入口可理解，非品質高。

| 候選 | 方法增量 | 實現／復現 | GT可識別性 | 計算成本風險 | 實質收益證據 | 本輪順位 |
|---|---|---|---|---|---|---|
| PaAno sampling契約 | fidelity修正，非新機制；robust選樣撞先例 | 中高；需先確認作者negative-pool語意 | 需健康train／獨立calibration，未通過 | 每序列重訓；bounded小實驗可封頂但未測 | UNKNOWN，source差異可定位 | **首選釐清**，非題目GO |
| HYDRA ANN／aggregation | ef/normalization已有簡單control，作者已有強消融 | 中高；package入口可讀，舊wrapper／backend需隔離 | Exathlon事件具路徑，mapping未驗證 | 無重訓但NN／hierarchy可能吃CPU/RAM | 作者反證較強，本輪無新收益 | **備選釐清**，不另開線 |
| TimeRCD context | plain overlap為普通baseline，未提出獨特比較機制 | weights metadata公開；需凍結branch/checkpoint parity | 公開事件可用性有路徑，mode／freshness未知 | 445MBcheckpoint＋多context forwards；未測 | 只有seam假說 | 第三；不以換context取代新機制 |

## 唯一下一步提案：PaAno sampling 契約的最低成本否證

**不執行，需 owner 另一筆授權。** 若要繼續，先只釐清 PaAno O/P 的採樣契約，而不是訓練三種方法。

1. 封存作者對 minibatch／shifted-positive negative pool 的解釋；若作者確認原碼即原意，paper-fidelity「修正」理由消失。不聯絡作者、不修改官方issue，除非另獲授權。
2. 在任何模型／真資料工作之前，僅以預設固定的無標籤向量，計算 O/P farthest-index一致率、triplet active-set與loss差，包含shift-invariant（應完全等同）及受限perturbation兩種fixture。固定margin／temperature，不fit encoder、不使用test labels。這只測差異是否可識別，不證品質／新穎。
3. **僅在另有具體未被先例涵蓋的保留規則後**，才另審一個封頂real-data pilot：資料需要一個已確認mapping/license的Exathlon source-run組、獨立健康fit/calibration與held-out事件run；O、P、該規則加matched-count control，共用一套CNN/訓練預算與預設seeds。由owner事前決定總CPU/GPU時數／記憶體上限；未給cap不能開始，更不從本文件取得這項授權。

**事前 STOP：** O/P向量差可忽略、差異只在原意修正、方法等價普通 robust-selection、只在曝露test調參後有效、無健康calibration／有效事件GT／獨立split、超出既定成本cap，一律停止。**允許重新送審的GO**僅指取得明確新單模組規則、同資訊baseline不能包含它、健康資料與provenance gate可核實；不是「純向量非零差」或「code可以跑」就GO。未來品質bar須在開test前鎖定，例如跨預定source/run的配對AP與budgeted-recall非劣／改善門檻；本輪不杜撰可接受的效應量或成本。

若owner只接受直接方法題目、不想投入parity釐清成本，建議維持本次STOP；沒有以另一套大型架構補救，也不改寫已封存的三條研究線。

## 驗證與存取紀錄

- root及三位研究者只讀方法論文、README/license、官方source／repository tree、資料schema與weights metadata；沒有資料掃描、test-label values讀取、模型forward、training/fit、GPU、VLM或benchmark。**兩位研究者最初shallow clone連帶下載少量repo內建sample CSV／file lists，未打開或處理；因此不能聲稱零資料檔案傳輸。** TimeRCD用filtered sparse checkout，未取data／weights blobs。沒有下載完整研究資料或任何權重。
- root對關鍵raw commit source重新算SHA-256；Windows checkout CRLF會使工作樹hash不同，下列以公開commit的raw bytes為準，不把CRLF差異當source變更。

```text
PaAno train.py                 bee3139ac9f65da05772ce86996c8e4e69ccf36ecac490cc4a87723ce38d3a79
PaAno utils/utils.py           5d2b3ee824137781140bbc8362fe5353dce37812f4fb127c64e84929091353bc
PaAno main.py                  b123c56351a6589a90fc511f554b48b17d3a3f786a78503c6defa1a77cbcb5ca
PaAno utils/evaluation.py      2729f105d1c292a19773025d6d60a5eec5ec7939e5ed2ed933e6ed1bdfb62956
TimeRCD time_rcd/_inference.py 145b4245a16c0e98ec6955ae664d7a98b1c2148b71d9c5ac80bcfc42ee164d81
TimeRCD time_rcd/detector.py   15797e75c755f5592064d8f77ebefd76e038067e9081cfb46078781925c63b8c
TimeRCD integration models/TimeRCD.py a5a2bbd7790c346157a427dc836454a47568c10baaa1feb5d2cc4ffcfbc1f627
HYDRA HYDRA_approx.py          392da8c120dd3b87430ac55567ca72b6b03b24e0fe431978cc12099ee118a139
HYDRA HYDRA_loader.py          c07e2607bbd9d9197bf2b961c42c82f01616e06b99bf6051771ba25d75358825
TSB-AD Datasets/README.md      ccd718505d33de6e0aa222282b0c9bc4a583a51da02ff23321ffa000554148c2
```

提交前只執行文件內純代數程式、UTF-8／單檔diff／`git diff --check`與獨立覆核；source可讀、checkpoint metadata可見與本地runtime可重現是三個不同狀態。Draft PR／完成本Issue均不授權模型執行，亦不宣告新穎性成立。
