## PR #104 增量審查｜`f9b3bf6` → `1fbf6f0`（2026-12-13）

**建議讓 S7 繼續，保留方向 A 的原池與多尺度版本作參照，暫緩擴池。** 有兩處可先處理的規格落差。研究上最重要的新發現是，光靠資料來源或序列長度選專家，就能在這批 DEV 上得到可觀的 VUS-PR 增量。P4 的關鍵問題是逐欄選擇能否超過整條序列選一次。

本次讀到 [P4 實作報告](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/S7_P4_IMPLEMENTATION_REPORT.md)及 [S10 G0-a 前測](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage10/agents/S10_G0A/S10_G0A_REPORT.md)。用提交的逐列成績、選窗清單與事件結果離線重算，未登入訓練主機、改動排程、重跑正式訓練或讀取 EDB。以下新比較是看過 DEV 後的探索，不能取代已登記的判定。

### 一、先處理兩處規格落差

**1．P4 的 INCART 資格還無法判定。** [EDB-A8](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/PREREG_S7_EDB.md#L407-L417) 的 (d) 指到第 3 點，該處寫了要補跑和無法計算時如何處理，未指定 P4 對照和門檻。[實作清單第 6 項](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/S7_P4_IMPLEMENTATION_REPORT.md#L50-L55) 也記錄了這個缺口。建議沿用 P3 的比較邏輯，在讀取這次 INCART 轉移成績前寫明「同一批合格記錄、病人內平均後病人等權，P4-ROUTE − P2 的 VUS-PR 點估計 ≥ −.020」。兩邊都用全池最終三種子，另報 P4 − B0 的絕對退化風險。這是建議值，現行 `NOT_MET_UNAVAILABLE` 應保留到定義和結果都齊備。它影響 EDB 資格，不妨礙 DEV 訓練。

**2．P2／P3 的無人值守路徑略過數值重試，P4 有做。** [P2 §3](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P2.md#L30) 和 [P3 訓練預算](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P3.md#L17) 要求數值失敗時同種子再跑一次。[P2 啟動器](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/run_p2_unattended.py#L203-L215) 注入的 callback 直接呼叫 `_train_predict_seed_once`，繞過 [重試包裝](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_model.py#L634-L671)。[P3 啟動器](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P3/run_p3_unattended.py#L164-L175) 使用 `isolated=True`，經 [分派](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P3/p3_pipeline.py#L378-L388) 進入 [隔離子程序](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P3/p3_isolated.py#L82-L112)，同樣只跑一次，成功時固定寫 retry_count=0，子程序失敗時父程序只收到一般 RuntimeError。[P4](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py#L193-L211) 有兩次嘗試。

建議保留資源檢查，僅把子程序明確回報的 FloatingPointError 用相同種子再試一次，另記實際次數。用合成測試覆蓋首次數值失敗後成功、連續兩次失敗、非數值錯誤立即停止。未見實際數值失敗證據，無須因此重跑成功的 fit。若本輪刻意採失敗即停，在結果中揭露與原配方的差異。

### 二、Phase 1 重算與 P4 應比較的簡單選法

[正式結果](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase1_formal/s7_a4_result.json) 的 SHA-256 與 [完成記錄](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase1_formal/formal_run_completion.json) 一致。586 條、286 組，依來源組重算外折組合 − B0 的 VUS-PR **+0.000369**，AP **+0.002015**。同意 `NO_ZERO_SHOT_GAIN`。第 3 折 128 條選 T7，其餘 458 條和全池最終選 B0。[P4 實作](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py#L108-L134) 已正確依折還原 P2 的兩個固定槽。[P4 設計第 7 行](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P4.md#L7) 和 [S7 日誌](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/STAGE7_LOG.md) 的「兩槽都是 B0」只適用於最終模型及其餘四折。[結果索引](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/RESULTS_INDEX.md) 仍列 Phase 1 執行中、EDB-A7，建議同步為已完成與 A8。

**我另做了只選一個整序列專家的對照。** 沿用 [OOF 分折](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase1_formal/s7_a4_oof.csv) 與 [單元件成績](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase1_formal/s7_a4_single_components.csv)，候選為 B0、R1a、R1b-x30、R1b-k3、R2、T7。每折只用另四折的逐序列 VUS-PR 差值學習選擇，測試不使用標籤、事件數、SINGLE／MULTI 或檔名中的異常位置。下表為 VUS-PR 絕對差，非百分點。新區間是固定折外選擇後做組等權配對重抽 10,000 次，seed 104，不包含重選及事後挑設計的不確定性。

| 整序列選擇依據 | 對 B0 全體 [95% CI] | UCR | TSB-SINGLE | TSB-MULTI |
|---|---:|---:|---:|---:|
| 僅依資料庫 UCR2021／TSBADU 分開選 | **+.03635 [.02234, .05182]** | +.07632 | +.01050 | +.03013 |
| UCR2021 與 TSB 中 UCR 家族併為一類，其餘一類 | **+.04012 [.02588, .05589]** | +.07632 | +.04145 | +.03013 |
| 僅輸入長度 T，深度 1 的回歸樹 | +.00915 [−.00597, .02527] | −.02560 | +.02140 | +.00052 |
| 僅輸入長度 T，深度 2 的回歸樹 | **+.02499 [.01180, .04052]** | −.00016 | +.04320 | +.01506 |

- 兩個來源對照在五折都選 UCR 類用 R1b-k3、另一類用 R2。第一列五折各自的組等權增量為 +.00577、+.04002、+.06234、+.05032、+.02544。這是診斷資料集依賴的對照，已使用訓練標籤，不屬於 Phase 1 零樣本結果。不可直接把資料庫名稱當成新設備可用的特徵。
- [資料清單](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage4/data_manifests/dev_series_v1.csv) 顯示 70 條 TSB 的 UCR 家族中，69 條能以原始 SHA 對上入池 UCR2021 記錄。69 對皆同組同折，586 條按原始 SHA 去重剩 502 條，未發現同一原始雜湊跨折。去重後第二列仍約 +.04016。須區分「序列 ID 不同」和「訊號來源不同」。
- 長度樹是六輸出回歸，以每個訓練來源組總權重 1 擬合各專家相對 B0 的增量，推論取預測增量最大的專家。兩種深度結果差異大，需外部驗證。**最有辨識力的下一個對照**是共用 P4 的 APP、六路分數和 50 維序列統計，只讓 gate 每序列輸出一次權重，對照逐欄 gate。保留正式 P4 − P2 主比較。若只勝 P2，就先主張新增專家集合有用，進一步勝過整序列版才有證據支持局部路由。

### 三、方向 A 的主要問題在何時接受交換，以及候選能否滿足等量限制

[A5](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/DIRA_A5_REPORT.md) 的 raw16、rank16、s16、multi 主要數字均能從 [逐序列清單](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/DIRA_A5_REPORT.json) 重現。P5 的 rank16 +1.904 pp、組平均流失 5.33%，raw16 +1.867 pp、5.60%，均高於原設 5% 目標。兩者在 S7 差集皆為 +2.129 pp。**230 條互斥來源中，rank16 對 multi 的 +0.667 pp 全來自 855_OPPORTUNITY 這一條。** 另外 422 條中有 065_UCR 也帶來淨增。這支持保留局部峰候選，但對 multi 的額外收益尚不穩定。

我另外重播了幾種接受規則。其中最簡單的一個是 **raw16 和 rank16 各自嚴格勝出、且選中同一替代窗才換，否則留 H0**。無新閾值、無 VLM。下表為事後探索，422 與 230 已曝光，後者是前者的子集。

| 母體 | 改單 | 新增／流失 | 對 H0 召回，pp [95% CI] | 組平均流失 |
|---|---:|---:|---:|---:|
| P5 511 | 147 | 151／129 | +1.885 [.965, 2.970] | 4.87% |
| S7 差集 422 | 204 | 20／6 | +2.129 [.661, 4.034] | 1.06% |
| 排除共用組 230 | 112 | 11／4 | +1.892 [.328, 4.102] | 1.08% |

P5 相對 rank16 少換 8 條，少得 22 件也少丟 26 件，組平均召回差 −0.019 pp [−.075, .016]。組平均流失 95% 區間為 [3.26%, 6.62%]，事件合計流失 129/2,172 = 5.94%。**只能說組平均點估計低於 5%**，還不能保證風險受控。若要升級，下一批未用來源同時比 H0、multi、rank16、同意才換，另報中心命中。

**A6 有一個可直接量化的限制。** [補候選程式](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/a6.py#L20-L41) 要求新窗與原池所有窗無交集，因此換入時必增加完整 240 點。若移除末位只能釋出 120 或 180 點，這條序列的所有新窗都無法通過[等聯集條件](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/round3.py#L55-L72)。依 [A6 逐列資料](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/DIRA_A6_REPORT.json) 和起點重算：

| 母體 | 補入窗中幾何上可換 | 新進事件中位於可換序列 | rank16 實際選中新進事件 |
|---|---:|---:|---:|
| P5 | 398 / 766 | 333 / 836 | 2 |
| S7 差集 | 1,778 / 4,046 | 7 / 16 | 0 |

因此支持暫停目前的換池法。P5 有 503 件進池時便不可能被選入，剩下可行的 333 件也只取到 2 件。若日後重開，先按末位實際能釋出的點數產生候選，只替換有可行解的 T2，並統計原池會被擠掉的命中。另因 Phase 1 最終等於 B0，[目前 A7](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/round3.py#L127-L142) 對 589 條的重播屬全池整合核對。真正測「換模型還有沒有增益」，可等 P2／P3／P4 的折外分數產出後再用各自 H0、各自候選池比較。

### 四、其餘結果與下一步

- **[W2-R](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage6/agents/S6_W2R/S6_W2R_REPORT.md)** 從已提交的組成績重算 C−B +.007813，C−C-shuffle +.003211，後者區間跨零。固定 B 分母後遮蔽對比反向，維持 `W2R_NOT_SUPPORTED`。ALIGN 在此版只有執行進度。
- **[解析度](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage6/agents/S6_RESOLUTION/RESOLUTION_REPORT.md)** 僅保留 CPU／GPU 兩項容差皆通過的 442 條，R3−R0 仍為 VUS-PR +.01604、AP −.01600。這種分歧不只出現在數值未對齊的序列。應補看事件定位與容差敏感度。[S9 FPS](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage9/agents/S9_FPS_PILOT/S9_FPS_PILOT_REPORT.md) 24 條重算 FP−ZCA-only +.00112、FP−FPRAND +.00109，支持暫不擴大。
- **[S10 G0-a](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage10/agents/S10_G0A/S10_G0A_REPORT.json)** 目前是前測通過，21 組、17 組後段有事件，僅 9 組前段預算至少 2，實際可比較組還要看有效移除。[報告邏輯](https://github.com/kuo1234/time-series-research-discovery/blob/1fbf6f0de133f889b2f2731cc182b4a9c9842bad/research/core_synthesis_2026_12_02/stage10/agents/S10_G0A/run.py#L257-L289) 依全部序列 POSTHOC 相對 TOP 的總命中判定，另計可比組數。建議並列可比較子集的逐組差、最佳刪除相對完全不刪的 B0，以及各選項實際移出的 refs／fit 數。若最佳刪除只比 TOP 少傷、仍未勝過 B0，沒有理由據此增加 VLM 成本。這裡的後段標記只供估上限。

<details>
<summary>重播要點與限制</summary>

分組平均一律先按序列計差、同組平均再組等權。新增 CI 依排序後的組差值做 NumPy default_rng(104) 多項式重抽 10,000 次、取百分位，流失則只重抽有 H0 命中的組。方向 A 的補算不重建原始逐點分數，已核對清單長度、時間聯集和 A5／A6 原池結果。

長度樹可由 `s7_a4_result.json` 的 `outer.oof` 與 `single_component_rows`，按 id 對接 `stage4/data_manifests/dev_series_v1.csv` 的 T 重現。使用 scikit-learn 1.8.0，資料依 outer.oof 原順序，專家欄順序 R1a、R1b-x30、R1b-k3、R2、T7、B0，B0 的目標差為零。每折 train 為其他四折，test 為當折。來源對照在每個訓練子群對各專家取組等權增量最高者。沒有用測試事件數選專家。

```python
# q 為每序列六個專家相對 B0 的 VUS-PR 差值，x 含 fold、group_id、T
from sklearn.tree import DecisionTreeRegressor
import numpy as np
import pandas as pd
delta = pd.Series(index=x.index, dtype=float)
for k in range(1, 6):
    tr = x.fold != k
    w = 1 / x[tr].groupby("group_id").fold.transform("size")
    model = DecisionTreeRegressor(max_depth=2, min_samples_leaf=30, random_state=104)
    model.fit(x.loc[tr, ["T"]], q[tr], sample_weight=w)
    pick = model.predict(x.loc[~tr, ["T"]]).argmax(axis=1)
    delta.loc[~tr] = q[~tr].to_numpy()[np.arange((~tr).sum()), pick]
print(delta.groupby(x.group_id).mean().mean())
```

</details>
