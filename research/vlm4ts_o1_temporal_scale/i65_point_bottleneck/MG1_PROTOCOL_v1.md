# M-G1 協定 v1：已封存 M-G0 分數向量的標籤評估（EXPLORATORY / LABEL_REUSED）

> **狀態：** 協定與 evaluator 在讀任何 GT、算任何指標**之前**封存（`mg1_eval/SHA256SUMS_SEAL`）。
> **授權：** Reviewer 第六輪（6705274437）支持起草與封存，但**沒有授權讀標籤或執行**。**執行需要 owner 明確授權。**
> **依據：** Reviewer 第六輪的 (a) (b) (c) 三項裁決，以及 `I65_NEXT_DIRECTION_REVIEW.md` §6.2 的 M-G1 草稿（gate 數值照抄）。

## 1. 範圍：0 encode、0 metric fit、0 改 scorer

- **輸入：** 只用 M-G0 已封存的 stitched 分數向量，位於 kuo `$RUN/mg0_20261107/vectors/`，共 145 檔，6 臂：cos、C、Wcos、WxΣ、Wxμσ、WcosR64。執行前逐檔用 `mg0_vectors_manifest.json` 核對 SHA，任一不符即 `TECH_STOP`。
- **評估函式：** 直接 import 已封存的 MM-D `mmd_metrics.one`，**不修改**（sha `eeac8b6f…058a`，與 `mm/mmd/SHA256SUMS` 相同）。它計算：
  - VUS-PR：TSB-AD `generate_curve(lab, s, win, 'opt', 250)[7]`，win = `find_length_rank(value, rank=1)`；
  - M1：point AP；
  - M2：causal EWMA 後的 AP；
  - Orion 計數（描述）。

  對齊方式是 `align_anomaly_vector`（W240/S60），標籤由 `g1_pilot_metrics.labels` 讀取。函式也會一併載入 E-CONFIRM 已存的 DIFF、MP、SubPCA、POLY、CHRONOS 基線。
- **M0：** 直接使用已提交的 MM-D 逐序列值，不重算。

## 2. 主要估計量與判定（照抄 §6.2；不因看過 M-G0 排序而修改）

- **主要估計量：** Δ = mean VUS-PR(Wcos) − mean VUS-PR(cos)。
- **母體：** NAB 中有標籤的 **44 條**（NABDEV 11 ＋ NABU 33）。依勘誤 1 §E4：沒有事件的 `ec2_cpu_utilization_c6585a` VUS 無定義，與 MM-D 一致排除。
- **不確定性：** fixed-stratum series bootstrap。在 NABDEV、NABU 內各自重抽，維持 11/33 的組成；B = 10,000，seed 20261107，取 95% 百分位 CI。
- **權重：** 以序列等權，不重新加權，不剔除病例。

| 標籤 | 條件 |
|---|---|
| `MG_METRIC_GAIN_EXPLORATORY` | Δ ≥ +0.02 且 CI 下界 > 0 |
| `MG_SMALL_GAIN` | CI 下界 > 0 且 Δ < +0.02 |
| `MG_HARM` | CI 上界 < 0 |
| `MG_NO_MATERIAL_EFFECT_FOR_THIS_METRIC` | CI ⊂ (−0.01, +0.01)；只限受測的 LW 全維白化 |
| `MG_INCONCLUSIVE` | 其他 |

## 3. 必要對照與描述（都不是 gate）

- **(c) C 為必要對照。** 完整報告 C − cos 與 Wcos − C 的逐序列配對差及 CI。歸因限定詞：
  - Wcos − C 的 CI 下界 > 0 → `WHITENING_INCREMENT_OVER_CENTERING_SUPPORTED`；
  - CI 上界 < 0 → `WHITENING_WORSE_THAN_CENTERING`；
  - 其他 → `NOT_ATTRIBUTABLE_TO_WHITENING_BEYOND_CENTERING`。

  若 Wcos − cos 有改善，但限定詞不是 `…SUPPORTED`，**不得**聲稱改善來自協方差白化。
- **(b) WcosR64 只作事後描述。** 一次計算即報告，不參與 gate，不選 rank，不作確認證據。
- **其他對照：** WxΣ − cos、Wxμσ − cos、Wcos − WxΣ（§6.2 機制 (b)），以及 cos／Wcos 對 M0、DIFF、MP、CHRONOS 的差。
- **分層：** NABDEV、NABU、A3 各自報告，含 gain／harm／tie 計數。A3 是次要探索，不挽救也不否決 NAB。
- **其他指標：** M1、M2 以同樣的對照報告。
- **機制描述（不作推論）：**
  - Spearman(Δ_series, 事件數)，NAB；
  - 依 M-G0 尾端觸發（6 條）與非尾端（38 條）分組的平均 Δ。**這是依無標籤分數選出的描述子群，不是評估母體**，n = 6 不作任何檢定。
- **原 §6.2 機制 (d)（M0-W）不做：** M-G0 沒有 M0-W 向量，要做就必須重跑 scorer。
- **污染反事實（v1 §5.3）不做：** 只能報告相關。

## 4. TECH_STOP（任一成立即停止；不換資料、不換閾值、不換 family）

- 向量 SHA 不符，或檔數 ≠ 145；
- 有標籤的序列數 ≠ {NABDEV 11, NABU 33, A3 100}；
- 六臂中任何 VUS／M1／M2 非有限；
- **parity 失敗：** cos 的 VUS／M1／M2 必須重現已提交的 MM-D `AP_k3_ovl` 逐序列值（`mmd_per_series_arm.csv`，144 條），最大差 ≤ 1e-6。五個基線的 parity 一併報告。
- claim file `$RUN/mg1.claim` 已存在（一次性執行）。

## 5. 解讀上限

- 即使得到 `MG_METRIC_GAIN_EXPLORATORY`，也只是**已讀資料上的探索結果**。它不代表 LW-Wcos 是新演算法，也不代表污染機制。
- 若要確認，還需要：
  - C 對照支持白化的增量；
  - 其他 family 或正規化的交互作用；
  - 受控的 transductive 污染反事實；
  - owner 指定的**未讀**獨立資料（M-G2，目前 `CONFIRM_BLOCKED`）。

## 6. 執行（需 owner 授權）

在 kuo 上執行：

```
python mg1_eval.py $RUN <out> mmd_metrics.py mmd_per_series_arm.csv mg0_vectors_manifest.json mg0_per_series.csv
```

- 預估 CPU 時間為分鐘級。
- 輸出檔：`mg1_gate.json`、`mg1_contrasts.json`、`mg1_parity.json`、`mg1_per_series_arm.csv`、`mg1_per_series_main.csv`。
- evaluator 的 `--selftest` 只用合成數字，已在封存前通過。
