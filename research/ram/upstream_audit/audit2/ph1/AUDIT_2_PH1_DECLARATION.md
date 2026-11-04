# AUDIT-2 PH1 — 事後（post-hoc）序列內 AUROC 分析：預先宣告

> **事後、探索性。** 在已看到 AUDIT-2 L1 結果之後寫成，並在執行**之前**提交。依 owner 確認的開放探索授權執行。`A3_READ`。

## 為什麼要做

AUDIT-2 L1（封存程式 2c1da66，L0 manifest sha `65f074da…7568`）的判定是 `F_PIPELINE_SUSPECT`：
- CLIP 的 null AUROC 平均 0.6155，PIX 0.5027；
- 觀測值 CLIP 0.934、PIX 0.617。

依封存規則，**F 的主要結論不成立**，這一點不變。

**假說：** 合併 AUROC 混入了序列之間的差異。每條序列的正例比例（0.023～0.41）隨事件數變動，而 CLIP token 帶有整窗 context，可能辨認出「事件多的序列類型」。觀測 OOF 分數的序列平均與正例比例的 Spearman 相關：CLIP 0.75、PIX 0.30。在 null 中，正例數同樣與事件數成比例，所以 CLIP 的 null 偏高。

## 方法（與封存 L1 相同，只多一個統計量）

- 載入、標籤、A1～A3、null 重新放置、CV、seed 全部與封存 L1 相同。
- 每個 replicate 額外計算**序列內 AUROC**：每條序列各自算 AUROC，再對同時有正負例的序列取平均。這完全排除序列之間的差異。
- 觀測值的 CI：對序列重抽樣（`default_rng(20261104)`，10,000 次），95% percentile。

## 事前判定

- **校準條件：** 兩臂序列內 null 平均都在 0.50 ± 0.02，且有效 null ≥ 95。不成立 → `PH1_PIPELINE_SUSPECT`，不作結論。
- **校準成立時：**

| 標籤 | 條件 |
|---|---|
| `PH1_CLIP_MORE_DECODABLE` | Δ 的 CI 下界 > 0 |
| `PH1_PIX_MORE_DECODABLE` | Δ 的 CI 上界 < 0 |
| `PH1_EQUIVALENT_WITHIN_0.02` | Δ 的 CI ⊂ (−0.02, 0.02) |
| `PH1_NOT_DISTINGUISHABLE` | 其他 |

## 限制

- PH1 是看過結果後才設計的分析，**不能取代** F 的封存判定（`F_PIPELINE_SUSPECT`）。只能作為假說證據。
- 已看過的觀測值：序列內 CLIP 0.935、PIX 0.623（從已存 OOF 分數算出）。真正新的資訊是 null 在序列內是否回到 0.5。
- 即使校準成立，結論也只是「A0 token 在同一序列內對事件 stroke patch 的線性可解碼性高於配對像素」。不涉及 encoder 因果，也不代表無監督偵測效果。
