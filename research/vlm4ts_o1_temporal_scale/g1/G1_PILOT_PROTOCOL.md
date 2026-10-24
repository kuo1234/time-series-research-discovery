# G1 座標 parity 預檢結果與 A/B pilot 設計（未授權執行）

**狀態：`G1_PILOT_DESIGN_SEALED_NOT_AUTHORIZED`。** 本檔回應 #20 Reviewer 對 Phase R 的驗收留言（6383609886），只做兩件事：

1. 回報無 forward 的座標 parity 預檢結果；
2. 封存 pilot 的取樣、指標、成本與 STOP 規則。

這份文件**不授權**任何 CLIP forward、GPU、下載或訓練，要等 owner 另行授權。pilot 的執行腳本會在授權後、執行前另外封存，而且不得更動本檔任何設計欄位。

## 1. 座標 parity 預檢（已完成，純 CPU，無 CLIP）

- **腳本**：[g1_mapping_parity.py](g1_mapping_parity.py)。判定規則寫在 docstring 裡，跑之前就已固定。
- **環境**：kuo 上與 Phase R 相同的 venv，`CUDA_VISIBLE_DEVICES=""`。
- **使用的上游函式**：`0be0fc5` 的 `draw_image`、`stitch_anomaly_maps`、`align_anomaly_vector`，原樣使用。
- **測試對象**：三個資料集全部 5 種實際序列長度（1538、1624、1643、1680、4032）。
- **結果檔**：[CSV](results_parity/g1_mapping_parity.csv)、[JSON](results_parity/g1_mapping_parity.json)。

| 臂 | 繪圖幾何（窗內 px/點 vs 窗間 px/點） | 斜坡最大誤差（覆蓋範圍內） | 脈衝 ±1 點內 | 判定（預先登記的規則） |
|---|---|---:|---:|---|
| G1-A（240 點） | 1.0045 vs 1.0 | 1.00 點 | 272/277 | **`ARM_PARITY_FAIL`** |
| G1-B（28 點，全寬拉伸） | 8.87 vs 8.57 | 0.53 點 | 282/282 | **`ARM_PARITY_PASS`** |
| G1-C（28 點畫在左側 28 px） | — | 可達整條序列長度 | — | `DIAGNOSTIC_ONLY` |

### G1-A 為什麼失敗

- 失敗的 5 個探針每種長度各 1 個，而且全部位在 t\* = covered − 2。
- 原因：240 點畫進 240 px 時，邊界幾何不均勻。點 0 與點 1 都落在第 1 欄，最後幾點被壓縮（237.5、238.5、239.0）。結果 covered − 2 這個時間點在最後一窗裡**沒有任何像素欄對應**，它的分數只能由相鄰欄位內插而來，脈衝因此消失。
- 這是 **Phase R 基準設定（`0be0fc5` 論文設定）本身的性質**，不是 G1 引入的。照規則記為 FAIL，不事後放寬門檻。
- 實際影響（只算計數）：三個資料集共 4,156 個標籤點，落在 A 的 [covered − 2, covered) 與外插尾段的是 **0** 個；B 的尾段也是 0 個。
- 因此下面的 M1 預先登記一個**敏感度版本**：把這些索引排除後重算，與主值並列報告。**A 的 FAIL 是否構成阻擋，由 Reviewer 判定。**

### 外插尾段

- A 的覆蓋長度不一定等於 T，尾段靠線性外插：AdEx T=1538 時 38 點、T=1643 時 23 點，Art T=4032 時 12 點。
- B 的尾段 ≤ 5 點。

### G1-C 診斷（證實 Reviewer 的判斷）

- 對齊後的索引中有 99.7–99.9% 的來源混入留白欄，平均有 88% 的來源是留白。
- **G1-C 改列 `EXPLORATORY_NOT_SCHEDULED`**：不進 pilot，也不進主要 G1。若要恢復，必須先有 mask-aware 的「有效欄位 → 時間索引」映射，並通過同一套 parity 測試。

## 2. A/B pilot（只含 A3，只做技術與效應的初探）

| 項目 | 封存值 |
|---|---|
| 序列 | `numpy.random.default_rng(20261024).choice(100, 20, replace=False) + 1`，排序後為 A3Benchmark-TS **2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89**。抽樣早於任何 G1 結果，不得替換。 |
| 臂 A | 重用 Phase R 的私有分數（同一個 commit、同一個環境、同一個 backend），不重新編碼 |
| 臂 A 決定性檢查 | 重跑 TS2、TS4 兩條（100 次編碼）。條件：max\|Δscore\| ≤ 1e-4，且三個 α 的 TP/FP/FN 完全相同。不通過時，A 改為 20 條全部重跑（+1,000 次編碼，仍在上限內）。 |
| 臂 B | window 28、stride 7、全寬拉伸。其他全部沿用 Phase R 封存設定，包括 B1/B2/B6 修補與 B3 啟動目錄。另開一個 checkout 與 results 根目錄，用上游的 `--window_size 28` 與 `--file_list` 執行，不改任何程式碼。 |
| 編碼數 | B：20 × 237 窗 × 2 pass = 9,480；決定性檢查 100；**合計 9,580。上限 11,000，牆鐘上限 1 小時**（以 Phase R 的速度估計約 21 分鐘）。 |
| 指標 | 同 [G1_CONTROLLED_MATRIX.md](../G1_CONTROLLED_MATRIX.md) §3：M1 point AUPRC（s_raw，逐序列計算後取 macro）、M2（s_ewma）、M4 每個 α 的 pooled F1（repo 計數與 Orion unweighted 都報）、M5 F1-max。M1、M2 另報上述排除 A 邊界與尾段索引的敏感度版本。 |
| 描述量 | 逐序列 ΔM1(B−A)；窗口數；每窗事件數分布；每個真實事件被幾段偵測覆蓋；raw 與 EWMA 分數的分布。 |

### Pilot 判定（預先固定；**pilot 不作任何 G1 統計結論**）

- **`G1P_TECH_FAIL`**：任何一條序列缺分數；決定性檢查失敗且 20 條全部重跑後仍失敗；超出編碼或牆鐘上限；或需要本檔以外的程式修改。
- **`G1P_FUTILITY_STOP`**：20 條的 macro ΔM1(B−A) ≤ 0（點估計）。此時不申請完整 G1，O1 的「固定改窗」路線在 pilot 停止，結果照實保留為負面結果。
- **`G1P_PROCEED_REQUEST`**：macro ΔM1(B−A) > 0。owner 可以另外申請完整 G1：
  - 評估集合 = A3 全部 100 條 + Art + AdEx，**含這 20 條 pilot 序列**，集合事先固定，不得依 pilot 結果挑選；
  - 只跑 A、B 兩臂，A 重用 Phase R 的分數；
  - B 約需 56,500 次新增編碼；
  - 統計照 G1_CONTROLLED_MATRIX.md §4–5：序列層級 paired bootstrap 2,000 次，seed 20261024。

## 3. 判定名稱更正

原本的 `G1_THRESHOLD_ONLY`（F1 提升但 ΔM1 的 CI 包含 0）**更名為 `G1_RANKING_INCONCLUSIVE`**。這個情況只能說明「目前沒有足夠證據顯示分數排序有改善」，不能斷言收益來自閾值；若要做這樣的因果結論，需要另外設計等效檢定或控制實驗。
