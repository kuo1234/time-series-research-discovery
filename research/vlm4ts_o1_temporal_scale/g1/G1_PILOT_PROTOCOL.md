# G1 座標 parity 預檢結果與 A/B pilot 設計（未授權執行）

**狀態：v2 `G1_PILOT_SEALED_AWAITING_OWNER`（2026-10-24）。** Reviewer 判 `G1P_DESIGN_CONDITIONAL_PASS`（6383877073），v2 處理其中的 P0 與 P1（見 §4），並把執行腳本一併封存。A 的 parity 維持 `ARM_PARITY_FAIL`，所有正式比較都附上全長指標，以及同一組 mask 下的敏感度結果。

v1 狀態：`G1_PILOT_DESIGN_SEALED_NOT_AUTHORIZED`。 本檔回應 #20 Reviewer 對 Phase R 的驗收留言（6383609886），只做兩件事：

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
| G1-B（28 點，全寬拉伸） | 8.87 vs 8.57 | 0.53 點 | 282/282 | **`ARM_PARITY_PASS`**（只代表抽樣探針與合成座標分數通過，**不代表**所有時間點都精確對齊，也不是 CLIP 的實際分數） |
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
- ~~**`G1P_FUTILITY_STOP`**：20 條的 macro ΔM1(B−A) ≤ 0（點估計）。此時不申請完整 G1，O1 的「固定改窗」路線在 pilot 停止，結果照實保留為負面結果。~~ → 見 §4 v2 的範圍更正。
- **`G1P_PROCEED_REQUEST`**：macro ΔM1(B−A) > 0。owner 可以另外申請完整 G1：
  - ~~評估集合 = A3 全部 100 條 + Art + AdEx，**含這 20 條 pilot 序列**，集合事先固定，不得依 pilot 結果挑選；~~ → 見 §4 P0：確認集改為**其餘 80 條**；
  - 只跑 A、B 兩臂，A 重用 Phase R 的分數；
  - B 約需 56,500 次新增編碼；
  - 統計照 G1_CONTROLLED_MATRIX.md §4–5：序列層級 paired bootstrap 2,000 次，seed 20261024。

## 3. 判定名稱更正

原本的 `G1_THRESHOLD_ONLY`（F1 提升但 ΔM1 的 CI 包含 0）**更名為 `G1_RANKING_INCONCLUSIVE`**。這個情況只能說明「目前沒有足夠證據顯示分數排序有改善」，不能斷言收益來自閾值；若要做這樣的因果結論，需要另外設計等效檢定或控制實驗。

## 4. v2 修訂（回應 Reviewer 6383877073，只改協定，parity 不重跑）

### P0：pilot 與確認集分開

- 繼續做完整 G1 與否，是看這 20 條 pilot 的結果決定的。所以這 20 條**只作可行性與篩選**，不再列入正式確認。
- **正式 G1 的確認主分析集合，預先固定為其餘 80 條 A3**：TS 1, 3, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 32, 33, 34, 35, 36, 37, 38, 40, 41, 43, 44, 45, 46, 48, 49, 51, 52, 54, 55, 56, 57, 58, 60, 62, 64, 65, 67, 68, 69, 70, 72, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100。
  - 判定沿用 [G1_CONTROLLED_MATRIX.md](../G1_CONTROLLED_MATRIX.md) §5：ΔM1(B−A) macro ≥ 0.05，且序列層級 paired bootstrap 的 95% CI 下界 > 0（2,000 次，seed 20261024）。
  - 其餘判定名稱不變（含 `G1_RANKING_INCONCLUSIVE`）。
- 另外三種結果只作描述，並且**明確標為「含 pilot 的 exploratory pooled 結果」**：A3 全 100 條、NAB Art 與 AdEx 的 guardrail，以及 event-weighted 指標。這些結果不進確認判定。
- 確認集的成本：B 為 80 × 237 × 2 = 37,920 次編碼，A 重用 Phase R 的分數。Art／AdEx 的描述性 B 臂約 9,100 次，是否執行在申請時另列。
- **`G1P_FUTILITY_STOP` 的範圍更正**：它只代表「不值得再花 GPU 測固定 w=28」。它**不能**當作 O1 的 label-free adaptive 尺度選擇機制（G2 的 (a)/(b)）的否證。

### P1：B 的評估入口與共同 mask

- 臂 B 在 **preprocess 與 evaluation 兩個 CLI 都明確傳入 `--window_size 28 --window_step_ratio 4`**；evaluation 的預設值是 240，不能依賴。
  - vision_inference 與子程序只傳 `--window_step_ratio 4`：stitch 的步長由影像寬度與這個 ratio 決定，與窗長無關。
  - 臂 A 的決定性重跑也明確傳入 `--window_size 240`。
- **共同 mask**：只由序列長度 T 決定，與標籤無關，兩臂完全相同。每條序列保留 t < min(covA − 2, covB)，其中 covA = 240 + ⌊(T−240)/60⌋·60，covB = 28 + ⌊(T−28)/7⌋·7。
  - 也就是排除 A 的邊界索引 covA−2 之後，以及兩臂所有外插尾段。
  - A3 的 T = 1680，所以每條序列保留 1,678 點。
  - 主指標仍用全長；敏感度版本（M1mask、M2mask）並列報告；不得依結果或標籤位置調整 mask。
- 臂 A 的決定性檢查（TS2、TS4）與失敗時 20 條全部重跑的邏輯不變。

### 封存的執行腳本

- [run_g1_pilot.sh](run_g1_pilot.sh)：
  1. 為兩臂各建一個 `0be0fc5` checkout，套上同樣的 B1/B2/B6 修補；
  2. 輸入資料以 `diff -rq` 確認與 Phase R 完全相同；
  3. 兩臂各跑一次 Phase R preflight；
  4. B 前處理後先做預算防護：B 的編碼數加 100 必須 ≤ 10,000，為 A 的 fallback 預留 1,000；
  5. 依序執行 B 推論與評估 → A 決定性檢查 → 需要時 fallback → 計算指標。
- [g1_pilot_metrics.py](g1_pilot_metrics.py)：M1、M2、M1mask、M2mask、M4（repo 計數與 Orion unweighted）、M5，以及描述量與 pilot 判定。B 的 pooled 計數必須等於上游 global JSON，否則判 `G1P_TECH_FAIL`。
  - 封存前已在本機用合成資料做過煙霧測試，只檢查流程能否跑通，沒有用任何真實資料或模型。
- 上限：≤ 11,000 次編碼、≤ 1 小時、0 VLM、0 訓練，執行 backend 為 kuo GB10。
