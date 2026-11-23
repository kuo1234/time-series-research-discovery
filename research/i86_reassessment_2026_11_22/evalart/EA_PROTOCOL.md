# EVAL-ART-0 協定：NAB 標註窗慣例與分數時間支持的稽核（Issue #86，事前封存）

- 日期：2026-11-22。性質：**探索性診斷**，只重新評估**既有**分數臂；沒有新表徵、沒有 CLIP 前向、沒有 kNN、沒有訓練、沒有 GPU。
- 資料：已曝光的 E-READ DEV 非 Yahoo 65 條（Q-B／Q-BF 同一批；64 條有標籤）。不讀 HOLD，不讀任何新來源，不讀 NAB 官方 label 檔（中心點由已曝光的窗口邊界推得）。
- 本檔與 `code/` 在計算任何核心標籤（core-label）指標與 MA240 分數之前推送。

## 1. 決策問題

Q-B（PR #83）與 E-READ（PR #77）把 INC 在 NAB／NASA 上的 VUS／AP 優勢解讀為「視覺表徵在長事件上的範圍化價值」。但 NAB 的事件不是長異常：NAB labeler 以真實異常時間戳 a 為中心，建立長度 `int(0.1·T / 異常數)` 的窗口（`front = max(a − w/2, 0)`，`back = min(a + w/2, T−1)`；numenta/NAB `nab/labeler.py`）。在本批 DEV 中，55 個 NAB 事件有 48 個長度與此規則相差 ≤ 2 點（以 Q-B 已提交的逐事件表與 T 計算；其餘來自邊界截斷或相鄰窗合併）。

因此要回答兩件事：
- **A（主要）**：INC 在 NAB 上相對事件偵測型基線的優勢，是否只存在於寬標註窗？把每個窗縮回真實時間戳附近的核心 [a−8, a+8] 後是否仍存在？
- **B（次要）**：「時間支持」本身能否複製 INC 在原始標註下的覆蓋優勢？

## 2. 中心點與乾淨窗口（只用窗口邊界，不看分數）

- 對每個 NAB 窗 [s, e]：L = e−s+1，rule = int(0.1·T / 該序列事件數)。若 |L − rule| ≤ 2 且 s > 0 且 e < T−1，標為 **clean**，中心 a = ⌊(s+e)/2⌋。
- 核心標籤 core = 所有 clean 窗的 [a−8, a+8]。
- 序列層級的核心指標只在「所有窗都 clean」的 NAB 序列上計算（否則非 clean 窗的真實位置未知，不能當作正常點）。
- MSL／SMAP 的標籤是專家標註的異常區段，沒有中心點定義，不參與 A。

## 3. 分數臂（全部既有、已封存）

INC、FP、FIXED（E-READ）；A16_RAW、A60_RAW、A240_RAW、B16_RAW、B60_RAW、B240_RAW、RAW_APk3_ovl（Q-B）；DIFF、CHRONOS、MP、SubPCA、POLY（既有基線）；MIX（Q-BF）。載入方式逐行沿用 Q-B `qb_metrics.one`；MIX 與 Q-B 臂讀自 Q-BF `~/qbf_20261122/run1/scores`（其中 Q-B 臂已在 Q-BF 中驗證與 PR #83 位元相同）。

B 的三個新臂只有一種固定的標籤無關轉換：`MA240_X = scipy.ndimage.uniform_filter1d(X, size=240, mode="nearest")`，X ∈ {DIFF, CHRONOS, A16_RAW}。寬度 240 = ViT4TS 窗寬，不做任何其他寬度。

## 4. 指標

在原始標籤下：VUS-PR（`generate_curve(lab, s, win, 'opt', 250)[7]`，win = `find_length_rank(value, 1)`）、AP、AP8、EVT、LOCERR，全部與 Q-B 相同。**技術閘門**：原始標籤下的 VUS、AP、AP8、EVT 與逐事件 evt_auc、locerr 必須與 Q-BF 已提交表 ≤ 1e-9，否則 TECH_STOP（exit 7）。

在核心標籤下（A）：
- `VUS_core`、`AP_core`：以 core 為正類，其餘（含窗口非核心部分）為負類（嚴格）。
- `AP_core_masked`：窗口非核心部分排除（不計正負）。
- `evt_core`（逐事件）：核心內最高分相對「原始窗口 ±8 擴張後的正常點」的排序 AUC；窗口非核心部分不算正常點。
- `peak_to_center`：[s−240, e+240] 內 argmax 到 a 的距離；`HIT16` = 距離 ≤ 16（約一個 token 欄寬）。

## 5. 統計與事前判定

- NAB 匯總：5 個 NAB 族群等權；系列層級在族群內分層 bootstrap，事件層級以序列為群集、族群內分層 bootstrap；B = 10,000，種子 9861 起（不在 7201–7220、8301–8310、8401–8410、9201–9203、9841–9843 中）。
- 主要對比：`INC − X`，X* ∈ {DIFF, CHRONOS, A16_RAW}（事件偵測型與局部數值臂），Bonferroni-3 的 98.33% CI；另列 95% CI 與描述性臂（B16_RAW、A240_RAW、B240_RAW、RAW_APk3_ovl、SubPCA、FP、FIXED、MP、POLY、MIX）。
- 對每個 X ∈ X*，在「所有窗 clean」的 NAB 序列上：
  - window_adv：`INC − X` 的 `VUS`（原始窗口標籤）98.33% 下界 > 0；
  - core 狀態：`VUS_core` 的 98.33% CI 下界 > 0 → SURVIVES；上界 < 0 → REVERSES；其他 → VANISHES；
  - `evt_core` 非劣：98.33% 下界 > −0.02。
- **Part A 標籤**：
  - `NAB_ADVANTAGE_SURVIVES_CORE`：三個 X 都 window_adv、SURVIVES，且 evt_core 非劣；
  - `NAB_ADVANTAGE_LABEL_WIDTH_DEPENDENT`：至少兩個 X 為 window_adv 且 core 狀態為 VANISHES 或 REVERSES；
  - 其他 → `INCONCLUSIVE`。
- **Part B 標籤**（每個 X，所有 65 條、原始標籤、7 族群等權、95% CI）：`MA240_X − INC` 的 VUS 與 AP 下界都 > −0.02 → `MATCHES_INC_COVERAGE`，否則 `NOT_MATCHED`；另報 EVT、NAB/NASA 分組與 `MA240_X − X`。

## 6. 解讀邊界（事前寫定）

- `LABEL_WIDTH_DEPENDENT` 只表示 **NAB 上**的優勢依賴窗口寬度，不涉及 NASA；也不表示 INC 在 NAB 偵測不到異常。
- `SURVIVES_CORE` 也只是已曝光 DEV 上的探索性結果，不是確認。
- NAB 有標籤序列只有 23 條，「所有窗 clean」者更少；CI 會很寬，功效受限，`INCONCLUSIVE` 是可能結果。
- 核心寬度 ±8 與 HIT16 的 16 點是事前固定的；不做其他寬度的敏感度搜尋。
- `peak_to_center`／`HIT16`／LOCERR 以 `np.argmax` 判定，平手時取第一個索引。A240_RAW、B240_RAW、MIX 等平手比例高的臂（A240 中位 98.3%）因此帶有系統性偏差，**其定位類數值不予解讀**；主要對比臂 INC、DIFF、CHRONOS、A16_RAW 是連續分數，不受此影響。`evt_core` 取核心內最大值，不受平手規則影響。

## 7. 執行與停止

- 封存前只執行合成資料自測（`code/ea_selftest.py`）與 SMOKE（4 條序列、只算原始標籤 parity；`metrics(..., core_metrics=False)`，不產生核心指標與 MA 臂）。
- 正式執行一次（`code/ea_run.sh`，claim 檔 `~/i86_evalart/ea_run.claim`）；技術閘門失敗即停止，不重跑。

### 7.1 封存前紀錄（全部只用合成資料或原始標籤 parity）

- SMOKE（kuo job `37a948c4`）：4 條序列、16 臂，原始標籤下 VUS／AP／AP8／EVT 與逐事件值對 Q-BF 表最大差 1.1e-16；輸出不含任何 core 欄位。
- 合成自測第 1 次（同 job）失敗於「單點尖峰在 VUS_core 上勝過整窗平台」；第 2 次（job `49256f78`）失敗於「masked core AP 上尖峰勝過平台」。兩者都是**我對指標性質的預期錯誤**，不是程式錯誤：VUS-PR 對標籤有最多 `win` 點緩衝並獎勵範圍覆蓋；masked 變體刻意不懲罰窗口覆蓋。修正後的斷言（17 點核心凸起 vs 整窗平台；masked AP 兩者皆 ≥ 0.99；嚴格 AP_core 凸起勝出）在 job `38b39e96` 上執行。
- 因此事前明定：**`VUS_core` 是「真實時間戳附近、有容忍度的覆蓋」，不是純定位指標**；`AP_core_masked` 不懲罰窗口覆蓋；真正的定位證據看 `evt_core`、`HIT16` 與 `peak_to_center`。判定規則（§5）不變。
