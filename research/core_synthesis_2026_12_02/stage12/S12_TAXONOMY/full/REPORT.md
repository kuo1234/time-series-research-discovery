# S12-TAXONOMY 全量：B0 漏掉的事件裡，有多少是時間結構（CYCLE／LONG）異常？

依 [預登記](../../PREREG_S12_TAXONOMY.md) §0–§7（commit `e611f8e`）執行；修正案 T-A1 不在本範圍。分析對象是已曝光的 DEV，結果只作描述，不據此主張方法有效。只用 CPU（kuo，10 個 worker）。

## 結論

- 【事實】單事件主分析共 391 件（UCR 243、TSB-SINGLE 148），其中 1 件為 UNKNOWN，扣除後 390 件。B0 漏掉 71 件，分類為 **SHORT 43（60.6%）、CYCLE 16（22.5%）、LONG 3（4.2%）、AMP 4（5.6%）、NONE 5（7.0%）**。
- 【事實】**LONG＋CYCLE 佔 B0 漏報的 26.8%**（19/71）；組等權為 24.9%，95% CI [10.7%, 40.6%]。LONG 單類只佔 4.2%（組等權 2.3%）。CYCLE 事件中 B0 漏掉 16/106＝15.1%（組等權 12.0% [4.4%, 21.1%]），略低於 SHORT 的 17.8%。
- 【事實】以 m＝3·P₀ 的 matrix profile 當偵測器（1% 候選政策），**LONG 類命中 8/10＝80%**。B0 漏掉的 3 件 LONG，MP 全數命中。
- 【事實】52 件九法全漏事件：SHORT 30、CYCLE 15、LONG 2、AMP 2、NONE 3。LONG＋CYCLE 佔 32.7%，LONG 只佔 3.8%。
- 【事實】依 §6 判讀為**「介於兩者之間」（MIDDLE）**：20% ≤ 26.8% < 40%，件數比例與組等權比例的判讀相同。所有敏感度設定都沒有達到 GAP，因為只要 LONG＋CYCLE ≥ 40%，MP 在 LONG 的命中率也都 ≥ 70%。門檻 95 時降為 NOT_MAIN。
- 【推論】時間結構不是 B0 漏報的主因，但也不能忽略。依 §6，下一步只在 LONG／CYCLE 佔多數的資料族做小規模機制驗證。按 `family` 沒有任何一族 LONG＋CYCLE 過半（UCR 27.3%、YAHOO 33.3%、NAB 0%）。按來源組（至少 2 件漏報）只有三組過半，都屬 UCR 系列：resperation（`G6d6389bc3b33`）、MARS Tkeep（`G79bab158ebeb`）、weallwalk／HumanActivity（`G013b81115915`）。在這三組上才值得驗證 Phase-aware Memory。LONG 本身很少，而且簡單的 MP 已能抓到大部分，所以 CLIP 分支對 LONG 的必要性仍待證明。
- 【推論】pseudo-event 敏感度顯示，「事件區取最大值」相對於單窗分布有明顯的極值偏差，尤其在短尺度：short_z 的百分位差中位數 12、90 百分位 66。改用同長度、同候選數的正常 pseudo-event 後，SHORT 漏報從 43 降到 18，CYCLE 從 16 升到 23，LONG 從 3 升到 8，LONG＋CYCLE 升到 44.3%（組等權 39.8%）。但 MP 在 LONG 的命中率仍是 78%，所以仍判為 MIDDLE。主表的 SHORT 比例應視為上界，CYCLE／LONG 比例應視為下界。

## 0. Input preflight（[preflight.json](preflight.json)、[preflight.csv](preflight.csv)）

事件數由測試段 `[train_end, T)` 的**標籤**計算，不依檔名或 family 判斷。

| 項目 | 數量 |
|---|---:|
| 序列 | 559 |
| 測試段沒有事件（跳過） | **1**：`TSBADU::277_NEK_id_1`（測試段 573 點全為 0） |
| P0 為空 | **11**（全部是 `reliable=0`，改用 60／240／720）：MSL 140／145／147、SMD 183／195／205、TSBADU 331、SMAP 531／534／539、UCR2021 240 |
| 無可靠週期（含上列 11 條） | 99 |
| 單事件 | **391**：UCR2021 243、TSBADU 148 |
| 多事件 | **167 條、14,663 件** |
| UCR2021 中不是單事件的 | 0 |
| 訓練段有標籤（參考集已排除這些點） | 31 條 |
| 事件跨過 train_end（只計測試段部分） | 2 條（NAB 009、NEK 282） |
| 非二元標籤、非有限值、測試段 < 240 | 0 |

與 S12-PERIOD `series.csv` 的分層不同的有兩條：NAB 010 與 WSD 032 在 `series.csv` 屬 TSB-MULTI，但測試段只有一個事件（另一事件在訓練段），本報告依標籤歸入 TSB-SINGLE。因此 TSB-SINGLE 為 148 條，不是 146 條。

## 1. 主表：五類 × B0 命中／漏掉（單事件；排除 UNKNOWN）

比例欄是件數比例。組等權比例的計算方式：先在各組內算該類佔該欄的比例，再對該欄有事件的組取平均；CI 為組級 bootstrap 10,000 次，seed 202712161600，每張表重新起始 RNG。「類內漏報率」是該類事件中 B0 漏掉的比例。

### UCR＋TSB-SINGLE（390 件、104 組；B0 漏 71、中 319；排除 UNKNOWN 1）

| 類別 | 漏：件數 | 漏：比例 | 漏：組等權 [95% CI] | 中：件數 | 中：比例 | 中：組等權 [95% CI] | 類內漏報率 | 類內漏報率（組等權） |
|---|---:|---:|---|---:|---:|---|---:|---|
| SHORT | 43 | 60.6% | 60.3% [43.3%, 76.7%] | 199 | 62.4% | 65.4% [56.8%, 73.6%] | 43/242 = 17.8% | 12.8% [7.0%, 19.4%] |
| CYCLE | 16 | 22.5% | 22.6% [9.2%, 37.7%] | 90 | 28.2% | 23.8% [16.8%, 31.6%] | 16/106 = 15.1% | 12.0% [4.4%, 21.1%] |
| LONG | 3 | 4.2% | 2.3% [0.0%, 6.1%] | 7 | 2.2% | 2.3% [0.1%, 5.5%] | 3/10 = 30.0% | 30.0% [0.0%, 75.0%] |
| AMP | 4 | 5.6% | 8.7% [0.0%, 20.3%] | 20 | 6.3% | 8.0% [3.1%, 13.5%] | 4/24 = 16.7% | 23.1% [0.0%, 50.0%] |
| NONE | 5 | 7.0% | 6.1% [0.0%, 17.0%] | 3 | 0.9% | 0.5% [0.0%, 1.6%] | 5/8 = 62.5% | 66.7% [0.0%, 100.0%] |
| LONG+CYCLE | 19 | 26.8% | 24.9% [10.7%, 40.6%] | 97 | 30.4% | 26.1% [18.9%, 34.1%] | | |

### UCR（243 件、47 組；漏 46、中 197）

| 類別 | 漏 | 漏：比例 | 漏：組等權 [95% CI] | 中 | 中：比例 | 類內漏報率 |
|---|---:|---:|---|---:|---:|---:|
| SHORT | 29 | 63.0% | 61.4% [43.8%, 78.6%] | 121 | 61.4% | 19.3% |
| CYCLE | 9 | 19.6% | 22.8% [8.9%, 38.8%] | 65 | 33.0% | 12.2% |
| LONG | 3 | 6.5% | 4.1% [0.0%, 10.0%] | 0 | 0.0% | 3/3 |
| AMP | 2 | 4.3% | 4.6% [0.0%, 11.8%] | 9 | 4.6% | 18.2% |
| NONE | 3 | 6.5% | 7.1% [0.0%, 20.4%] | 2 | 1.0% | 60.0% |
| LONG+CYCLE | 12 | 26.1% | 26.9% [11.5%, 43.8%] | 65 | 33.0% | |

### TSB-SINGLE（147 件、84 組；漏 25、中 122；排除 UNKNOWN 1）

| 類別 | 漏 | 漏：比例 | 漏：組等權 [95% CI] | 中 | 中：比例 | 類內漏報率 |
|---|---:|---:|---|---:|---:|---:|
| SHORT | 14 | 56.0% | 41.7% [15.7%, 69.4%] | 78 | 63.9% | 15.2% |
| CYCLE | 7 | 28.0% | 34.1% [8.3%, 62.5%] | 25 | 20.5% | 21.9% |
| LONG | 0 | 0.0% | 0.0% | 7 | 5.7% | 0/7 |
| AMP | 2 | 8.0% | 18.2% [0.0%, 44.4%] | 11 | 9.0% | 15.4% |
| NONE | 2 | 8.0% | 6.1% [0.0%, 20.0%] | 1 | 0.8% | 66.7% |
| LONG+CYCLE | 7 | 28.0% | 34.1% [8.3%, 62.5%] | 32 | 26.2% | |

### 52 件九法全漏（24 組）

組成（不論本報告的 B0 是否命中）：SHORT 30、CYCLE 15、LONG 2、AMP 2、NONE 3、UNKNOWN 0。

**注意**：在本報告使用的 B0（S7 store；與 FIX240 在 558/558 條一致）下，這 52 件中有 **13 件是 B0 命中**（YAHOO 672、UCR 073／095／115／118／201／204／209／243／244／245／248／249）。名單沿用 S7 稽核的定義：S7 phase2 OOF 評估檔裡的 `B0` `event_recall_p1`。檢查後發現，該值與 FIX240 在 **115/559** 條上不同。本報告沒有追查差異來源，只揭露。按 store B0 分欄：漏 39 件，為 SHORT 23、CYCLE 10、LONG 2、AMP 1、NONE 3；中 13 件，為 SHORT 7、CYCLE 5、AMP 1。

### 多事件序列（描述性；167 條、14,663 件）

9,583 件為 UNKNOWN，因為沒有可用的正常參考：Stock、TAO 的標籤極密集；TODS 的長尺度窗口幾乎都碰到事件。這些事件已排除。其餘 5,080 件中 B0 漏 4,035 件：SHORT 3,404（84.4%）、CYCLE 301（7.5%）、LONG 58（1.4%）、AMP 231（5.7%）、NONE 41（1.0%）。組等權 LONG＋CYCLE 為 25.9% [19.4%, 32.5%]。【推論】多事件序列的 1% 候選預算常少於事件數，所以漏報反映的多半是預算，而不是偵測能力，這部分不納入 §6 判讀。完整表見 [tables.md](tables.md)。

## 2. 數值基準：長尺度 MP 當偵測器（同 1% 候選政策）

查詢範圍是整條序列的 self-join，排除 ±m 的鄰近匹配。點分數以 m//2 對齊，邊緣補值，取 1−相關係數換算成距離。m 為長尺度：可靠週期時用 3·P₀（截在 [8, 2000]），否則用 720。

| 範圍 | LONG | LONG 且 B0 漏 | 全部事件 | B0 漏的事件 | SHORT | CYCLE | AMP | NONE |
|---|---|---|---|---|---|---|---|---|
| UCR＋TSB-SINGLE | **8/10 = 80.0%** | 3/3 | 258/387 = 66.7% | 42/71 = 59.2% | 160/239 = 66.9% | 87/106 = 82.1% | 3/24 = 12.5% | 0/8 |
| UCR | 3/3 | 3/3 | 165/243 = 67.9% | 26/46 = 56.5% | 101/150 | 60/74 | 1/11 | 0/5 |
| TSB-SINGLE | 5/7 = 71.4% | — | 93/144 = 64.6% | 16/25 = 64.0% | 59/89 | 27/32 | 2/13 | 0/3 |
| 52 件 | 2/2 | 2/2 | 34/52 = 65.4% | 23/39 = 59.0% | 20/30 | 12/15 | 0/2 | 0/3 |

作為對照，B0 在這 10 件 LONG 上命中 7 件。有 3 條 YAHOO 序列（562、603、657；T≈1,420、m=720）的長尺度 MP 有窗口找不到非鄰近匹配，所以 MP 命中率的分母少 3 件。

## 3. 敏感度（單事件；B0 漏掉的事件）

| 設定 | 件數 | 漏報 | SHORT | CYCLE | LONG | AMP | NONE | 排除 UNKNOWN | LONG+CYCLE | 組等權 LONG+CYCLE | MP 在 LONG | §6（件數／組等權） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 門檻 99（主） | 390 | 71 | 43 | 16 | 3 | 4 | 5 | 1 | 19 (26.8%) | 24.9% [10.7%, 40.6%] | 8/10 = 80.0% | MIDDLE / MIDDLE |
| 門檻 95 | 390 | 71 | 60 | 9 | 0 | 0 | 2 | 1 | 9 (12.7%) | 13.0% [1.7%, 27.1%] | 1/5 = 20.0% | NOT_MAIN / NOT_MAIN |
| 門檻 99.9 | 390 | 71 | 22 | 21 | 8 | 6 | 14 | 1 | 29 (40.8%) | 40.5% [21.6%, 60.2%] | 17/23 = 73.9% | MIDDLE / MIDDLE |
| 只用週期估計一致 | 233 | 45 | 26 | 13 | 3 | 2 | 1 | 0 | 16 (35.6%) | 35.1% [15.2%, 57.0%] | 4/4 | MIDDLE / MIDDLE |
| pseudo-event 百分位 | 388 | 70 | 18 | 23 | 8 | 9 | 12 | 3 | 31 (44.3%) | 39.8% [21.1%, 58.8%] | 18/23 = 78.3% | MIDDLE / MIDDLE |
| UNKNOWN 視為不新奇 | 391 | 72 | 43 | 16 | 3 | 5 | 5 | 0 | 19 (26.4%) | 23.9% [10.2%, 39.2%] | 8/10 | MIDDLE / MIDDLE |
| UNKNOWN 視為新奇 | 391 | 72 | 43 | 16 | 4 | 4 | 5 | 0 | 20 (27.8%) | 28.0% [13.2%, 44.4%] | 8/10 | MIDDLE / MIDDLE |

週期估計（Welch 與 P₀）：一致 233 條、諧波 44 條、不一致 63 條、無可靠週期 51 條。

**pseudo-event（極值偏差檢查）**：每個事件的查詢區塊有 K 個窗口，即所有與事件重疊的長度 m 子序列。主規格把區塊最大值和「正常單窗」的 NN 距離分布比較。這裡改成和「每一段 K 個連續正常窗口的最大值」的分布比較，正常窗口取自全序列，與校準集相同，因此長度相同、候選數也相同。單窗百分位減去 pseudo 百分位的差如下：

| 尺度 | n | 中位數 | 90 百分位 | 最大 | 單窗 ≥99 | pseudo ≥99 |
|---|---:|---:|---:|---:|---:|---:|
| short_z | 391 | 12.14 | 65.89 | 99.53 | 242 | 102 |
| short_raw | 391 | 0.00 | 7.67 | 71.90 | 355 | 298 |
| cycle_z | 391 | 0.00 | 19.75 | 99.49 | 306 | 232 |
| cycle_raw | 391 | 0.00 | 10.63 | 59.58 | 315 | 271 |
| long_z | 381 | 0.18 | 27.94 | 94.57 | 268 | 209 |
| long_raw | 381 | 0.00 | 23.66 | 83.33 | 248 | 202 |

類別轉換（原類別 → pseudo）：SHORT→SHORT 102、SHORT→CYCLE 84、SHORT→AMP 32、SHORT→NONE 19、SHORT→LONG 3、SHORT→UNKNOWN 2、CYCLE→CYCLE 81、CYCLE→AMP 12、CYCLE→LONG 11、CYCLE→NONE 2、LONG→LONG 9、LONG→AMP 1、AMP→AMP 17、AMP→NONE 7、NONE→NONE 8、UNKNOWN→UNKNOWN 1。

## 4. 代表事件（每類 5 件，[representatives.csv](representatives.csv)、[plots/](plots/)）

選法在看任何圖之前就已固定：只取單事件序列，每類依完整 ID 的 SHA256 升序排列，先每個 group_id 取一件，不足時再按原順序補滿 5 件。每張圖有三格：全序列（灰虛線為測試起點）、事件前後 ±3 個 cycle 尺度、三尺度的新奇度百分位。

| 類別 | 事件 |
|---|---|
| SHORT | [UCR 056](plots/SHORT_02080997.png)、[UCR 121](plots/SHORT_0956a663.png)、[TSBADU 381](plots/SHORT_09917422.png)、[UCR 037](plots/SHORT_0b28cc7c.png)、[TSBADU 517](plots/SHORT_0c2bb512.png) |
| CYCLE | [UCR 001](plots/CYCLE_00dbd5f3.png)、[UCR 125](plots/CYCLE_01c94e82.png)、[UCR 213](plots/CYCLE_01cee3a0.png)、[TSBADU 419](plots/CYCLE_04eb1f86.png)、[UCR 089](plots/CYCLE_07ba6f1b.png) |
| LONG | [TSBADU 344](plots/LONG_15423f4c.png)、[TSBADU 215（SMD）](plots/LONG_1708849e.png)、[UCR 081](plots/LONG_29076c90.png)、[TSBADU 032（WSD）](plots/LONG_6924b6fb.png)、[TSBADU 545（SMAP）](plots/LONG_f452268b.png) |
| AMP | [TSBADU 058（WSD）](plots/AMP_132bed3d.png)、[UCR 083](plots/AMP_215daa0c.png)、[UCR 102](plots/AMP_278d3e77.png)、[UCR 060](plots/AMP_2aa2052e.png)、[TSBADU 005（NAB）](plots/AMP_424e8775.png) |
| NONE | [TSBADU 334](plots/NONE_60e73ae3.png)、[UCR 211](plots/NONE_7c2f2fd8.png)、[UCR 036](plots/NONE_9b4f3a78.png)、[UCR 161](plots/NONE_6314c41e.png)、[TSBADU 307](plots/NONE_83f8e829.png) |
| UNKNOWN | [TSBADU 010（NAB；長尺度 m=426、T=1000，沒有可用的正常參考）](plots/UNKNOWN_c19d9354.png) |

【事實】單事件的 10 件 LONG 中，有 5 件是沒有可靠週期的 SMD／SMAP（長尺度 m=720），1 件是週期估計不一致的 WSD 032。週期估計一致的 4 件是 UCR 049、TSBADU 344（同源，數值相同）以及 UCR 080／081，事件長度只有 1–15 點，短尺度 z 百分位為 96.3–98.8。【推論】一半以上的 LONG 不是以週期定義的「跨週期」異常；有週期依據的 LONG 也只是差一點達不到 99 的短事件，所以這一類對門檻很敏感（門檻 95 時 LONG 漏報降為 0）。

## 5. 方法、核對與耗時

- **程式來源**：`join.cpp`、`profile_cpu.py`、`freeze.py`、`check.py`、`env.sh` 由 `pilot/` 原樣複製，未修改，`pilot/` 底下沒有任何檔案被改動。新增 `taxonomy_full.py`：沿用同一個 `profiles()` 分塊 AB-join，再加上 unknown 處理、pseudo-event 與 MP 偵測器。`check_full.py` 核對新的 `measure_level()` 與小試驗的 `measure()` 在百分位、峰值、MP 命中上完全相同，並核對 O(n) 滑動最大值、UNKNOWN 規則。小試驗的 11 件在全量結果中類別相同，各尺度 z／raw 百分位與峰值差為 0。
- **分類先於 B0**：`classes.csv` 只用原始值、標籤、train_end、P0／reliable。寫檔後記錄 SHA256 `51c1b888ceb79134ea0b1121c51fdc0c8aaf8256b7888481b50db528412b40fc`（[classes.sha256](classes.sha256)），之後 `merge_b0.py` 先驗 SHA 才合併 B0。B0 取自 S7 store（`S7_A3_G1_PILOT025_20261210`，240／60、1%、NMS 120），558 條逐條的事件召回與 S12-PERIOD `FIX240.json` 一致。
- **stumpy 交叉核對**（[stumpy_ab.csv](stumpy_ab.csv)）：比照小試驗，以 `stumpy.stump` 1.14.1 獨立重算 AB-join，事件點標為 NaN 當參考，z 與歐氏兩種版本都算。範圍是單事件全部 391 件 × 可算的尺度，共 1,171 組；只有 TSBADU 331 與 UCR 241 的長尺度因成本上限（查詢窗數 × 序列長 > 2e9）跳過，只影響核對，不影響分類。與分塊實作的事件峰值相比，z 距離最大絕對差 3.3e−7，歐氏距離最大相對差 1.0e−10。
- **耗時**：全部 AB-join 牆鐘時間 1,944 s（10 worker）。超過 20 萬點的序列每個尺度的耗時記在 `classes.csv` 的 `*_seconds`。900k 點的 4 條（UCR 239／240／241、TSBADU 331）每個尺度 462–536 s；650k 點的 MITDB 6 條 253–295 s；500k 點的 MITDB 170 為 152–161 s；420k 點的 SWaT 550 為 114–124 s；24–30 萬點的 16 條各 38–100 s；20–24 萬點的 8 條各 27–75 s。採對角分塊計算，沒有抽樣子序列。

## 6. 偏離預登記與揭露

1. **第一次全量執行崩潰**：#277 NEK 測試段沒有事件，長尺度 MP 命中檢查時對空集合取平均。修正後重跑，前次結果沒有沿用。依審查（PR #123 §5）加上以下規則，都屬於預登記以外的新增：測試段沒有事件的序列跳過並計數；P0 為空時走無可靠週期的尺度；算不出來的尺度記為 UNKNOWN，不當作不新奇，主表排除，另報包含方式的敏感度；新增 pseudo-event 敏感度。
2. **單事件依標籤判定**，因此 NAB 010、WSD 032 歸入 TSB-SINGLE，與 `series.csv` 不同（見 §0）。
3. **UNKNOWN 的原因**：「沒有可用的正常參考」包括兩種情況：完全沒有正常窗口，或正常窗口之間沒有超出 ±m 的匹配。單事件中只有 NAB 010 這一件。
4. **52 件名單與 B0 定義不一致**：其中 13 件在 store B0 下是命中，見 §1。
5. **週期一致性的操作化**：Welch 設定沿用小試驗的 SELECTION.md（只用前綴、nperseg=min(4096, train_end)、線性去趨勢）。「一致」指 reliable 且 |P₀−P_W|/P₀ ≤ 10%。「諧波」指 |P_W/P₀−2| ≤ 0.2 或 |P_W/P₀−0.5| ≤ 0.05。Welch 的頻率解析度在 P₀ 很大時較粗。
6. **MP 偵測器的 m**：沒有可靠週期時用長尺度 720，不是 3·P₀；另有 3 條 YAHOO 的 MP 無法判定，見 §2。
7. **§6 的比例口徑**：預登記沒有指定用件數比例或組等權比例，本報告兩者都算，判讀結果相同。組等權 CI [10.7%, 40.6%] 同時跨過 20% 與 40% 兩個門檻。
8. 代表事件的選法、bootstrap 的實作細節（組重抽、每張表重新起始 seed）由本報告自行固定，預登記沒有規定。
9. 分類執行期間，kuo 暫存目錄裡已放有 `series.csv`／`FIX240.json`，但 `taxonomy_full.py` 不會讀取它們（見程式碼）。

## 7. 重現

在 kuo 的暫存目錄（`~/explore_2612/S12_TAXONOMY_FULL/`）放本目錄的程式、`groups_v2.csv`、S12-PERIOD 的 `periods.csv`／`FIX240.json`／`series.csv`，以及 `miss52.txt`（由 S7 稽核 §5 的程式產生）。然後執行：

```bash
source env.sh
g++ -O3 -ffast-math -fopenmp-simd -mcpu=native -shared -fPIC join.cpp -o join.so
python3 check.py && python3 check_full.py
python3 preflight.py
python3 taxonomy_full.py        # classes.csv + classes.sha256 + mp_detector.csv（約 33 分鐘）
python3 merge_b0.py             # 驗 SHA 後才合併 B0 → events.csv
python3 verify_ab_full.py       # stumpy 獨立核對 → stumpy_ab.csv
python3 plots.py                # representatives.csv + plots/
```

所有表格可從逐事件檔 [events.csv](events.csv) 在本機約 1 秒內重算：`python3 reproduce_tables.py`（輸出 [tables.md](tables.md) 的內容並寫入 [results.json](results.json)）；`python3 reproduce_tables.py --check` 會與 `results.json` 逐值比對。
