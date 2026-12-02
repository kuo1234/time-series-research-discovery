# PR #99 P1–P3：adapter 表徵、失效機制與後續適配

## 摘要

- **最可信的共通失效不是「adapter 沒學到東西」，而是它學到的改動太廣、目標與讀出不一致，且混合事件周邊缺少足夠的局部負例。**
- P1 的 Δ 在已封存診斷中有 **71–95% view 共模能量**，部分 checkpoint 的 `‖Δ‖²/‖x‖²` 達 **0.6–19**；長 FQT 事件約占初始化事件梯度 **70%**。
- P2 的 EB+GP 將 H1-WS weak local AP 相對 P1 提高 **+0.172**，但相對原 LMP 仍 **−0.095**：修正有效，未達安全替代。
- P3 的 LMP 對齊 R4@α=0.75 相對 P2 A4 改善 H3D-WS weak local AP **+0.084**；相對原 LMP 仍為 **−0.022 [−0.066, +0.019]**，未過預登記安全界線。
- 新離線分層顯示 R4 的 H3D-WS 事件外 FAR 約 **6.99% vs BASE 4.05%**；淨增 **+2.94 pp [1.95, 3.96]**，12/12 base 同方向。
- 增誤高度靠近強事件：距強事件 **17–32 點**的 FAR 增 **+30.8 pp**；與強事件共視窗的非事件點增 **+9.26 pp**。
- 弱局部 AP 的損失集中在近距、同視窗的 `SHIFT32/SPIKE4` 組合：**−0.058 [−0.107, −0.014]**；遠距同型 `SPIKE4/SPIKE4` 幾乎無差，但 BASE AP 已為 1.0。
- P1–P3 頻率增益是合成監督下的任務專用增量；H3F/FREQX 仍屬相近頻率夾具，**不是實際事件零樣本泛化證據**。
- 建議下一輪以凍結 CLIP、LMP 對齊、事件等權排序為底，分開測試「強事件鄰域硬負例」與「非事件底座排序保持」，並用新 seed/新生成機制檢驗；本輪未讀 CONFIRM、未新 encode、未訓練。

## 1. 範圍與證據規則

研究問題限於 PR #99 的 P1→P2→P3：adapter 改寫了哪些 token 幾何、哪些訓練目標取捨與已觀察到的負遷移一致，以及還有哪些安全適配值得驗證。本報告不重做 PR #103 的 I1 Q/R 分解。

本輪只重放既有 H3 token、score、checkpoint，並在既有 token 上執行 checkpoint 推論；沒有讀取 CONFIRM、沒有新 CLIP encode、沒有 adapter/backbone 訓練。H3 是已曝光資料；以下新增幾何、FAR 與弱事件分層均屬事後診斷，不應視為新的確認性檢定。

證據標記：

- **已驗證事實**：由封存協議／結果或本輪離線重算直接得到。
- **合理推論**：與多項觀察相符，但沒有單一受控介入識別因果。
- **未驗證假說**：可供下一輪實驗檢驗，不當成結論。

## 2. P1–P3 主要結果與訓練目標

| 階段 | 目標／處置 | 已驗證結果 | 不能推論之處 |
|---|---|---|---|
| **P1 pilot** | frozen CLIP token 上的小型 adapter；以合成事件排序為主，另有尾端、Δ 正則及可選 guide。 | 訓練時長 FQT 約占初始化事件梯度 **70%**；WS 弱事件近鄰 pair loss 訓練後未下降（**0.180→0.213**）。E1-WS `AD-MOR−LMP` VUS **−0.073 [−0.096,−0.053]**、weak local AP **−0.336 [−0.463,−0.213]**；E1-WS `RK(LMP+NUM)` VUS **0.787**，遠高於最佳 adapter **0.515**。 | P1 評估集已曝光、base 數小；不能把先前 BURST 線索當成穩定 guide 增量。 |
| **P2** | EB：事件等權，局部與遠端負例各半；GP：view 共模移除＋正常 token OEWK 距離保持。 | H1-WS A4−P1 weak local AP **+0.172 [+0.123,+0.213]**、VUS **+0.062 [+0.044,+0.082]**；但 A4−BASE weak local AP **−0.095 [−0.171,−0.006]**。 | EB+GP 是複合介入，不能單憑 A4 歸因於其中一項；GP 亦未分開消融共模投影與距離保持。 |
| **P3** | R4 以 LMP 訓練排序／尾端／幾何／validation，並在 VAL 選 α；部署 C1=R4@0.75。 | 新 seed H3D-WS 上 C1−C2(A4@0.75) weak local AP **+0.084 [+0.052,+0.119]**；C1−BASE weak local AP **−0.022 [−0.066,+0.019]**、VUS **−0.002 [−0.008,+0.003]**。FREQ/FREQX VUS 分別 **+0.157 [+0.087,+0.226]**、**+0.155 [+0.087,+0.214]**。 | P2→P3 同時改了訓練讀出、幾何目標和 validation 選擇，不是純讀出單因子實驗；WS 安全規則仍未通過。 |

**事實依據**

- P1：`/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews/adapter_pilot/ADAPTER_PILOT_RESULTS.md` §0–§4、§5；`PILOT_PROTOCOL.md`。
- P2：同一 PR repo 的 `reviews/p2/P2_PROTOCOL.md` §3–§5、`P2_RESULTS.md` §0–§4；結果中特別記錄訓練生成器 validation 的 WS 退化，故 P1 失效不只是 held-out generator shift。
- P3：`/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_PROTOCOL.md`、`P3_RESULTS.md` §0、§3；C1 safety rule 的 weak-local 下界 −0.066 未過 −0.05。

### 2.1 目標取捨如何連到失效

1. **P1 的排序壓力偏向「事件高於其他位置」，不是「弱事件高於同一局部背景」。** 長事件及其抽樣比例可主導梯度；缺少足夠近鄰負例時，容易用能同時抬高一整個 view 的方向來滿足事件排序。P1 的尾端／Δ 項沒有抵消這個局部監督缺口。
2. **EB 修正事件不平衡，局部＋遠端負例分配則補上鄰域判別。** 兩者合併後 P2 H1-WS 大幅回升，與 P1 的 loss/gradient 診斷相符；但非事件位置、弱事件及強事件仍會經由共同 view/token 幾何互相作用。
3. **GP 降低了無約束共模改寫，卻不等同保留推論時的 LMP 排序。** P2 幾何保持是 P 尺度 OEWK 距離；P3 才把讀出與推論 LMP 對齊，且也改用多尺度 patch-map 幾何及 VAL_BAL。
4. **α 是效果/代價的縮放旋鈕，不是獨立學到的安全機制。** P3 在 VAL 選 α=0.75；R4@1 的頻率水準較高，但 WS 與 BURST 的權衡較差。α 選擇未讓 C1 通過 WS safety gate。
5. **讀出對齊有明確增量，但不是充分條件。** C1 相對 C2 +0.084 的 H3D-WS weak local AP 支持對齊方向；C1 對 BASE 仍未達預登記不劣界線，且 FREQ/BURST 與 WS 的代價不同。

## 3. 本輪既有 token/checkpoint 離線分析

程式：[`analyze_adapter.py`](analyze_adapter.py)。分析範圍為 H3D 12 bases 的 N0/N1 與三種 WS 條件；checkpoint 各取一個 seed0：P1 `NONE_s0`、P2 `A4_s0`、P3 `R4_s0`。本節的幾何是**代表性 checkpoint 描述**，不是三 seed 推論統計。

### 3.1 Δ 幾何及正常 token PCA

| checkpoint | view 共模能量：未投影 raw Δ 中位數 | 實際套用 Δ 的共模 | `‖Δ‖²/‖x‖²` 中位數 | Δ 協方差 PC1 能量 | 前 90% 協方差 rank | 實際 Δ 投影到正常 token 前 5 PCs |
|---|---:|---:|---:|---:|---:|---:|
| P1 NONE s0 | 88.7% | 88.7% | 1.746 | 95.3% | 1 | 39.2% |
| P2 A4 s0 | 73.1% | 0%（GP 投影後） | 0.087 | 74.2% | 2 | 54.7% |
| P3 R4 s0 | 57.2% | 0%（GP 投影後） | 0.080 | 76.2% | 3 | 37.0% |

補充：三個模型的實際 Δ 能量投影到估計正常 token 前 256 PCs 分別為 **76.1%、83.7%、84.5%**。正常 PCA 由訓練正常資料 4 個生成器、64 條 series、每條最多抽 512 token 估計；這是投影能量占 Δ 總能量，不是正常資料「可解釋變異比例」。

**讀法：** P1 checkpoint 的 Δ 大於原 token（`‖Δ‖²/‖x‖² > 1`），且絕大多數能量是 view 共模；在這批樣本的中心化 Δ 協方差中，第一方向已解釋 95%。P2/P3 的實際共模被 GP 定義上移除，Δ 能量降至 token 能量約 8%，方向稍多，但仍呈低秩且與正常 token 的主要 PCA 子空間有相當重疊。這些結果符合「P1 大幅、全 view 改寫；P2/P3 尺度收斂，但不是只沿異常專屬方向改寫」；**PCA 重疊本身不能證明正常辨識被傷害**。

原 P1/P2 診斷報告另記錄多 seed / 診斷切片的 P1 view 共模占 **71–95%**、相對殘差平方比約 **0.6–19**（`P2_RESULTS.md` §0–§1 及 `reviews/p2/diag/`）；本輪 H3 的 88.7% 和 1.746 是其中一個 seed 的獨立重放，不與舊切片混算。

### 3.2 Δ 大小與既有分數／輸入特徵關聯

以每個 base-condition 的 21 views × 15 時間欄位計 Spearman，再在條件內取中位數（描述性，沒有把重疊 view 當獨立樣本）：

| checkpoint | Δ norm vs token norm | Δ norm vs BASE P-kNN 距離 | Δ norm vs BASE LMP 分數 |
|---|---:|---:|---:|
| P1 NONE s0，正常 / WS | −0.535 / −0.285 | +0.904 / +0.584 | +0.015 / +0.007 |
| P2 A4 s0，正常 / WS | +0.293 / −0.250 | +0.218 / +0.367 | +0.057 / +0.017 |
| P3 R4 s0，正常 / WS | +0.219 / −0.262 | +0.158 / +0.363 | +0.058 / +0.058 |

同一批局部欄位的 token Δ norm 與正規化輸入 `|x|`、局部標準差、斜率 RMS、range、簡短頻帶能量的 case-median 相關多接近 0（絕大多數 `|ρ|<0.06`）。P1 的 Δ 強烈跟 P-kNN 距離變動，P2/P3 關聯較弱但仍存在；它們都不只是直接追著某一個簡單幅度／頻率統計量走。**這些關聯只能描述共變，無法識別模型採用何種因果特徵。**

### 3.3 讀出與 FAR 校準

C1 的 H3D-WS LOBO 名目 1% 門檻相對 BASE，在三個 seed 的校準閾值平均下降約 **0.020–0.026**，相對比例 **0.79、0.77、0.74**。此與事件外 FAR 上升並存，顯示分數尺度／校準也應列入失效分析；單憑此相關不能把 FAR 完全歸因於閾值下降。

P3 封存結果的整體 H3D-WS 名目事件外 FAR 是 **7.1% vs 4.1%**（`P3_RESULTS.md` §3.3）。本輪將 base-condition/seed 配對後，再以 base 等權聚合得到 **6.99% vs 4.05%**，差異是聚合權重與四捨五入；方向及量級一致。

## 4. H3D-WS 的事件外誤報與弱事件分層

分層沿用 evaluator 的事件遮罩（所有事件 ±8 點之外），再按與強事件的點距分組；`shared_window` 表示該點落在至少一個與強事件共視的 240 點 view。BASE 與 C1 分別使用各自的每 base LOBO 門檻。表中 FAR 是門檻後的點比例；差值 CI 以 12 個 base 為 bootstrap 單位，並非把點當 iid。

| 非事件點分層 | BASE FAR | C1 FAR | C1−BASE，95% base-bootstrap CI | 正向 base |
|---|---:|---:|---:|---:|
| 全事件外 | 4.05% | 6.99% | **+2.94 pp [+1.95,+3.96]** | 12/12 |
| 與強事件共視窗 | 13.70% | 22.96% | **+9.26 pp [+6.40,+12.26]** | 12/12 |
| 不與強事件共視窗 | 0.31% | 0.79% | **+0.48 pp [+0.14,+0.98]** | 6/12 |
| 強事件距離 9–16 點 | 95.31% | 100.00% | **+4.69 pp [+0.17,+12.85]** | 4/12 |
| 強事件距離 17–32 點 | 45.83% | 76.62% | **+30.79 pp [+24.51,+36.66]** | 12/12 |
| 強事件距離 33–60 點 | 13.10% | 28.80% | **+15.71 pp [+9.46,+22.49]** | 11/12 |
| 強事件距離 61–120 點 | 6.44% | 14.41% | **+7.98 pp [+3.50,+12.77]** | 8/12 |
| 強事件距離 121–239 點 | 3.10% | 5.87% | **+2.78 pp [+1.17,+4.52]** | 8/12 |
| 強事件距離 ≥240 點 | 0.33% | 0.85% | **+0.52 pp [+0.14,+1.05]** | 6/12 |

結果呈清楚的強事件鄰域梯度，且共視窗比非共視窗的增幅大。已封存評估定義下，這些 event-out 點都不在任何事件 ±8 容忍區；近強事件的 FAR 不應誤讀為事件點命中率。此分析同時看到 base FAR 與 C1 FAR 在所有分層均未觀察到 BASE 告警點被 C1 消除（`lost` 計數為 0）；這是該資料／門檻下的描述，不是一般保證。

weak local AP 依同一 base 的三個 checkpoint seed 先平均，再對 12 bases 配對 bootstrap：

| 弱/強事件組合 | 幾何關係 | C1−BASE weak local AP [95% CI] | 正向 base |
|---|---|---:|---:|
| `SHIFT32 / SPIKE4` | 事件間隔 136 點、共視窗 | **−0.0578 [−0.1074, −0.0139]** | 3/12 |
| `SPIKE4 / SHIFT128` | 事件間隔 150 點、共視窗 | −0.0065 [−0.0976, +0.0896] | 5/12 |
| `SPIKE4 / SPIKE4` | 事件間隔 330 點、不共視窗 | −0.0007 [−0.0020, 0.0000] | 0/12 |

遠距組 BASE 的 weak local AP 平均 **0.933**，其中 **11/12 bases 已達 1.0**，有明顯天花板效應；故「沒有下降」不能證明 R4 對遠距弱事件普遍安全。近距的兩個組合結果也不完全一致；事件型態與距離在此夾具中綁定，不能由三組條件得出純距離因果效應。

**較合理的機制解讀：** R4 排序能力已接近 BASE，但強事件造成的共同 view／局部上下文改變，可能把鄰近非事件點也推過分數門檻；分數校準下移又會放大門檻後的誤報。這與 weak local AP 對特定同視窗組合變差相符。這是對已見 pattern 的解釋，非已識別因果。

## 5. 頻率增益的界線與適配取捨

**已驗證事實：** P3 在 H3F-FREQ/FREQX 有明確排序增量，C1 的 VUS 增量也高於三個簡單控制：FREQ 相對 `RK(LMP+NUM) / RK(LMP+GO_STFT) / RK(LMP+SPEC_CENT)` 分別 **+0.206 / +0.199 / +0.133**；FREQX 分別 **+0.220 / +0.164 / +0.122**。P1/P2 也在合成頻率任務看到部分 adapter 增益，但 guide 的作用不穩、P2 的 Morlet/STFT adapter 未重現穩定 BURST 優勢。相反地，H3D-WS 上 `RK(LMP+NUM)` VUS **0.769** 高於 C1 **0.530**，BURST 上 `RK(LMP+GO_STFT)` 最好。

**界線：** P3 H3F 使用新 seed/namespace，但仍是既有 frequency-fixture 生成器；FREQX carrier ratio 為 `U(1.15,1.25)`，相較 fixture 的 `1.38–1.53` 與訓練 FQT 的 `1.8–3.0` 較細微，屬同生成器內的 ratio 外推。不能稱為真實頻率事件、跨生成器或零樣本泛化。來源：`reviews/p3/code/p3_heldout.py` §3–§6、`reviews/p3/P3_RESULTS.md` §5。

**策略含意：** 不應以單一共享 adapter 作為原 ViT4TS 的無條件替代；比較安全的方向是把 adapter 定位為受限、可校準的專用增量，並保留 BASE/LMP anchor。既有 `RK(LMP+adapter)` anchor fusion 也曾有 strong-coverage 下降，不可直接宣稱它已解決安全性。

## 6. 下一輪最小訓練提案（未執行）

### 假說

在 P3 的 LMP 對齊與 EB 基礎上，**強事件鄰域 hard-negative ranking** 可降低 17–120 點範圍內的事件外誤報；**非事件位置的 BASE-LMP 排序蒸餾**可限制校準／正常幾何漂移。若頻率增益依賴合成監督，兩者必須在不消除新頻率型事件增量下改善 WS 代價。

### 設計

- 仍凍結 CLIP、沿用約 0.26M adapter、P3 可微 LMP scorer、GP 的 view-mean 移除；所有 α/早停只在 train/VAL 選。
- 比較四個等預算 arms：**R4 重訓控制**、R5=R4+強事件鄰域 hard negatives、R6=R4+非事件 BASE-LMP pairwise distillation、R7=兩介入合併；每臂 3 seeds。EB 的每事件等權、局部/遠端 pair 各半沿用，避免改動一次太多因素。
- hard-negative 只從強事件附近、非事件且符合 ±8/±16 評估隔離規則的點抽取，特別覆蓋距強事件 9–120 點及共視窗欄位；不得把強事件真值 mask 當推論輸入。
- distillation 只在正常、benign 與訓練 WS/FREQ 樣本的非事件區域，比較 BASE 與 adapter 的 pairwise 次序（而非硬性對齊絕對分數）；保留正事件排序項。
- 目標固定為 `L_total = L^LMP_EB + λ_halo·L_halo + λ_keep·L_pair(BASE-LMP, adapter-LMP) + λ_geo·L_normal-OEWK + λΔ·‖Δ‖²`；`L_halo` 專門要求弱事件高於共享 view/強事件附近的非事件 hard negatives。各 λ 只由 train/VAL 選，H4 不參與調參。
- 新 H4 test 應有 12 個獨立 base、至少一個未用於訓練/既往 H3 的基礎生成器或 frequency mechanism。每 base 11 條件：N0/N1、W-only、strong-only、兩種近距共視窗 WS、遠距 WS、兩種新頻率條件、BEN_LEVEL/BEN_AMP；21 views/條件，**最多 2,772 張新 encode**。訓練沿用既有 cache，不重編訓練資料。若沒有真正保留的生成器/mechanism，需誠實降格為新 seed 測試，不能稱跨生成器確認。

### 預先登記成功／停止規則與預算

1. 主安全 gate（R7−BASE）：H4-WS weak local AP 的 95% CI 下界 **>−0.05**、VUS 下界 **>−0.02**；strong coverage 相對下降不超過 **0.05**；normal/benign FAR 不超過 BASE 的 **2×**。
2. 事件外 FAR gate：R7−BASE 點估計不超過 **+1 pp**，且 95% CI 上界 **<+2 pp**；另外預先報距強事件 9–16、17–32、33–60、61–120、121–239、≥240 各層，不能用整體 FAR 掩蓋 halo 誤報。
3. 增量 gate：在安全 gate 通過後，至少一種新頻率機制相對 BASE 的 VUS 配對 CI 下界 >0；若只在 FREQX 通過，不宣稱真實頻率泛化。
4. 統計以 base 為單位；先在 base 內平均 3 seeds，配對 bootstrap 10,000 次，分層主比較採 gatekeeping（先 R7 對 R4/BASE，再檢查頻率次要比較）。任一安全 gate 失敗即停止「安全替代」主張，不事後放寬門檻。
5. 估算：P3 R4 三 run 的 GPU busy 為 1,047 秒；若 4 臂×3 seed 相近，訓練約 **1.16 GPU 小時**。2,772 張 encode 依 P3 的 3,780 張／19.3 秒 encoder GPU 時間線性估算約 14 秒，但預算以 I/O、評分、重跑計，保守封頂 **1.5 GPU 小時**。此為提案估算，不是已執行結果。

## 7. 限制與交付檔案

- H3D 僅 12 bases；多個幾何／輸入相關係數是重疊 views 的描述性統計，沒有 CI。P1/P2/P3 幾何各取一個 seed，不能代表 seed 變異。
- FAR 分層是已曝光 H3D 的事後分析；條件種類有限，且 event type、距離、共享 view 彼此混雜。未做多重比較校正。
- 本報告不聲稱 P1 共模、P3 FAR halo 或頻率夾具相似性已被獨立因果實驗確認；建議的 hard-negative/distillation 仍是待驗假說。

交付內容（均在本目錄）：

- `analyze_adapter.py`：可重跑的離線 token/checkpoint 幾何與 H3 分層分析程式。
- `analysis_ledger.json`：來源根目錄、禁止動作遵守情況與輸出清單。
- `geometry_per_case.csv`、`direction_P1_NONE.csv`、`direction_P2_A4.csv`、`direction_P3_R4.csv`：逐 case 幾何及方向／PCA 統計。
- `correlation_per_case.csv`：Δ norm 與輸入特徵、底座分數逐 case 相關。
- `fp_strata_per_case_seed.csv`、`fp_strata_summary.csv`：H3D-WS FAR 分層與 base-bootstrap 彙總。
- `threshold_shift_per_case_seed.csv`：BASE/C1 LOBO 門檻差。
- `weak_local_per_case_seed.csv`、`weak_local_strata_summary.csv`：弱事件局部 AP 與事件型態/共視窗分層。
