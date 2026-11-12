# PAPER11_SCALE_P0_RESULT 勘誤 1（append-only；回應 Reviewer 第十四輪 6759117088）

本勘誤只改措辭與解讀，**數值全部不變**：
- 原結果檔 `PAPER11_SCALE_P0_RESULT.md`、sealed 協定與 runner 都沒有修改；
- 沒有重算、沒有重跑；
- 0 encode、0 新標籤讀取。

**獨立複核：** Reviewer 從 `p11sc_per_series_arm.csv`（sha256 `7553aa4c…4daa`）重算的值，本次再驗一次，到小數第 6 位一致：

| 匯總 | SP | SL | SM |
|---|---|---|---|
| P1，11 組等權 | −0.011858 | −0.015134 | −0.018675 |
| 來源等權 | −0.012228 | −0.020281 | −0.016811 |
| 序列加權 | +0.028303 | −0.073065 | −0.038279 |
| Yahoo4 | +0.050190 | −0.099009 | −0.050015 |
| NAB5 | −0.052485 | +0.051077 | −0.001509 |
| NASA2 | −0.034389 | −0.012911 | +0.001091 |

## E1：事後 H-DIL 標籤改為 `DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED`

- **原文位置：** §0 表與 §5b，原文為 `DIL_CONFOUNDED_BY_SOURCE`。
- **更正：** 改為 **`DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED`**。
- **理由：**
  - POINT 層 282/282 為 Yahoo，LONG 層 116/121 為 NAB／NASA。事件長度層本身由 GT 定義，所以它與來源無法分開。
  - A1 是唯一四層齊全的組，但 LONG 只有 n = 5（VUS SP +0.0305 [+0.0000, +0.0839]）。n 太小，**不能**宣稱事件長度機制已被否證，也不能下「只由資料來源造成」的因果結論。
- **連帶更正：** §5b 的「H-DIL 型態**沒有在同一來源內重現**」，應讀作「在 A1 現有的樣本數下未觀察到，因此無法辨識」，不是「已否證」。
- **用途限制：** A1 內部分層與 ρ 的檢驗都是 post hoc 描述，不得用來修改事前的 H-DIL 判定。

## E2：事前判定 `DIL_CONSISTENT` 的來源標記

- **原文位置：** §0、§4，以及偏差 D1。
- **補充標記：** `DIL_CONSISTENT` 記為 **`LABEL_DERIVED_POST_RUN_FROM_PRESEALED_RULE`**。
- **意義：** runner 沒有直接輸出這個標籤，標籤是執行後依協定 §4 已封存的規則，從 `p11sc_summary.json` 判讀出來的。**沒有選新的門檻。**
- **依據的三項預測：**
  - POINT／SP 的 M1 +0.009934 [0.0038, 0.0168]；
  - SHORT／SP 的 M1 +0.098351 [0.0698, 0.1262]；
  - LONG／SP 的 VUS −0.040376 [−0.0542, −0.0274]。

## E3：`FUSION_BASELINE_RETAINED` 的意義

- **原文位置：** §0 的「三個單一尺度在 11 組等權平均上都不優於 FULL」。
- **應讀作：** 「沒有任何單一尺度在 P1 上整體改善 FULL，所以**選擇維持** FULL 作為固定 11 組等權的工程與研究基準」。
- **這不代表：**
  - FULL 顯著優於 P_ONLY 或 L_ONLY：P_ONLY 的 raw CI 排除 0，但 Holm-3 後 NS；L_ONLY 的 CI 跨 0；
  - FULL 在每個 benchmark 都最優：Yahoo4 的 SP 為 +0.0502，NAB5 的 SL 為 +0.0511；
  - 統計等效：**absence of a global improvement ≠ statistical equivalence**。

## E4：§2 表 P1 列的單一比較標籤

- **原文位置：** §2 表 P1_equal11 列，SP 標為「HARM」。
- **說明：** 這是未經多重比較校正的單一比較標籤。Holm-3 後，SP 為 **NS**（p_holm 0.0576）。正式判定以 §0 為準；§2 下方的說明已有此句，這裡再明確標出。

## E5：「四臂」的範圍

- **原文用詞：** 協定、Issue #69 與結果文件寫的都是「四臂：FULL、P_ONLY、L_ONLY、M_ONLY」，即 **FULL 加三個單尺度臂**，沒有寫成「四個單尺度臂」。
- **補充：** 兩兩組合（LM、LP、MP）**未測**。`sc_L`／`sc_M`／`sc_P` 已存，但依協定本輪不計算。
- **不得解讀為：** 「兩兩組合已被實驗否定」。依 Reviewer 第十四輪，這只是資源配置上不再優先。

## E6：判定依賴事前固定的匯總目標

- **原文位置：** §2。
- **補充：** SP 在 P1 為 −0.0119，在來源等權為 −0.0122，但在序列加權為 **+0.0283**，因為 Yahoo A2–A4 共 300 條序列占多數（原文 §2 已述）。
- **結論：** 判定嚴格依賴事前固定的 aggregation target（11 組等權）。Yahoo4 +0.0502 vs NAB5 −0.0525、NASA2 −0.0344，表示**不是每個來源都偏好 FULL**。

## E7：§8 第 4 點的措辭

- **原文：** 「唯一穩定的改善仍是 OEWK」。
- **改為：** 「唯一可重現的 benchmark 增量是 OEWK − FIXED = +0.0681（Paper11-C dOEWK，MA-P0 R5 逐位元相同）」。附帶三個限制：
  - 它是已讀資料上的探索性結果，**不是 11/11**（6 GAIN／5 INCONCLUSIVE）；
  - 它的成分（all-pairs、排除重疊）都有先例；
  - 它不構成原創演算法貢獻。
- **原文：** 「論文主線可收斂為……」只是提議；主線由 Owner 決定（見 `research/paper/PAPER11_THREE_TRACKS_SYNTHESIS.md` §6）。

## E8：證據範圍

- 本輪是 11 組已讀資料上的 `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`。
- Yahoo 與 NAB／NASA 的有利、不利結果，以及序列加權下的反向結果，一律保留。
- **不得宣稱**跨家族泛化，也不得宣稱新的融合演算法。

## 未更正（保留原文）

- §1 的 gate／parity、§2 的全部數值、§4 的分層數值、§5b′ 的 ρ 數值、§6 的 F1-max：都不變。
- 偏差 D1、D2 照舊；E2 是 D1 的正式標記，不是新的偏差。
