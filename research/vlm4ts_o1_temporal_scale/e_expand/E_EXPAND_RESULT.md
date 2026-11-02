# E-EXPAND 結果：原論文 11 組中重現 10 組；未找到 ViT4TS 勝過所有非視覺基線的分層（Q1_NONE）

- 協定：[E_EXPAND_PROTOCOL.md](E_EXPAND_PROTOCOL.md)（4eaf84c）。修正說明：
  - [Amendment 1](E_EXPAND_AMENDMENT_1.md)：下載方式；
  - [Amendment 2](E_EXPAND_AMENDMENT_2.md)：我寫的 prepare bug；
  - [Amendment 3](E_EXPAND_AMENDMENT_3.md)：上游 O(n²) 中位數改為快取，輸出逐位元相同。
  - 三者都發生在評分之前或評分過程中，判定規則沒有改。
- 執行：
  - kuo job `0490af2e`：prepare、渲染、P 評分；在 X 評分前因 O(n²) 問題取消。
  - kuo job `a8638a2d`：EQUIV/PARITY gate、X 評分、基線、TSFM、metrics，wall 25,212 s。
- 事後檢查 PH1：`ex_posthoc_s240.py`，在執行前 commit（d522a1f），屬探索性。
- 結果檔：`results/`（預登記）、`results/posthoc_ph1/`（事後）。

![summary](results/e_expand_summary.png)

## 1. 技術 gate：全數通過

| 項目 | 結果 |
|---|---|
| 資料 | P：A1 67 條／178 個事件／94,866 點、A2 100／200／142,100、MSL 27／36／132,046、SMAP 53／67／562,800，**與論文 Table 4 完全一致**（無 flag）。X：188 條、135,853 個窗口，沒有被長度規則排除的序列 |
| PARITY | uncached 與 cached 兩種路徑對 Phase R 的 max\|Δ\| 都是 8.4e-8、4.9e-8 ✓ |
| EQUIV（Amendment 3） | 5 條 P 序列，cached 與 uncached 的 max\|Δ\| = **0.0**（ORIG、FIXED、PONLY） ✓ |
| 基線 | 8 個 CPU 基線在 P、X 上沒有失敗；CHRONOS、TIMESFM 沒有 NOT_RUN ✓ |
| 未列入判定的部分 | metrics 依 `ex_sets` 的預設群組，也計算了 DEV（A3，100 條）。DEV 只是描述，不影響 X 的判定；表中的 DEV_Q2 顯示 NOT_ASSESSED，是因為 DEV 沒有基線 |

## 2. 預登記判定

| ID | 結果 | 判定 |
|---|---|---|
| **R1**（P） | ORIG repo F1-max：A1 0.6139（論文 0.614）、A2 0.8916（0.892）、MSL 0.5435（0.543）、SMAP 0.7259（0.726） | 4/4 `REPRODUCED` |
| **Q1**（X，主要） | 沒有任何受檢分層（ALL、SHORT n=40、LONG n=110、MIXED n=31；POINT n=7 不足 10 條，不檢驗）能讓 FIXED 在 Holm 校正後勝過**全部 10 個**基線 | **`Q1_NONE`** |
| Q2（X） | V − N = +0.0795 [0.0375, 0.1393]（族層級 cluster bootstrap） | `Q2_VISION_INCREMENT`，但 Q1 為 NONE，**只作描述** |

- 與 baseline 稽核合併：釋出程式碼在原論文 11 組中重現 **10 組**（差距 ≤ 0.0005），只有 A4 不符（0.442 vs 0.565；見 baseline_audit §1.3 的 change-point 標準化）。

## 3. 主要數字（描述）

X 的 macro VUS-PR（188 條；分層 n = POINT 7、SHORT 40、LONG 110、MIXED 31）：

| 方法 | X 全體 | POINT | SHORT | LONG | MIXED |
|---|---|---|---|---|---|
| **ViT4TS FIXED** | **0.459** | 0.343 | **0.360** | 0.442 | **0.672** |
| ViT4TS ORIG | 0.442 | 0.338 | 0.292 | 0.444 | 0.651 |
| ViT4TS PONLY | 0.394 | 0.359 | 0.370 | 0.335 | 0.646 |
| Sub-PCA | 0.334 | 0.320 | 0.044 | 0.420 | 0.410 |
| POLY | 0.285 | 0.307 | 0.189 | 0.258 | 0.500 |
| Matrix Profile | 0.260 | 0.249 | 0.174 | 0.294 | 0.253 |
| IForest | 0.257 | 0.262 | 0.022 | 0.325 | 0.321 |
| TimesFM-2.5 | 0.192 | **0.794** | 0.112 | 0.127 | 0.390 |
| Chronos-Bolt | 0.194 | 0.721 | 0.114 | 0.131 | 0.402 |
| \|diff\| | 0.175 | 0.631 | 0.104 | 0.116 | 0.376 |
| 融合 N（Chronos＋POLY） | 0.283 | 0.677 | 0.182 | 0.226 | 0.524 |
| 融合 V（N＋FIXED） | 0.362 | 0.552 | 0.304 | 0.306 | 0.593 |

- Q1 在 ALL 分層沒通過的比較：MP（+0.199，CI [−0.051, 0.509]）、Sub-PCA（+0.125，[−0.100, 0.338]）、IForest（+0.202，p = 0.020，但 Holm 校正後不顯著）。
- 原因是族間異質性大。FIXED 只在 12 族中的 4 族最好（WSD、IOPS、SMD、CATSv2），其他族的最佳方法分別是：
  - MP：UCR、MGAB、Power；
  - Sub-PCA：OPPORTUNITY、SWaT；
  - TimesFM：Stock；
  - ROLLMAD：TAO；
  - IForest：SED。
- 以序列計，FIXED 高於所有 10 個基線的比例是 35.6%（POINT 0%、SHORT 35%、LONG 32%、MIXED 58%）。
- FIXED − ORIG：X 上 AP +0.044 [0.004, 0.124]、VUS-PR +0.017 [−0.002, 0.061]；P 上 ΔAP 為 A1 +0.128、A2 +0.061、MSL +0.039、SMAP +0.002。
- P 的論文式 F1-max（repo 規則）：

| 方法 | A1 | A2 | MSL | SMAP |
|---|---|---|---|---|
| ORIG | 0.614 | 0.892 | 0.544 | 0.726 |
| FIXED | 0.638 | 0.886 | 0.525 | **0.735** |
| TimesFM-2.5 | **0.686** | **0.982** | 0.491 | 0.581 |
| Chronos-Bolt | 0.629 | 0.914 | 0.449 | 0.532 |
| Sub-PCA | 0.593 | 0.091 | **0.562** | 0.566 |
| POLY | 0.649 | 0.581 | 0.529 | 0.648 |

- P 的 macro VUS-PR：NASA 上 FIXED 最好（MSL 0.506、SMAP 0.568）；Yahoo 上 TSFM 最好（A1：TimesFM 0.601；A2：Chronos 0.950）。

## 4. 事後檢查 PH1（探索性）：平滑對照

把每個基線改用 240 點置中移動平均（與一個 ViT4TS 窗口的時間範圍相同），結果如下：

- 原始值方法大幅受益：TimesFM 0.192 → 0.315、Chronos 0.194 → 0.303、\|diff\| 0.175 → 0.277、STL 0.210 → 0.315、MP 0.260 → 0.315。Sub-PCA 與 POLY 略降（0.334 → 0.320、0.285 → 0.261）。
- FIXED（0.459）仍高於平滑後最好的基線 Sub-PCA_S240（0.320），差距 +0.139，CI [−0.093, 0.370]，**包含 0**。
- 對 10 個平滑基線做 Q1 式比較，在 Holm 校正下沒有任何分層通過。
- 依事先寫好的解讀規則：差距 > 0，但 CI 下界不 > 0，所以兩個結論都不成立。
  - **不能**說「X 上的領先完全來自時間範圍」；
  - 也**不能**說「領先在時間範圍對照下仍然成立」。
  - 時間範圍解釋了一部分差距：相對 TimesFM 的差距從 +0.267 縮小到 +0.144。

## 5. 解讀（我的判斷）

1. **重現**：Stage 1 釋出程式碼與論文表格高度一致（10/11 組）。不一致只在 A4，而且與論文描述但程式碼未實作的前處理有關。這是可以寫進論文的重現結論。
2. **「視覺特有機制」沒有通過預登記的嚴格檢驗**。Q1 要求在同一分層勝過所有 10 個基線，並以族層級推論；X 的族間異質性讓這個條件很難滿足。這個判定是事先設計的嚴格條件，不是「視覺沒用」的證據。
3. **但描述層面的訊號不弱**：
   - FIXED 在 X 上是最好的單一方法（0.459），在 SHORT 與 MIXED 分層的優勢最大；
   - 在 Web 服務與機器類的族（WSD、IOPS、SMD）上明顯領先；
   - 在 NASA 上 VUS-PR 也最好。
   - 弱點相當一致：點異常（Yahoo A1／A2、Stock、TAO）由 TSFM 主導；UCR、MGAB 由 MP 主導。
4. **時間範圍是主要的混淆因素**。平滑後 TSFM 的差距減半。若要宣稱視覺特徵帶來增量，下一個對照必須是**同時間範圍、同前處理的非視覺特徵**，例如把 ViT 的 CLIP 換成原始像素或原始值 patch，其他管線完全相同。這也正是 2026-10-27 稽核提出的「最重要缺失對照」。
5. **融合（R6）不是好方向**：V 雖然勝過 N，但低於 FIXED 單獨使用（0.362 vs 0.459）。rank-max 融合在長事件上會被尖峰型專家拉低。
6. **工程發現**：上游 `few_shot` 對每個查詢窗口重算整條序列的中位數，成本為 O(n²)，在長序列上不可用。快取之後輸出逐位元相同。論文宣稱的 CPU 可行性只適用於短序列。

## 6. 限制

- TimesFM 用 2.5 版（TSB-AD 用 1.0）；Chronos 用 Bolt-base 自實作；ARIMA 是 Orion AR(1)＋趨勢的閉式最小平方近似。
- VUS-PR 偏好平滑分數；PH1 只測了一種平滑變體。
- X 中有 4 族只有 1–2 條序列；族層級 bootstrap 在 12 族下的 CI 很寬。
- Stage 2（VLM4TS）不在範圍內。X 現在視為已讀；Z（85 條）仍未讀。
