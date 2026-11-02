# S2 診斷協定：候選層級的可區分性（CPU-only，score-only）

**狀態：`S2_SEALED`（封存 19055d1），已執行一次，結果為 `S2_NOT_IDENTIFIABLE_STOP`，見 [S2_RESULT.md](S2_RESULT.md)。** 依據 Reviewer 6393386729 的 `S2_CANDIDATE_DISCRIMINABILITY_CPU`（只授權文件與一次有界的 score-only CPU 診斷）。本協定與 [s2_harness.py](s2_harness.py) 在執行前封存（§7），之後只執行**一次**。

- **範圍**：沒有模型 forward、訓練、GPU 或 VLM，不碰 A4 與新 NAB 子集，也不使用 G1 confirm80。
- **讀取的資料**：只讀既有分數與 P0 的 sparse cache（5 條）。

## 1. 問題，以及我是否認為應該直接 STOP

**問題**：在同一組 coarse top-K 候選中，是否存在不看標籤、就能預測「細看這個候選會提高真實定位、又不增加誤報」的候選層級訊號？

**能否用既有分析直接判 STOP？我的判斷是不能。**
- P1 的寬度 gate 從未觸發（操作化失敗）；FC 與 S1 都是對所有候選一體適用的規則。至今沒有任何分析在**候選層級**檢驗這個問題。
- 所以這個診斷有增量。它也能區分兩種情況：「表示層本身沒有可用訊號」，或「融合器不知道何時該相信細尺度」。

**先行技術**：
- Jitkrittum et al.（NeurIPS 2023）〈When Does Confidence-Based Cascade Deferral Suffice?〉：用依賴標籤的 oracle deferral 作為天花板，並指出在「下游模型是專家」或「標籤有雜訊」時，以置信度決定 deferral 會失效，post-hoc 規則可能較好。
- 本診斷就套用這個框架：coarse 分數高低對應「置信度型 deferral」（特徵 `ccon`），其他特徵必須提供超出置信度的資訊。
- 影像異常偵測中的 coarse-to-fine 精修（例如 AnoRefiner，arXiv 2511.22595）與 cascade patch retrieval，都是對所有區域一體精修，沒有逐候選決定是否精修。

## 2. 單位、資料與分數

- **單位**：每條序列的 K=10 個候選窗，與 G2-P1／FC／S1 相同。
- **資料**：A3 pilot20、NAB Art 6 條、NAB AdEx 5 條。
- **細分數**：
  - CF：G1 全窗、full memory 的 w28 分數，取候選範圍內的值，標記為 `FULL_MEMORY_COUNTERFACTUAL`。
  - SP：A3 TS2／4／5／13／23 的真實 sparse（m=12），由 P0 cache 計算；n=5，只作描述。
- **警示路徑**：固定為現行做法，即 REP 取代式合併（moment matching 在被細看點的聯集上計算）、上游 EWMA（span = ⌊0.01T⌋），以及上游的 `compute_detection_intervals`，α 固定為 0.01（不依標籤挑選）。

## 3. 計算

1. **全列舉**：每條序列的 2¹⁰ = 1,024 種細看子集，各自計算 Orion unweighted TP／FP／FN、事件 F1、M2'（EWMA 分數的 point AUPRC）與事件點覆蓋率。
2. **oracle（使用標籤，不可部署，絕不作為方法成績）**：
   - 天花板：每條序列選事件 F1 最高的子集（平手時取 M2' 較高、細看數較少者），以及 M2' 最高的子集，再彙總計算。
   - 每個候選的精確 Shapley 值：φ_F1、φ_M2、φ_FP。φ_F1 > 0 代表「細看這個候選有幫助」，作為診斷的目標標籤。
   - **注意**：從 1,024 個子集中逐序列挑最佳，天花板會因多重選擇而偏樂觀。它只是必要條件。
3. **label-blind 特徵**（只用分數，方向事先固定，不依結果調整）：

   | 特徵 | 定義 | 方向 | 理由 |
   |---|---|---|---|
   | agree | 候選範圍內 s_A 與 f 的 Spearman 相關 | + | 細尺度確認 coarse 的位置，細看只是收窄 |
   | fcon | 細尺度峰對比 (max f − median f)/MAD f | + | 有明確細峰，較可能是點異常 |
   | ccon | coarse 置信度 (範圍內 max s_A − median s_A)/MAD s_A | + | **置信度型 deferral 基線** |
   | extent | 包含範圍內 argmax s_A 的「s_A > mean+2std」連續段長度 | − | 長的高分段可能是長事件，不宜細看 |
   | shift | 範圍內 argmax f 與 argmax s_A 的距離（點） | − | 位置一致代表細尺度可信 |

4. **檢驗**：
   - **可區分性**：以 φ_F1 的正負為標籤（排除 φ = 0），計算各特徵（乘上方向）的 AUC。null 分布是在每條序列內打亂特徵值 2,000 次，取 |AUC − 0.5| 的雙尾 p。另以 φ_M2 為標籤作次要檢驗。
   - **選擇規則**：每條序列只細看特徵值 ≥ 該序列 10 個候選中位數的候選，再與「同樣大小的隨機子集」比較（每條序列抽 2,000 次，種子 20261025），也與全部細看、全部不細看比較。
   - **分組**：A3、Art、AdEx 分開報告，另報 NAB 合計、全部 CF 合計，以及 SP（5 條）。

## 4. 判定（預登記）

- **天花板 gate**：在 A3 與 NAB 合計上，ORACLE_F1 的 pooled F1 − max(全不細看, 全細看) 都 ≥ 0.05。
- **可區分 gate**：至少有一個特徵同時滿足下列三項：
  1. 在全部 CF 候選上，以 φ_F1 為標籤，置換檢定 p < 0.01（5 個特徵的 Bonferroni 校正），且 AUC > 0.5（方向與事先固定的一致）。
  2. 在 A3 上，中位數規則的 pooled F1 − 隨機同大小平均 ≥ 0.02。
  3. 在 NAB 合計上，同樣 ≥ 0.02。

| 判定 | 條件 | 處置 |
|---|---|---|
| **`S2_NOT_IDENTIFIABLE_STOP`** | 天花板 gate 不成立，或沒有特徵通過可區分 gate | 停止選擇性細看這條路線，不開新 GPU；回到其他研究主線審題 |
| **`S2_CONFIDENCE_DEFERRAL_ONLY`** | 只有 ccon 通過 | 置信度型 deferral 就夠了，等同把 K 縮小，不是新機制 |
| **`S2_DISCRIMINABLE:X`** | 有非置信度的特徵 X 通過 | 提交結果，並提出一個事先可否證的候選層級方法假設供審查；不自動執行模型或 A4 |

## 5. 限制

- A3 只有 20 條、NAB 只有 11 條，都是探索集，不是 confirm。
- CF 不是真實同預算的 sparse 推論，SP 只有 5 條。
- 每條序列的事件 F1 是離散值，很多候選的 φ_F1 可能是 0；會報告標籤的正、負、零分布。
- 結論只限這 5 個特徵、REP+E16 的警示路徑、α = 0.01。

## 7. 封存資訊

- harness SHA-256：`84620deee40936566e90dffca91f4ce4cdcf7bb8925efa62bde8b0bfb584c930`。執行時另需 `s1_harness.py`（7d5a246f…）、`g2_fc_harness.py`（b236faa9…）、`g2_p0_harness.py`（8f66b96a…），一併核對。
- preflight：[results_preflight/s2_preflight.json](results_preflight/s2_preflight.json)。36 個工作（31 條 CF 加 5 條 SP）全部通過：K=10、細分數形狀為 10×28、特徵皆為有限值。沒有計算任何指標。
