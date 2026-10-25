# S1 協定：短窗分數 → 穩定警示（CPU-only pilot）

**狀態：`S1_SEALED`（封存 47b269d），已執行一次，結果為 `S1_NO_NOVEL_METHOD`，見 [S1_RESULT.md](S1_RESULT.md)。** 依據 Reviewer 6393066665（`S1_CPU_PILOT_AUTHORIZED`）。本協定與 [s1_harness.py](s1_harness.py) 在執行前封存（commit 與 SHA 見 §8），之後只執行**一次**。

- **範圍**：沒有模型 forward、下載、訓練或 VLM，不碰 A4 與新 NAB 子集，也不使用 G1 confirm80。
- **讀取的資料**：只讀 kuo 上既有的 Phase R w240 分數、G1 全窗 w28 分數、P0 的真實 embedding cache（5 條）。不上傳原始資料、標籤、逐點分數或 checkpoint。
- **既有判定**：G2-P1／FC 的 STOP 不撤回，O1 稽核的結論不變。

## 1. 問題與我對它的判斷

**問題**：同一批凍結的 ViT4TS／CLIP 分數，局部細看的 raw AUPRC 增益，為何在重疊聚合、sparse 插入、EWMA 與閾值之後流失？

**我的機制分析**：
- 上游的 EWMA（span = ⌊0.01T⌋，A3 上為 16）是線性濾波，對不同寬度的峰影響差很多：
  - 單點尖峰的平滑後峰高約為原本的 2/(16+1) ≈ 0.12 倍。
  - 30–40 點寬的 coarse 峰幾乎不受影響。
- 局部細看把窄峰插進寬峰的背景中。平滑後，真正的窄峰輸給其他地方寬的假峰，這與 O1 稽核 §C 的觀察一致：EWMA 讓 w28 事件落在前 1% 的比例從 0.542 降到 0.235，局部插入的 M2 甚至低於 coarse。
- 現行的「取代式 + moment matching」對齊的是候選區的平均數與標準差，**沒有保留 coarse 證據的總量**。

**候選機制 H-CON（證據守恆的細看）**：coarse 決定一個候選窗裡**有多少**證據（基線以上的超額總量），細尺度只決定證據**放在哪裡**。
- 點異常：細分數有峰，證據集中在峰上。因為 EWMA 是線性的，總量相同時，集中的證據平滑後峰高約為均勻分布的 3.4 倍（span 16、28 點窗的解析計算）。
- 長事件：細分數平坦，證據保持均勻，結果約等於 coarse，所以不應造成傷害。

**可否證的預測**：H-CON 在 A3 的警示指標（M2'、固定 α 的 Orion F1）上勝過所有 naive 對照，同時不在 NAB 上造成傷害。

## 2. 先行技術與最強反論

**最相近的先例**：
1. **COGNOS**（ICML 2026，arXiv 2511.06894）：Adaptive Residual Kalman Smoother 加上 circuit breaker，平時強平滑，偵測到結構斷裂時切換成追蹤模式。它與「保住尖峰、不破壞長事件」同一個目標，但需要訓練時讓殘差接近白噪音，而且長事件時分數會衰減。
2. **RATFM**（arXiv 2506.02081）用簡單移動平均做分數後處理；**TSI-GAN** 用 Hodrick–Prescott filter。兩者都是固定平滑，正是本 pilot 要對照的那一類做法。
3. **經典多尺度 scan statistic**：對多個窗寬各自標準化後取最大值。這是最強的 naive 後處理基線，也就是本協定的 C2。
4. **證據守恆的概念先例**：遙測影像的 pan-sharpening（例如 Brovey transform），用高解析度影像重新分配低解析度的強度並保留總量。所以 H-CON 在概念上**不是全新**；新穎性最多是「把守恆式重分配用在 VLM／ViT 異常分數的 coarse-to-fine cascade 上，以解決平滑造成的偏差」。
5. 評估方面參考 UCR Anomaly Archive 的 2026 評估指南（Intelligent Systems with Applications 31, 200717）。

**最強反論（作者自己寫）**：
1. **純工程改善的可能**：若單純調短 EWMA span、不平滑，或 scan statistic 就能達到同樣效果，那 H-CON 只是工程改善，不夠作為碩論的機制貢獻。所以 C1 必須同時勝過這些 naive 對照。
2. **FP 放大**：候選窗是 coarse 分數最高的區域。若其中有假候選（coarse 誤判），證據集中後平滑峰更高，FP 可能上升。這由 G4 與 NAB 的 FP guardrail 檢查。
3. **NAB 長事件內部的雜訊集中**：長事件內細分數若有雜訊峰，證據可能集中到雜訊上，事件內大部分點的分數下降，M2 降低。這由 G3 檢查。
4. **counterfactual 的限制**：CF 用的是 G1 全窗、全 memory 的 w28 分數，含 4 窗重疊縫合，與真實 sparse 推論不同。真實 sparse 只有 5 條 A3（G5）。NAB 只有 counterfactual，一律標記 `FULL_MEMORY_COUNTERFACTUAL`。
5. **樣本與資料汙染**：資料少（A3 20 條、NAB 11 條），而且都在探索集內。任何 PASS 都只代表值得設計 confirm（A4、未讀 NAB，需另行授權）。

## 3. 資料與分數來源

| 集合 | 序列 | 細分數來源 |
|---|---|---|
| A3 pilot20 | G1 pilot 的 20 條 | CF；其中 TS2／4／5／13／23 另有真實 sparse（SP） |
| NAB | Art 6 條、AdEx 5 條 | 只有 CF（`FULL_MEMORY_COUNTERFACTUAL`） |

- **候選**：K=10，與 G2-P1／FC 相同（`fc.candidates`）。
- **SP 的 memory**：m=12，依 FC harness 的規則（`fc.memory_positions`）；分數用 cols 對應方式（`fc.cols_plain`）。
- **影像編碼成本**：所有合併方式都使用同一組 K 個候選窗的細分數，也就是同一個 sparse cascade 預算（cache 下為 nA + m + K，A3 上 47/25 = 1.88×）。本 pilot 的實際新增編碼為 0 次。

## 4. 比較臂（全部預先固定，不調參）

**合併方式**（只改變候選窗內的分數，窗外一律是 coarse s_A）：
- REP：取代式，細分數對齊 s_A 的平均數與標準差（現行做法）。
- MAX：max(s_A, 對齊後的細分數)。
- CON：證據守恆。b = median(s_A)，e = max(s_A − b, 0)。每個候選窗 S 的總量 M = Σ_S e；q = f_S − min_S f_S（若 Σq = 0 則取均勻分布）；h_S = b + M·q/Σq。
- COARSE：只用 coarse；FULLB：w28 全窗（9.48×，品質參考）。

**後處理**（得到警示分數 a(t)；偵測規則為 a > mean(a) + z_α·std(a) 的連續區間）：
- E16：上游 EWMA，span = ⌊0.01T⌋，偵測走上游的 `compute_detection_intervals(smoothing=True)`。
- RAW：不平滑。
- E7：EWMA，span 7（細窗步長）。
- SCAN：a = max_w (MA_w − mean)/std，MA_w 為置中的移動平均，w ∈ {1, 7, 29, 61, 241}（點、細窗步長、細窗長、coarse 步長、coarse 窗長）。

**分組**：
- 候選：**C1 = CON+E16**、**C2 = REP+SCAN**、**C3 = CON+SCAN**。
- naive 對照 N：COARSE+E16、REP+E16（現行做法）、REP+RAW、REP+E7、MAX+E16。
- 參考（不同預算）：FULLB+E16。
- 其他合併 × 後處理組合只作描述，不進判定。

## 5. 指標（依序報告）

1. M1：合併後 raw 分數的 point AUPRC。
2. M2'：警示分數 a 的 point AUPRC。
3. 固定 α 下的 Orion unweighted 事件 TP／FP／FN、P／R／F1、每條序列的 FP。α ∈ {0.1, 0.01, 0.001}，**主判定固定為 α = 0.01**，所有資料集共用、不依標籤挑選。
4. 事件 AUC 與事件落在前 1% 的比例（A3 以單點計；NAB 以完整標籤窗計）；NAB 另報區間覆蓋率（事件點落在偵測區間內的比例）。
5. 逐序列的配對差、正向序列數，以及去掉 TS5 後的平均差。
6. 每條序列的額外 CPU 時間；影像編碼 0 次。

**不使用** repo 的重複 TP 計數，也不使用 oracle 0.862 作判定。

## 6. 判定（預登記；每個候選 X 分別判定）

| gate | 條件 |
|---|---|
| G1（A3 增益） | A3 CF：F1@0.01(X) − max_{n∈N} F1@0.01(n) ≥ 0.02，**且** M2'(X) − max_{n∈N} M2'(n) ≥ 0.02 |
| G2（不被 TS5 主導） | 相對於 M2' 最高的對照 n*，逐序列 M2' 差為正的序列 ≥ 12/20，**且**去掉 TS5 後的平均差 > 0 |
| G3（NAB guardrail，CF） | M2'(X) ≥ M2'(COARSE+E16) − 0.02，**且**覆蓋率@0.01 ≥ coarse − 0.05，**且** FP@0.01 ≤ max(1.2 × FP_coarse, FP_coarse + 2) |
| G4（A3 FP guardrail） | FP@0.01(X) ≤ 1.2 × FP@0.01（F1 最高的對照） |
| G5（真實 sparse 方向一致） | A3 的 5 條 SP：M2'(X) − M2'(SP 對照中 M2' 最高者) > 0 |

**判定與處置**：
- **`S1_CANDIDATE_PASS:X`**：X 通過全部 gate。只代表值得設計 confirm，不代表新穎或可部署。
  - 若通過的只有 C2，就屬於經典後處理，歸類為**工程改善**，不宣稱機制貢獻。
  - 若 C1 或 C3 通過，才支持 H-CON。
- **`S1_NO_NOVEL_METHOD`**：沒有候選通過。坦白停止，不追加變體、不調參數、不換指標、不延伸 GPU。
- **`S1_TECH_FAIL`**：preflight 失敗、分數非有限值，或執行錯誤。

## 7. 探索與 confirm 的邊界

本 pilot 全部使用探索資料。若有候選 PASS，confirm 必須使用未讀的 Yahoo A4（點異常）與未讀 NAB 子集（長事件），而且合併與後處理的定義全部凍結；A4 的使用權需 owner 另行確認。需要真實 sparse 的 NAB 推論，或任何 GPU 時，都必須先提出最小授權申請。

## 8. 封存資訊

- harness SHA-256：`7d5a246f3976557db631fde8065952925e960235fb5beed5f11d4769c9fa7d79`（另需 `g2/g2_fc_harness.py` b236faa9… 與 `g2/g2_p0_harness.py` 8f66b96a…，執行時一併核對）。封存 commit 為提交本檔的 commit。
- preflight 結果：[results_preflight/s1_preflight.json](results_preflight/s1_preflight.json)，31 條序列全數通過（有限值、K=10、三種合併與 SCAN 皆有限、5 條真實 sparse 形狀為 10×28）。
- 已執行的唯一動作是 preflight：只輸出形狀、有限性與候選數，沒有計算任何指標。
