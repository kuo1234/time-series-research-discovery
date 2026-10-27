# Phase R 結果：`R_REPRODUCED`

- **封存協定**：[PHASE_R_PROTOCOL.md](../../PHASE_R_PROTOCOL.md) §1–§10，commit `e28a53efd969283211925efaeb3d0b6c245da4cd`（Amendment 1 為 `e2601a3`，Amendment 2 為 `e28a53e`）。
- **執行環境**：kuo NVIDIA GB10，CUDA float32，2026-10-24 執行，牆鐘 800 秒。
- **工作量**：6,000 次影像編碼（2,500 + 384 + 116 個窗口 × 2 pass），0 VLM、0 訓練。
- **資料**：Yahoo Webscope S5 A3（Yahoo Research，官方 Hugging Face release `02e7302`）；NAB `artificialWithAnomaly`、`realAdExchange`（Orion 公開 bucket）。
- **本目錄只放彙總的衍生結果**，不含原始序列、標籤或逐訊號分數。

## 1. 閘門（主要評估器 = 0be0fc5 `window_wise_metrics`，pooled，F1-max 取 α 的最大值）

| 資料集 | F1-max（重現） | 論文 Table 1 | Δ | 容差 0.05 |
|---|---:|---:|---:|:--:|
| YAHOOA3 | 0.6141（α=0.1） | 0.614 | +0.0001 | ✓ |
| artificialWithAnomaly | 0.5455（α=0.01） | 0.545 | +0.0005 | ✓ |
| realAdExchange | 0.6154（α=0.01） | 0.615 | +0.0004 | ✓ |

**九個資料集 × α 格**，與論文 Tables 13–15 的差距都 ≤ 0.0005，也就是四捨五入到 3 位小數後完全一致（[逐格](phase_r_per_alpha.csv)）。

其他檢查：
- preflight 19/19 PASS（[摘要](preflight_summary.json)）；
- 111/111 條訊號都產生分數檔，`Processing failed` 出現 0 次；
- evaluate 腳本用上游函式重算的 TP/FP/FN 與上游 global JSON 完全一致（mismatch 0 格）。

## 2. E1（描述性，不影響閘門）：真實預測上的 TP 計數膨脹

E1b 只靠論文表格的整數一致性做預測。在真實 run 上，它的預測逐格兌現（[對照表](e1b_prediction_vs_observed.csv)）：

| 資料集 | α | E1b：最少多算的 TP | 實測 repo TP − Orion tp | E1b：每真值 F1 上界 | 實測 Orion unweighted F1 | repo F1 |
|---|---|---:|---:|---:|---:|---:|
| Art | 0.1 | 5 | 5 | 0.149 | 0.1493 | 0.2597 |
| Art | 0.01 | 1 | 1 | 0.444 | 0.4444 | 0.5455 |
| AdEx | 0.01 | 1 | 1 | 0.583 | 0.5833 | 0.6154 |
| 其餘 6 格 | | 0 | 0 | ＝ repo F1 | ＝ repo F1 | |

- 膨脹完全來自**一個真實事件被多段偵測覆蓋**（[碎片統計](phase_r_fragmentation.csv)）：
  - Art α=0.1：6 個事件中有 2 個被 2 段以上覆蓋，最多 4 段；
  - Art α=0.01 與 AdEx α=0.01：各有 1 個事件被 2 段覆蓋。
- Yahoo A3 在三個 α 下都是 0 個事件被拆段，與 E1 toy 的「點事件不會膨脹」一致。
- 改以每個真值只算一次計算後，F1-max 變為：Art 0.545→0.444（−0.101）、AdEx 0.615→0.583（−0.032），A3 不變。

## 3. 這個結果允許什麼、不允許什麼

- **允許**：論文時期的 ViT4TS 設定（`0be0fc5` CLI 實際值 + B1/B2/B6 中性修補 + B3 啟動目錄）可以在這三個資料集上被精確重現。之後的 G1 可以用這個 run 當基準設定。
- **不允許**：
  - 這不是時間尺度的證據。G1、G2 仍未授權，需要另外申請。
  - NAB 兩個資料集只有 6 條與 5 條序列，只當重現與 E1 檢查用。
  - 在其他資料集（MSL、SMAP、AWS 等），E1b 的判定仍然是條件式推論，這次 run 沒有驗證。
- **已知偏差**（見協定 §9.1、§10）：
  - numpy 1.26.4 與 torch 2.13 都沒有對齊論文當時的版本；
  - checkpoint 用的是 safetensors 容器。
  - 9/9 格吻合，顯示這些偏差在 3 位小數下沒有可見影響。
