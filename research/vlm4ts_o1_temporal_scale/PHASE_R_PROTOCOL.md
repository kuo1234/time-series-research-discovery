# Phase R 協定草案：論文時期 ViT4TS 的單一精確設定重現

**狀態：`DRAFT_NOT_AUTHORIZED`。** 本檔只在 Issue #20 的 Reviewer 要求下事先凍結設定與閘門；**沒有授權**任何下載、CLIP forward 或 GPU。正式執行前須：(1) owner 另行授權；(2) 確認 Yahoo S5 使用權；(3) 把本檔與 [phase_r_config.json](phase_r_config.json) 的最終版本 push 成封存 commit，並在 #20 回報 SHA。之後才能讀資料或跑模型。

## 1. 為什麼只重現一種設定

論文文字、論文時期程式碼與 HEAD 是三種不同設定（D1–D3、D5，見 [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md)）：

| 來源 | 骨幹／權重 | 窗口 | 影像 | 尺度融合 |
|---|---|---|---|---|
| 論文文字（arXiv v2） | ViT-B/16 + LAION-400M | 224 點，stride 56 | 224 px | harmonic（宣稱） |
| 論文時期 `0be0fc5`（2025-11-08） | ViT-B-16-plus-240 + `laion400m_e31` | 240 點，stride 60 | 240 px | 算術平均 /3 |
| HEAD `8ab8c16`（2026-02-13） | ViT-B-16 + `openai` | runner 240 點 | 224 px | 算術平均 /3 |

Phase R **只重現 `0be0fc5`**。理由：它是 arXiv v2 之前最後一個 commit，最可能產生論文表格；可執行；1 點 = 1 像素欄。論文文字的 224 設定不在 Phase R，之後任何比較也不能把跨設定的差異歸因於時間尺度。

## 2. 設定（完整欄位見 JSON）

- 前處理：整條序列線性 detrend，再全域 min-max 到 [0,1]。
- 繪圖：240×240 px、dpi 100、黑線 `linewidth=1`、`marker='*'`、`markersize=2`、`ylim=(0,1)`、只做 `ToTensor`。
- 模型：`ViT-B-16-plus-240` / `laion400m_e31`、patch 16、float32、無梯度。checkpoint SHA-256 在取得時記錄。
- Memory：每 patch 位置對該序列所有窗口取 median（含被評分窗口），以 universal cross-patch min cosine distance 評分。
- 尺度：48/32 px 池化，與 patch 尺度做算術平均，再雙線性上採樣。
- 聚合：每欄取前 25% 列的平均，重疊窗口平均，`align_anomaly_vector` 對齊。
- 閾值：EWMA（span = max(1, ⌊0.01T⌋)）後取 mean + z(1−α)·std，α ∈ {0.1, 0.01, 0.001}，padding 0。
- DataLoader：`batch_size=20, shuffle=True`，未設 seed。median 與順序無關，分數依 `window_id` 排回；理論上只剩浮點批次差異，實際差異會記錄。

## 3. 資料與參照值

| Orion 資料集 | 訊號數 | 事件數 | 角色 | 論文 ViT4TS F1（α=0.1 / 0.01 / 0.001） | F1-max（Table 1） |
|---|---:|---:|---|---|---:|
| `YAHOOA3` | 100 | 939 | 主要：點異常 | 0.614 / 0.449 / 0.329 | 0.614 |
| `artificialWithAnomaly` | 6 | 6 | 長事件；E1b 缺口最大 | 0.260 / 0.545 / 0.286 | 0.545 |
| `realAdExchange` | 5 | 11 | 長事件 | 0.400 / 0.615 / 0.353 | 0.615 |

參照值是論文表格的 3 位小數值（[解析檔](evidence/vlm4ts_paper_f1_per_alpha_parsed.csv)）。NAB 兩個資料集只有 6 與 5 條序列，變異大，所以只當重現與 E1 檢查，不當效果證據。

## 4. 評估器

- **主要（gate 用）**：`0be0fc5` 的 `evaluation_utils.window_wise_metrics`，每個 α 跨訊號加總 TP/FP/FN（pooled），F1-max 取 α 的最大值。這與論文 Table 1 的定義一致（審計以 132 格核對）。
- **描述性（不影響 gate）**：Orion 公開入口 `contextual_confusion_matrix(weighted=False)`（`sintel-dev/Orion@10b76ac`），每個 α 跨訊號加總 tp/fp/fn。兩者的差距就是 E1 在實際預測上的大小，也用來核對 [E1b](evidence/e1_published_f1max_per_truth_bound.csv) 的上界推論。
- 另外記錄每個真實事件被幾段預測覆蓋、各段長度。

## 5. 閘門（預先固定）

- **`R_REPRODUCED`**：三個資料集**各自**滿足 |F1-max（主要評估器）− 論文 F1-max| ≤ 0.05。
- **`R_REPRO_GAP_STOP`**：有效執行下，任一資料集超過 0.05。此時停在重現，不進 G1，也不調參去追論文數字。
- **`R_DATA_OR_LICENSE_BLOCKED`**：任一情況成立即判：
  - Yahoo S5 使用權未經 owner 確認；
  - 序列或 checkpoint 取不到，或無法記錄 SHA-256；
  - 訊號數或事件數與論文 Table 4 不符；
  - 程式需要 `allowed_patches` 以外的修改。
- 每個 α 的差距、Orion 計數結果與碎片統計都只作描述，不改 gate。

## 6. 資源上限（提案）

- 預估約 6,000 次影像編碼（memory pass + scoring pass）；序列長度為估計值。上限 8,000 次、牆鐘 3 小時。
- 單一 backend：本機 CPU。更換 backend 須事先 push amendment。
- 0 VLM 呼叫、0 訓練、0 付費 API。
- 若獲授權，下載僅限：111 條訊號 CSV、`anomalies.csv`、上述 checkpoint，全部記錄 SHA-256。這些檔案、上游程式碼與 checkpoint 都**不提交**。

## 7. 授權前提

1. **Yahoo S5**：屬 Yahoo Webscope 授權。Orion 的公開 bucket 有提供，但不代表本專案有使用權；需 owner 確認。若不能用，`YAHOOA3` 這個主要證據來源就無法重現，依規則判 `R_DATA_OR_LICENSE_BLOCKED`，不改用他處 mirror。
2. **上游程式碼**：VLM4TS 無 LICENSE 檔（README 宣稱 MIT），只做本機研究執行，不重新散布。
3. **NAB 資料**授權：取得時另行記錄。

## 8. 這份協定不做的事

不比較時間尺度（那是 G1，另案授權，見 [G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md)），不跑 all-pairs memory（上游未釋出，只列「可行性待證」，不擋 Phase R），不呼叫 VLM，不碰 HEAD 或論文文字的 224 設定。
