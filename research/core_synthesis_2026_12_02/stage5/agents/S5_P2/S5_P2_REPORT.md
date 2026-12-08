# S5-P2 預檢報告：取樣單位待釐清，尚未實作／執行

【事實】已確認預登記 `stage5/PREREG_S5_P2.md` 已提交（commit `5a74efb`）。本次僅用 DEV-A 的 289 條清單與 `stage4/data_manifests/dev_series_v1.csv` 的 `event_count` 做取樣單位稽核；以序列名對應 `id`（移除 `TSBADU::` 前綴）。沒有讀 DEV-B 標籤，也沒有產生任何 P2 OOF 數字。

## 發現

- DEV-A 為 289 條序列、222 個唯一來源 `group` ID。
- 按唯一來源 `group` ID 計算，含單事件序列的 group membership 為 31，含多事件序列（`event_count >= 2`）的 membership 為 192；一個 group 可同時屬兩類。
- 混合 group 是 `G520d60c9514c`：同一來源 group 的序列同時有 `event_count=1` 與 `event_count>=2`，且跨 UCR、MULTI strata。
- **31／193 恰好是按 `(group, stratum, event type)` 去重後的 membership 數，不是唯一來源 group ID 的數量。**其 strata 切分為 UCR：單 18／多 1；MULTI：多 185；NONUCR：單 13／多 7。跨 strata 的 group 因此會重複計入。

證據：`checks/dev_a_group_event_type_audit.csv`、`checks/regime_group_audit_summary.json`。

## 阻擋原因

【推論】P2 預登記要求以「訓練組」作為等權單位並讓單／多事件各占 50% 權重；P1 的訓練組是全域來源 `group` ID。按該單位實際得到 31／192 個類別 membership，且 `G520d60c9514c` 同時在兩類；要得到使用者提供的 31／193，需改按 `(group, stratum)` 計權，這會將同一來源 group 重複計權，與 P1 的 group 單位不同。將混合 group 強制指定到單一類也會改變預期類別數。

因此在明確取樣單位與混合 group 的處理方式前，**停止於預檢**：沒有建立 P2 模型程式、沒有跑形狀／rank／50-50 測試或 smoke、沒有訓練／評估，也沒有讀取 DEV-B 標籤。DEV-B 清單與 grid 檔案存在性雖已確認，但未使用其標籤或分數。

請確認應採哪個已預登記的權重單位，以及混合 group `G520d60c9514c` 應如何計入；收到確認前不啟動後續步驟。
