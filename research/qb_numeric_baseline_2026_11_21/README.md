# Q-B：數值子序列基線稽核（2026-11-21，獨立 Draft PR，不合併）

- 問題：在相同條件下，Frozen CLIP 的視覺表徵（OEWK）是否比簡單數值子序列有獨立的偵測價值？
- **事前判定：`VISION_SCOPED_VALUE_SUPPORTED`**（LINE_A `VISION_INCREMENT`，LINE_B `VISION_SUPERIOR`）。
- **必須同時引用的範圍限制**：
  - 已曝光的 DEV 非 Yahoo 資料，共 65 條、109 個事件，全部 ≥ 17 點；點異常沒有評估。
  - 優勢在 VUS／AP 的分數形狀，不在事件偵測：在逐事件 AUC 上，短 m 數值 kNN、DIFF、Chronos 不輸。
  - 事後最佳數值臂 A240_RAW（OEWK 記憶規則下的窗口級原始值 kNN）在總體 VUS 上追平 INC（+0.004 [−0.060, +0.063]），但這有選擇偏誤。

讀檔順序：

1. `QB_RESULT.md`：判定、範圍限制、六個問題的回答。
2. `QB_PROTOCOL.md`：事前協定，含 Gate 0 公平性稽核。
3. `code/SEAL.sha256`：封存雜湊（封存提交 `b7396e7`）。
4. `gate0/`、`result/`：稽核輸出、逐序列與逐事件指標、統計、分數向量。

另見 PR #82 分支上的 `APPENDIX_R1_REVIEWER_CORRECTIONS.md`（提交 `8ff0965`）。
