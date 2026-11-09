# MG2_INGEST_RESULT 勘誤 1（依 Reviewer 第十輪 6733592073）

原文件不改，以下更正措辭。

- **E1（隔離用語）：** 原文寫「0 次解析、計數或印出標籤」以及「標籤欄已隔離」，應精確改為 **`LABEL_CONTENT_SEQUESTERED / NO_LABEL_VALUE_ANALYSIS`**。
  - runner 以 `csv.reader` 解析了完整 CSV 的**文字欄位**，並把 label 原字串複製到隔離區（完整的 raw CSV 也保留在隔離區）。
  - runner **沒有**把 label 值轉成事件，也沒有統計、列印，或用於任何模型與評分。
  - 「程式從未讀取 label bytes」這種說法**不成立**。
- **E2（有效 n 用語）：** 「n_eff = 3」應改讀為「**按預註冊的 date-cluster 契約，只有 3 個候選 cluster**，精度上限不足」。日期分組數並不嚴格等於統計上的有效 n；同一台設備在不同日期的錄製仍可能相關。`B2_FAIL_PRECISION` 與 `SKAB_NOT_SUITABLE` 的判定不變。
