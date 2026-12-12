# Stage 4 索引：真實資料驅動的 ViT4TS 研究

| 文件 | 內容 |
|---|---|
| [`STAGE4_REPORT.md`](STAGE4_REPORT.md) | 最終研究報告（繁中）：歷史自審、資料、成功／失效、歷史方法重驗證、子代理假說、文獻、方法與理論、實驗與反例、外部確認、正負結果、反方審查、後續方向、可行性 |
| [`STAGE4_BRIEF.md`](STAGE4_BRIEF.md) | 子代理共用規則（環境、資料、GPU 記憶體、評估契約） |
| [`PREREG_S4.md`](PREREG_S4.md)、[`PREREG_S4_A1.md`](PREREG_S4_A1.md) | 預先登記與修正案 |
| [`CONF4_DEVIATIONS.md`](CONF4_DEVIATIONS.md) | 確認的偏差、例外與限制 |
| [`results/confirm_v1/`](results/confirm_v1/) | INCART／MCM 確認結果（逐序列指標、對比、判定、狀態） |
| [`reviews/`](reviews/) | 獨立反方審查 R1、R2（openai/gpt-6.2-sol） |
| [`harness/`](harness/) | 正式 harness（ViT4TS 各臂、PCW、比例稀有度、基線、官方指標、確認執行器） |
| [`data_manifests/`](data_manifests/) | 來源分組、DEV-A／DEV-B、曝光登記、來源類型分類 |
| [`agents/S4_MAIN/`](agents/S4_MAIN/) | 主模型實驗台（E1–E18、E14b）、日誌 `MAIN_LOG.md`、確認評估器 |
| `agents/S4_*` | 子代理報告：HIST_R、HIST_O1、LIT（三輪）、DATA、BENCH、ADAPT、MECH、LEARN、BLINDT、BLINDV、ONLINE（進行中）、SELECT（進行中） |
| [`ledger/stage4_ledger.jsonl`](ledger/stage4_ledger.jsonl) | encode／訓練紀錄 |
