# 大綱（方法論文：ViT4TS++）

**狀態**：草稿骨架，2026-12-11。Owner 決定（`stage6/STAGE6_LOG.md:214-219`；`stage7/STAGE7_LOG.md:54-63`）：論文是**方法論文**，主結果是自然任務的效能（**DEV 巢狀估計**＋**EDB 外部轉移**）；機制結果降為動機與分析章節。R12 的嚴謹性與措辭要求全部照收。

**占位規則**：凡方法結果尚未產生之處，一律以 `[PENDING: …]` 標示，**不寫任何尚未產生的數字或方向**。目前**沒有任何自然任務的正向方法結果**（`paper/CLAIMS_LEDGER.md` M12）。

**資訊狀態**：整條鏈是適應性探索；全文的 CI 不能稱為共同確認性檢驗。逐事件記錄見 `../../INFO_STATE_LEDGER.md`。

## 暫名與主張

- 暫名：**ViT4TS++**（工作名稱，非最終標題）。
- 論文要回答的問題：在視覺時間序列異常偵測的自參照流程中，能否以**事前凍結、巢狀評估**的方式，組合零樣本元件與讀出層，在自然任務上勝過強基線 B0（PCW_x30），並且在外部資料庫（EDB）上保有轉移表現？
- 可以現在寫的貢獻：(a) 完整、可核算的評估契約與巢狀流程；(b) 動機與分析：受控診斷顯示視窗內 context 與跨視窗參考造成的分數失真，以及機制導向修正在自然任務上未建立預登記的主要效益（負結果）；(c) 有條件的方法結果（**待產生**）。
- 不能寫的：任何元件層級的新穎性；「純局部機制」「直接 attention 占比」「有用 context 已被證明」；EDB 的獨立確認或跨領域成功。

## 章節

| 章 | 內容 | 資料來源（帳本編號） | 狀態 |
|---|---|---|---|
| 1 緒論 | 問題：自參照與視窗內 context 的分數失真；方法目標與貢獻 | A01、I01、I06；M12 | 可寫；貢獻第 (c) 項 `[PENDING]` |
| 2 相關工作 | ClearCLIP、CLIP Surgery、DeCLIP（residual／雙路徑／content–context）；RegAD、InCTRL（對齊、reference residual）；HYDRA（重複異常）；BoundarySupport、MMA、VETime | G09 | 可寫 |
| 3 方法 ViT4TS++ | 3.1 評估契約與巢狀流程；3.2 Phase 1 零樣本元件組合；3.3 Phase 2 監督式閘控讀出（**工程增量，非創新**）；3.4 Phase 3 創新讀出（**設計中，尚未預登記**）；3.5 EDB 轉移協議 | K01–K06、M09–M11；G03 | 3.1、3.2、3.3、3.5 可寫（設計層級）；3.4 `[PENDING]` |
| 4 DEV 巢狀結果 | 相對 B0 的組等權外折增量、三層守衛、選擇頻率、R×T7 表、候選預算召回、Eva 343 基準表 | K01、K02、K04、K06 | 全部 `[PENDING]`（見 `results_method_placeholders.md`） |
| 5 EDB 外部轉移 | 受測系統（選擇表）、共同有效段、MDD、閘門（2%、5%）、`TRANSFER_` 判定 | G10、K07–K09、M11 | `[PENDING]`；EDB 尚不可評分 |
| 6 分析：機制與動機 | Q 膨脹與 R 遮蔽（W1a、P-REF）；residual×PCW 幾何；key-block 刪邊總效應；W1b′ 拼接 context 敏感性；跨骨幹；HEADROOM（計畫） | I01、I06、J06、J07、M06、M07、A02、J08、J10；M08 | 可寫（限定句，見 `results_mechanism_draft.md`）；HEADROOM `[PENDING]` |
| 7 分析：負結果與轉移邊界 | P5 STOP；GEO；W2-Q；E2；RR 代理；W2-R／ALIGN | I03、M01–M05、J11；I10、L01 | 前五項可寫；W2-R／ALIGN `[PENDING]` |
| 8 限制與揭露 | 適應性探索鏈、事故與偏離、EDB 同身分保管、x30 legacy | G06、G08、`INFO_STATE_LEDGER.md`、K05、K07 | 可寫 |
| 附錄 | 勘誤與撤回清單；預登記時序；P5 補件 provenance；探針方法 | CLAIMS_LEDGER H 區；`methods_pipeline.md`、`methods_probes.md` | 可寫 |

## 每章缺的實驗（對應項目）

- **第 3 章**：Phase 1 解鎖前的 589／589 B0 parity、第 10 個綁定（依賴與環境收據）、R11-5C／5D 的真實入口驗收（K03）；Phase 3 的預登記（M10）。
- **第 4 章**：Phase 1 的單次正式執行；Phase 2 的訓練與判定（`READOUT_*`）；Phase 3；Eva 343 共同母體基準表。
- **第 5 章**：EDB 專用 scorer 與四種收據生產者；最終 `READY_TO_SCORE`；一次凍結解封；MDD 以實際被測系統的 DEV 組差值重算。
- **第 6 章**：HEADROOM（標籤知情的可修補性診斷）與事件級橋接（救回與新漏失事件、H0 漏失事件的錯誤族）。
- **第 7 章**：W2-R 的 R1–R4 判定與 P-REF；ALIGN 的 AL1–AL4。

## 論文主張的上限（寫作時逐章檢查）

1. 方法結果一律稱「已曝光 DEV 上的巢狀估計」；EDB 一律稱 `TRANSFER_`（單一 ECG 資料庫），不稱獨立確認、未見領域或一般跨領域成功。
2. 外折 bootstrap CI 是「固定折與固定選擇下的條件性探索區間」，另報五折選擇頻率。
3. 點守衛不是非劣性；分數增量不是 FPR；排序改善不是定位改善。
4. 受控探針的效果量不能移作自然任務的預期收益。
