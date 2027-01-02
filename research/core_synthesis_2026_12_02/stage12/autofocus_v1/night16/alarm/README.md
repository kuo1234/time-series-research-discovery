# NIGHT16.1 R2 警報交接

## 執行與對帳

人工測例 `test_alarm16.py` 自造序列、事件、曲線與來源，臨時輸出限制在本目錄。正式開標須等兩封公告、主控明確授權及公告的 rank PIN。原機從 `night14` 以 `NUMPY_MADVISE_HUGEPAGE=0 bash ../night10/run.sh ../night16/alarm/open_alarm.py "$R_PIN" --authorized` 單工執行，預期 rank 封存位於 `../night16/rank/`。拒絕重用已有輸出目錄。公告時間及授權由主控核實。

待 `PRIVATE_ROWS 366` 後，主控按 `../night16/alarm/private_alarm_receipt.json` 的 `pin`、`files[k]` 核 `../night16/alarm/private_a/<k>.json` 的 SHA-256。只取與原生同鍵的 U350，核 `pin`、`book`、`job="alarm"`。將 `data` 原樣傳給 `evidence16.oracle(native_data, alarm_data, libraries)`。每檔 510 列，鍵為 `模式/政策/臂/參照`，例如 `Bi/0.1/R16/M2`。`diagnostics` 另存 204 列固定 M2 門檻、固定 M2 母框換峰。私有目錄、收據與失敗紀錄均留原機。

公開候選只取通過 `verify_alarm.verify(root)` 的 `public/` 匿名表、`alarm_decision.md` 及審核後的程式。驗證器僅用標準庫，接受包含各表的目錄，成功回傳 True。它核對分母、事件守恆、來源 F1、逐刪、區間與 Holm 的表間一致性、警報關及成本；不重跑原始預測或隨機重抽。

## 預先定義

- 沿用 NIGHT15 警報讀出與 alarm13，對照 NIGHT16 `evidence16.alarms`。17 臂各自算 Bi、CAP240。主政策 .1 及同點，另列 .01、.001、同框同點與兩項診斷。`alarm_readout` 每列一檔，各格依權重及相同狀態排序，無索引，不可跨格連結。`identical` 需遮罩與精確峰座標均同，`changed` 僅比較遮罩。`alarm_weights` 的 raw 為 R_SAFE16 原分階梯，readout 為同框同點的平滑讀出階梯。
- `alarm_gate` 取 R16 對 M2，兩模式 × 固定 .1、同點四列皆通過才過警報關。短合計含單點。長短接觸與峰各零毛失，長件兩種覆蓋不降、額外碎片不增，精確單點淨增。作者及一對一來源等權 F1 嚴格升，點微平均與檔均不退，正常點及空框嚴格降。CLEAN16 同模式同政策的正常點、空框及觸發檔均不可增。其他臂與政策只供診斷。一般表 PASS 表示資料齊備。
- `alarm_ci` 用 seed 16、PCG64、10,000 次來源整群有放回配對。`alarm_holm` 限 R16、R_SAFE16 各對 M2 × Bi、CAP240 × .1、同點 × 作者、一對一 F1，共 16 項；來源內先匯總再算 F1，來源等權，中心化雙側加一。其他警報分析探索。刪最大貢獻檔以逐檔刪除重算後最不利的估計值表示；檔級勝負與尾端按檔級分數。`alarm_leave` 的 n 為被刪來源檔數。來源群號依面板內排序，跨面板不可直接對應。
- 分層 near 為檔內有兩個單點距離 ≤60；sparse 為異常點占比 <1%；high_g 為 g≥.5；duplicate_scale 為 c=c2。單來源列 INSUFFICIENT，空層列 NOT_RUN。成本涵蓋開標驗核至出表，無新前向。

## 開標後驗證紀錄

初次出表後，驗證器用兩個檔均之差乘 350 核對總差，遇到 1,297,336 − 1,297,345 = −9 時，浮點誤差為 9.91×10⁻¹¹。逐來源整數重加核對全部總差一致。只改 `verify_alarm.py` 為直接核對來源整數之差，保留原有均值驗證。原驗證器 SHA-256 `dd4e63146cdd8e6ca765e6d982694fc9504559c2a4604ff31d37ecbc8a4545cf`，修正版 `6f4cd74526454fd1fe3b26af4462587206f309b9d33523988f4568e6be42e700`。原機保留初版與失敗紀錄。計分、預測、表格、判定及統計規則均未修改。修正版通過原機與本機匿名表驗證，原機另核 366 份逐檔摘要及 oracle 欄位。
