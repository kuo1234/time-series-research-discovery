# NIGHT13 C2 定位

U350 固定 context 五窗，pool 對 ink3：新增單點毛得 38、毛失 52、淨變 -14，正常標點差 -110。主定位機制：**未達標**。每檔單點差的來源整群 95% 區間 [-0.10810810810810811, 0.0]（seed 13，10,000 次）。本批已曝光。

- `preflight.csv` 核對歷史與 VP2 定位窗；`baseline.csv` 為固定 M2 與 D0。CLEAN 僅計追加。原輸出不變，沒有提議取代 D0。長件起訖誤差以命中件的最佳 IoU 框計。
- `marks.csv` 分別列保留 D0、Bi 一框一峰、M2 後追加的事件帳；`new` 排除母框和首窗碰過的整件。`paired.csv` 按事件 ID 比對，joint 以 D0 未中者計。毛失最大值按檔計。
- `budget.csv` 的 cap 為上限，1／3 窗只在相應前綴重新分配；budget 前綴逐檔配平拒答。窗外直接搜點另計，5／61 以中心展開、檔緣截短、重疊取聯集。extra_seen 扣母框及首窗，extra_d0 扣原投影窗。每百點及正常代價以 joint 的 D0 新增、其餘的 new 為分母依據。oracle 只算合法查閱窗可見上限；pooled_cap 為同窗共用五點配額的單點上限。
- `singleton_funnel.csv` 每種狀態以 all 為分母，其餘為交疊分層。C_JOINT 全檔，reject 各自使用合法域；曲線均為既封 C_LONG 加分前與 C_JOINT 加分後，未依標點另改分。精確只計原點。`clean.csv` 獨列 CLEAN、M2 全覆蓋與加首窗後無漏件檔。NA 表示無適用分母或該政策不適用。
