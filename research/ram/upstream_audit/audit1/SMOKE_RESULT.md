# AUDIT-1 合成資料端到端 smoke（ssh:kuo；不讀任何真實資料）

`smoke_run.sh` 在 job 目錄建立假 RUN：上游 src／`ec_sets.py`／`g1_pilot_metrics.py` 由真實 RUN **複製**，時間序列與標籤為合成（2 條假 A3、1 條假 NABDEV、1 條假 NABU），token 為隨機數，FIXED 參照由獨立的 M0 實作產生。影像用上游 `preprocess.py` 真實重繪兩次（一次有 anomalies.csv、一次刪除），並故意改動假 NABU 重繪的一個像素。L0 用的是 `audit1_l0.py` 唯一改動（拿掉 145 條數量 assert）的複本；L1 原樣。

最終程式（core `48063b21…8124`、L0 `bf0539b5…3665`、L1 `669a9f5a…0f94`）的結果（job 85ea7790）：
- BUILD 0、L0 exit 0、L1 exit 0；L1 給錯誤 manifest sha → exit 20（正確拒絕）。
- P2：有／無 anomalies.csv 的兩次上游重繪逐位元相同（假 A3 2/2、假 NABDEV 1/1）；被改動的假 NABU → `rerender_mismatch` 排除。
- parity 0.0；向量層級縫合 = 上游（assert 通過）；閘門計算可運作；峰值 RSS 1,094 MB；每條 25 窗口約 0.3–0.4 s。
- L1：A3 n=2 → `INSUFFICIENT_DATA`（分母 < 90 規則可達）；n<2 群組 → `NOT_ASSESSED_N_LT_2`。

數值本身無意義（隨機 token），只驗證管線、停止碼與排除路徑。
