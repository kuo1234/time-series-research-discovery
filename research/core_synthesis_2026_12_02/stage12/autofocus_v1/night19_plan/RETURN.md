# 原機任務與回傳

1. 另建 night19，釘選原機 `night18/host18.py`、舊 30 臂收據、`native18.py`、`rankcheck18.py`、`alarm18.py` 和評分環境。原型只供影像序列與評分前曲線計算。原機負責實作渲染、快取、工作排程、封存、開標、評分及驗證器。不得直接更換舊入口的輸出目錄而跳過方法表與版本檢查。
2. 原機在計畫資料夾執行 `OPENBLAS_NUM_THREADS=1 python3 -B check_host.py /private/one.npz /private/two.npz`。私有抽樣檔包含 j14 和適用尺度的 w60、w240、w960，單層 shape=(幀數,896)，依三層輪流測。取至少一份長檔和一份尺度不足的真實檔。負測試另驗錯層、漏幀、時間反轉兩次、點軸偏一、尾段、時間戳、漏臂、錯雜湊和無效值。對照獨立逐中心計數與向量化結果。核對所有真值目錄卸載時可重播。
3. 原機 S1 核對每檔輸入影像摘要、時間索引、每層輸出與盲曲線。正反檔序重播。同圖不同 batch 的浮點差與排名差要留實測，固定生產批次。S2 獨立程序核對父摘要、UTC、870 鍵及完整曲線後才讀標。無須另等公開公告。全量 870×10=8,700 筆新臂收據加原 26,100。只重用同檔、同真值、同窗、同版本、同曲線 bytes 的原生收據。每來源最短及最長兩端抽檔，重合只計一次，所有新臂與 J14 無快取複驗。原生 get_metrics 與 generate_curve opt 250 交叉核對 ≤1e−9。AP、Standard-F1 及原作者 F1 必須分開。
4. 主結果用 Full822 及 U350，附 New472、New248、Stock10、UCR152、WSD86、YAHOO224、Tuning48、All870。後兩者僅描述。每表列版本、方向、臂、基準、面板、分母、缺失和狀態。無法跑完仍列 INCOMPLETE，不能將部分成功檔當全量。

|回傳項目|最低必要內容|
|---|---|
|README.md、manifest.json、protocol.md、deviations.md、decision.md、code/、tests.txt|封存時序、版本、接線與命令、所有實際修改、環境、失敗項、每條假設與停止判斷|
|diagnostics.csv、strata.csv、tie.csv、overlap.csv|來源與長度交叉、陽性率、分組交集、原 250 閾值、平手及真實跨越、重複檔敏感度|
|frames.json、cost.csv、blind_checks.csv、native.csv、regression.csv|尺度支援、幀數、層摘要、時間軸、CPU/GPU/磁碟、重用和無快取誤差、完整性證明|
|ranking.csv、cluster.csv、paired.csv、stress.csv、oracle.csv|所有主臂、單層、單圖和錯位，來源彙總 comparison/group/n/total、絕對與配對區間、Holm2、逐一去來源、保長前後候選庫上限|
|alarm.csv、parent_edges.csv、gain_loss.csv、dense.csv|相對 M2 與 J14 的毛得失、平滑與原分峰、長件逐框與覆蓋、密集群、警報成本和 F1，列各政策權重|
|verify_public.py、verify.log、SHA256SUMS|離線從公開表重建分母、支付、來源重抽、方向與主要結論。內部清單除自身，檢查重名、路徑及 CRC|

打包單一根目錄 `night19_results_v1/`，交 `night19_results_v1.zip` 及 `night19_results_v1.zip.sha256`。在乾淨父目錄執行 `zip -X -qr night19_results_v1.zip night19_results_v1` 及 `sha256sum night19_results_v1.zip > night19_results_v1.zip.sha256`。解壓複驗後發布獨立 Pre-release，PR #128 留實作 commit、兩個連結、摘要、主差與缺件。公開只含去識別彙總、程式和總摘要，原圖、真值、逐檔身分、座標、向量、分數與權重留原機。
