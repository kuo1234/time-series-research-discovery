# REL4 原機接線、驗收及回傳

## 實作

需原機接回 REL3 的盲快取與點軸、幾何與真值隔離、可行解求證、渲染器、既有本機模型服務、結果彙總與驗收器。`slate4.py` 只產生盲候選、合法組合與共識決策，不接觸標籤或模型服務。`check_host.py` 在本目錄執行 `python3 -B check_host.py /private/example1.npz /private/example2.npz`。原機提供實際 CTX 的 starts、marks 及完整檔 ink、fine、local，需 NumPy、SciPy。勿將這些檔案上傳。

測試正反序、重複候選、零點窗、窗端、末點、窗縫距離 2/3、點軸偏一、漏票、重複 JSON 欄位、未停止截斷、圖與題號錯置、時間反轉兩次、衝突回退與同數不同事件。以真實小窗的完整枚舉驗 DP 最佳值及同分順序。私有收據驗圖上每個刻線映回原點、實付 25、最小間距與雜湊。開標時另核對每條 (窗,長件) 配對。標記不掛載時所有盲候選應可重播。

## 判定

- 固定 K 的主診斷是每檔「原框與首窗外、原位精確命中」的相異單點差。以全體預封檔含零題、未改、回退為分母。每類真值 ID 的差=毛得−毛失，25=正常＋全域重複＋新增。另報所有已付點的事件聯集，**不扣掉原框和首窗**再查毛失與保護，避免把舊事件誤當可犧牲。密集群沿 alarm13，另依正常間隔 1、2–4、5–59、60–239 的相鄰短件分開列雙中率。
- Q4 對原 CTX、V4 FULL 對同候選 V 並對原 CTX。比較定位價值需要單點增加、2–60 與長件不減、舊單點與短段、舊逐窗長件邊、完整密集群均零毛失，正常下降、重複不增。若 V 有舊件毛失，模型必須補回才能稱保舊。固定 M2 告警的 F1、正常警報點、空框、VUS-PR 逐檔驗等。少付與純上限僅診斷。
- 歷史 CPU 用 Full822，分 U350、New472、New248、來源、Tuning48、All870、零機會檔和父序列去重。V4、D4 僅用各自預封完整面板，禁止把未獲准的檔報為已推論。V4 是探索。若有未曝光獨立 D4，另封唯一主比較 FULL−V，來源內檔均差再來源等權。各面板固定排序，PCG64(4218430)，來源整群有放回 10,000 次，所有臂同權重，線性百分位 95% CI。另報檔均、事件總數、逐一去來源、去最大和去前三貢獻來源。只有一來源寫 NA。D4 稱穩定還需來源等權單點差下界>0、逐一去來源仍正、正常差上界<0 及保護全過，完成事前功效規劃。資料不足請直接列限制。
- 無同額合法候選 STOP_SUPPLY，無改善空間 STOP_CEILING，無動作 NO_ACTION，有毛失 STOP_GUARD，技術缺件 INCOMPLETE，清單、標記洩漏或支付錯誤 INVALID。未開啟的 GPU 或未見資料標 NOT_RUN。**若只有 CPU，也請完成回傳，不要求補做合成或用舊題頂替。**

## 交付

|檔案|內容|
|---|---|
|README.md、protocol.md、manifest.json、decision.md、deviations.md、code/、tests.txt|版本、UTC、父摘要、實際命令、模型設定、隱私與資料隔離、停止原因|
|regression.csv、slates.json、capacity.csv、gate.csv|舊 671、810、39、24 核對，盲候選數及摘要、P0–P5 各保護條件、可行／無解／逾時、聯合上限及獨立見證檢查|
|paid.csv、safety.csv、dense.csv、cost_floor.csv|毛增失、支付、重複、正常、零點窗、空窗與不可避免成本、密集群、窗邊、少付對照|
|views.csv、natural.csv、cost.csv|原機模型邏輯題數、實際請求、處置、拒答、回退、改選、突變、tokens、GPU 秒、每淨新增一件成本，缺件狀態|
|cluster.csv、paired.csv、stress.csv、verify_public.py、verify.log|逐來源 n 和差總和、主要結果、區間及去來源、離線守恆檢查與可重算結論|

建立單一根目錄 `vlm_rel4_results_v1/`，內含逐檔 SHA256SUMS 排除自身。僅公開匿名彙總、程式與總摘要。真實資料、點分、位置、識別映射、圖片、逐題答案、權重和逐事件見證留原機。執行 `zip -X -qr vlm_rel4_results_v1.zip vlm_rel4_results_v1`、`sha256sum vlm_rel4_results_v1.zip > vlm_rel4_results_v1.zip.sha256`，核對重名、路徑、CRC、摘要與解壓後離線驗證。上傳獨立 Pre-release，於 PR #129 留 commit、ZIP、外部 SHA-256、判定及未執行項。
