# NIGHT16.1｜U350 驗收

維持 J14 排名、M2-P0 警報及母框、D0 定位與 PEAK、CTX 查閱。17 臂皆完成 350 檔正式評分，沒有一臂達到 .70。資料已曝光，結果僅供開發判讀。全集擴充另見 [ALL870](../night16_all870/protocol.md)，不改本表分母、門檻或校正。

|原生 NONE 檔均|VUS-PR|AP|Standard-F1|
|---|---:|---:|---:|
|M2|.677520|.612629|.647369|
|J14|.694850|.648340|.673951|
|R_FLOOR|.695833|.649342|.675334|
|R16|.695025|.644398|.671380|

請從 `decision.md`、`status.csv`、`deviations.md` 開始。`REPLAY.md` 說明開標順序與欄位。公開 ZIP 將各線 CSV 放在根目錄，程式在 `code/`。以外部 SHA-256 比對 ZIP，解壓後在根目錄執行 `python3 -IB verify_public.py`。私人逐檔證據保留於原機。

規約與版本：[v1.1](https://github.com/kuo1234/time-series-research-discovery/commit/b7cfe64dfa8b1144b01b6cceac4fe65a66493a21)、[預註冊](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8126578547)、[封存公告](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8126693667)。
