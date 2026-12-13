# CONF3 預先登記偏差與例外紀錄

| 代號 | 內容 | 影響 |
|---|---|---|
| D1 | `run_conf3_eval.py ucr` 在 `ucr_criteria` 崩潰：`s3_eval.per_base` 只彙整 `s3_eval.METRICS`，該清單不含 UCR 用的 `vus_pr_any`、`event_recall_any`、`local_ap_any`、`coverage_any`。凍結版 `main()` 在崩潰前已寫出 `conditions.csv.gz`、`thresholds.csv`，因此逐條件 UCR 指標當時已計算並可見；**H5 判定與最終 paired 表在修正前未產生**。修正：在 `ucr_criteria` 開頭把四個指標加入彙整清單（修正以全域 append 實作，重入會重複追加，不影響本次單次執行）。 | 不改任何方法、門檻、判準或 SEMI 結果。`run_conf3_eval.py` 的 sha 因此與 `FREEZE_S3.json` 不同；修正前版本為凍結 commit `1d2bb18`。（依 S3_REVIEW_R1 §1.5 修正原措辭「沒有輸出任何數字」。） |
| D2 | H1.7 以四類正常／良性條件合併的 base 平均 FAR 比較，未附 CI；N1 單類 OAEF .0135 > BASE .0094。 | 與登記文字一致；僅說明。 |
| E1（Brief 例外） | Brief §3 原規定確認資料由主模型在凍結後生成；實際由 S3_DATA 在主模型**明確授權**下、凍結前（SEMI 13:44、UCR 13:45 UTC）生成，凍結 13:49:38，首批 CONF3 encode 13:50:15。授權條件：不得執行任何偵測器／分數。 | 未發現凍結前評分證據；ledger 只記 forward，無法證明從未做 CPU 評分（S3_REVIEW_R1 §1.1）。 |
| E2（事後發現的資料來源重疊） | CONF3 以 UCR 檔名互斥，但原始訊號不互斥：SEMI `116_CIMIS44AirTemperature4` 與 UCR `114_CIMIS44AirTemperature2` 的 train 前綴完全相同（UCR 114 的 N0 與 SEMI 116 的 N0／N1 共享 869／565 個原始點）；UCR `110/111`、`231/232` 各自共用 train 前綴（抽出的 N0 不重疊，但當一方 held-out 時另一方進入校準）。 | 不涉及標籤或 held test crop 進入方法。S3_REVIEW 事後敏感度：把兩對 UCR 一起留出並等權（27 組），H5.1 Δ −.123 [−.211,−.046]（7/18），結論不變。報告不得宣稱 29 個獨立來源。 |
| E3（防護缺口，未觀察到漂移） | `s3_encode.py` 的 CONF2 token parity 不符時只警告；`cases` 模式只驗 FROZEN 狀態、登記 sha 與逐 case raw/pixel，不驗完整 NPZ／manifest sha 與 commit；`pack_cache.py`、評估器未強制封存鏈。 | 本次遠端程式 sha 與凍結值相同、243/243 token 逐位相同、CONF3 NPZ sha 與登記相符；屬未來應補的防護。 |
