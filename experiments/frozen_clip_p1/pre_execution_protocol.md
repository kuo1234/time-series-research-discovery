# Issue #13 / PR #14：P1 CPU-only 資料與表示預檢

本文件接續 [owner review 5627635007](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5627635007)，僅實作與執行小型 CPU 資料／繪圖 gate。P0 `P0_REFRAME_REQUIRED` 不變；P1 結果待下列執行記錄填入。沒有模型、數值偵測器訓練／推論、付費 API 或 GPU 工作。

## 執行前固定的規則

- 唯一來源：OmniAnomaly `7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4` 的 SMD `machine-1-1`，不依標籤選第二台機器或第二對通道。
- fit=train 前 80%、calibration=後 20%。scaler／pair／最多 R=32 references 只看 fit；Q=20 calibration；W=224、stride=56、固定 [-4,4]；跨 split 的 raw support 不准使用。
- 先驗證 numeric 檔案 bytes/Git blob，記錄 SHA-256；先凍結 pair、manifest、renderer／評估規則 hash，再取得並讀取 GT，作最終 label audit。GT 不影響配置。interpretation 索引若無法證明，保持未知並阻擋，不以較好 coverage 選索引慣例。
- 限額：input 下載合計 ≤25 MiB、CPU 執行 ≤30 min、RSS ≤2 GiB、診斷圖 ≤64。資料檔不進 Git；保留驗證 hash、manifest、audit、診斷圖、失敗與資源帳。
- 真實資料表示只用固定 pair。解析度對照：雙列 joint、兩張獨立滿高單通道、兩張固定 panel 半高圖。label-free analytic transforms 只檢查繪圖與支持域：相等、固定 lag=16、phase/order、標籤交換與通道重複；不構成 synthetic anomaly benchmark。
- 全部計分仍為未執行：window AP、IoU=.1、99% 分位、每 block K=8、獨立 reference／同通道資訊 controls 不改。Event-F1/recall 退步 .02 只作未來 owner operating target，不能當單 machine 少數事件的統計門檻。
- test 前 4096 點沒有可用事件時，下游 pilot 可行性標 `PILOT_INCONCLUSIVE_NO_EVENTS`；不延長／挑新片段救題。P1 本身只依資料／標籤／coverage／geometry 完整性給 PASS 或 BLOCKED。

## 研究主張限制

panel 7×14 tokens 平均成向量會移除 scorer 的明確時間座標。token 可能含 positional context，但 CPU 圖測試不能證明 encoder 對 lag 有敏感度。共同 reference 只約束正常 pair co-occurrence，不能直接稱為關係異常 detector。

SMD README 將 train 定義為前半資料，沒有逐點 train normality 證明；reference 可能含未標記異常。本輪不事後剔除「看起來異常」的 reference。interpretation dimensions 是 affected channels，並非純關係 ground truth；一個 pair 的 coverage 或失敗不代表所有多變量 CLIP。

索引來源核查（2026-10-23、尚未讀 GT 時完成）：官方 [`data_preprocess.py` L14–31](https://github.com/NetManAIOps/OmniAnomaly/blob/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/data_preprocess.py#L14-L31) 以同檔名／CSV loader 載入 test 與 test_label，[`utils.py` L40–80](https://github.com/NetManAIOps/OmniAnomaly/blob/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/omni_anomaly/utils.py#L40-L80) 施以同一 slice，支持逐列對齊。該 loader 不解析 interpretation_label；README 與原論文未明訂其 start:end base/inclusivity 或 dimension index base。本輪因此不轉換 interpretation 區間、不輸出推測 pair coverage。最終 audit 可驗證 point-label 長度與事件支持域，但缺失的 channel attribution 必須標 `NOT_PROVEN` 並阻擋完整 P1 gate。

成本四項分開：同 pair 的兩圖變一圖；38 通道變兩通道；重用 embeddings；transductive memory 改 prefix memory。本輪只能驗證圖片數與 CPU rendering 成本，122/244 是 matched protocol 的 encode 預算，GPU 時間 `NOT MEASURED`。

## 執行結果

待執行；本段將依固定流程產物填寫，不調整上方規則以追求 PASS。
