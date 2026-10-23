# Issue #13 / PR #14：P1 CPU-only 資料與表示預檢

本文件接續 [owner review 5627635007](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5627635007)，僅實作與執行小型 CPU 資料／繪圖 gate。唯一 P1 結果為 **`P1_CPU_PREFLIGHT_BLOCKED`**；P0 `P0_REFRAME_REQUIRED` 不變。沒有模型、數值偵測器訓練／推論、付費 API 或 GPU 工作。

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

2026-10-23 執行完成。先取得 numeric 檔、鎖定 manifest，再以 commit `b2dc5a9` 保存當時產物，最後才呼叫一次 audit 取得 GT。沒有重跑 audit、另挑 pair 或延長 pilot。執行前原始文件保存在 [`pre_execution_protocol.md`](../experiments/frozen_clip_p1/pre_execution_protocol.md)；該檔與當時 code 的精確 bytes 由 `.gitattributes` 保留，不能因 checkout 換行轉換冒充相同 hash。此結果文件不取代被鎖定的執行前文件。

| 項目 | 實際結果 |
|---|---|
| Gate | `P1_CPU_PREFLIGHT_BLOCKED`：索引／coverage 未獲證明，且固定裁切超過預定 1% 停止線 |
| Manifest SHA-256 | `54b7aefc87c19ac69f27934b1c389fc478142e1a114832e86fecbf378239e62c` |
| Numeric train / test | 各 28,479 rows ×38 columns、9,739,818 bytes；全欄 finite，未填值 |
| train SHA-256 | `ecebd2933ccdc1126e2abbfb538762dbde16410cebc77257a7b96e1e1fbcf753` |
| test SHA-256 | `bdb801d8d52ce6b0c4a20c310edf31b5cee9bc82eb84fb38e7d4a19309b16ddb` |
| fit / calibration | `[0,22783)` / `[22783,28479)`；references 32、calibration 20，全部 raw support 留在各自 split |
| pair | 零起算 `[34,35]`；fit 的101個完整不重疊224點區塊分50/51兩半；Pearson r 分別 .9999958245 / .9999996333。尾端159點不參與 pair 排名，scaler 使用全部 fit |
| 常數通道 | train/fit: `[4,7,16,17,26,28,36,37]`；test: `[4,7,16,17,36,37]`。選 pair 前排除 fit 常數／非 finite 通道，未依 test 改選 |
| 固定 `[-4,4]` 裁切 | pair train 分別 1.8154% / 1.8294%，test 15.5729% / 15.5904%；全部欄位細節保存在 manifest。未擴大座標範圍 |
| 完整 test 事件 | point-label row count 相等，8 個 contiguous events；505 個完整窗口，IoU≥.1 可覆蓋5個事件，尾端31點不成窗。這是幾何可覆蓋性，沒有 detector 命中 |
| 預定前4096點 | 70完整窗口、0事件、0eligible事件；`PILOT_INCONCLUSIVE_NO_EVENTS`，不能判模型勝負或改到有事件區段 |
| 通道標籤 coverage | pair / all-channel interpretation coverage 均 `NOT_PROVEN`，未猜 index base、未報0%、未將8個一般事件稱純關係事件 |
| 圖片 | 25 PNG：4個fit reference各5個control＋5張label-free transformation。224×224 RGB；half A/B與joint上下半像素一致；保存pixel→time/channel metadata與SHA-256 |
| 資源 | 4個檔案共19,536,905 input bytes（18.632MiB），每檔一次下載，低於25MiB；acquire/lock/audit wall合計6.018s；監控到peak working set 96,907,264 bytes（92.42MiB）；25/64圖 |

上述 runtime 是三個資料／繪圖 CLI process 的計時，另有單元測試及離線 artifact readback，均為秒級 CPU 操作；不是整個開發／審稿耗時或 CLIP latency。Windows watchdog 每100ms輪詢並於超限停止，屬偵測式限制，並非 OS 硬性配置上限；本次無超限。CPU process 設 OMP/OpenBLAS threads=1、CUDA不可見，程式沒有 model imports 或模型呼叫。

## 驗證與重現

`python -m unittest discover -s tests -q`：10 tests passed，涵蓋支持域、pair穩定性、fixed layout、label swap、lag/order輸入、cap耗盡不重試、tamper拒絕及中斷audit不可重來。`python -m tools.verify_p1_artifacts` 通過 frozen hash、split isolation、25圖尺寸／hash、half-panel像素、等訊號／lag16／order reversal／label swap metadata與完整事件eligible計算。這些只驗證繪圖與資料合約，沒有證明encoder sensitivity。

重新取得資料需在**新的輸出目錄**依序執行下列命令（不是本次重跑授權）：

```powershell
./tools/run_p1_guarded.ps1 -Phase acquire -OutputDirectory <absolute-new-directory>
./tools/run_p1_guarded.ps1 -Phase lock -OutputDirectory <absolute-new-directory>
./tools/run_p1_guarded.ps1 -Phase audit -OutputDirectory <absolute-new-directory> -ManifestSha256 <printed-hash>
```

此流程拒絕覆寫 lock，audit開始即建立不可重試marker，先核對code/data/diagnostic hash才取得標籤；失敗保留。原始資料不提交Git，取得URL、bytes、Git blob與SHA-256在 [acquisition.json](../experiments/frozen_clip_p1/run/acquisition.json) / [audit.json](../experiments/frozen_clip_p1/run/audit.json)。完整支持域與圖meta在 [frozen_manifest.json](../experiments/frozen_clip_p1/run/frozen_manifest.json) / [diagnostics/index.json](../experiments/frozen_clip_p1/run/diagnostics/index.json)，補充回讀在 [artifact_verification.json](../experiments/frozen_clip_p1/run/artifact_verification.json)。

## 後續處置

本次不具備進入tiny CLIP pilot的P1條件。應先由owner審查兩個阻擋事項及「前4096點無事件」限制；不能直接修改clipping、通道或時間段後重跑。本結果只限制這個固定pair／資料設計，不泛化為multivariate CLIP失敗。window AP、ranked gains/losses、F1/recall、false proposals與GPU／encoder成本全部未量測；沒有分數就不填0或捏造uncertainty。PR #11的head與歷史實驗不變，Issue #9保持開啟。
