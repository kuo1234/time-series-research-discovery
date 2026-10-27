# H5 single cached-CPU kill-test — terminal technical block

2026-10-26。**H5_TECH_BLOCKED / QUALITY_NOT_ASSESSED**。這是一次已授權執行的保存結果，並非H5方法FAIL、NO_ACTION或新穎性判定。

## Authority and immutable version

[正式靜態審查6406606577](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6406606577)接受封存 `8f90a96e479350b6e095887a16680e9f4a1f9cd1`，之後owner在本chat明確回覆「授權」。本機與kuo clean tracked checkout、canonical remote branch均核對為該SHA，21項runner source hashes一致，另以外部grant綁定：

- protocol SHA-256 `8d689db65b6d8ea38f7670fb4318c2967a2d9872da06d99682ee3d941509c6a4`
- runner seal SHA-256 `b84f0109086e970fa6366346a2417c8f92c384fecced2ee8b9c5a1030560c26c`
- authorization ID `owner-chat-2026-10-26-h5-8f90a96-single-cpu-kill-test`

kuo主機spark-3994；GNU timeout9.4，既有venv。啟動一次 `h5_cpu_runner.py run --execute-authorized`，CUDA hidden，OMP/MKL/OpenBLAS/NumExpr固定4 threads；外層 `timeout --signal=TERM --kill-after=10s 900s`。執行前只查環境／路徑／權限與既有claim，未隱藏預跑scoring或labels。沒有修改封存程式、retry、替代序列、seed／threshold／配置。封存的每config部署預算仍為25 coarse＋12 references＋10 fine＝47 images＝1.88×；本次只是首個cached query被charge後停止，不能把零新增編碼或未完成的query數當成部署成本改善。

## Terminal evidence

開始UTC `2026-10-26T02:15:47.466277+00:00`，即Asia/Taipei10:15:47。Exit3，manifest elapsed10.662s、peak_memory_bytes1,807,908,864；claim保存elapsed10.673s，兩者為不同保存時點，均原樣保留。未觸發timeout。

| Stage / denominator | Preserved outcome |
|---|---|
| Source/hash/coarse geometry/FC/common M12 | 5/5完成；每條共同M12共12個reference，選擇索引／目前coarse hash／cache hash及Orion blob pins已保存。歷史coarse parity仍UNAVAILABLE_IN_H3_INVENTORY |
| Cache shape/dtype/finite/mask | 5/5完成；這只驗tokens與masks，不代表所有scoring中間值finite |
| Paid query progress | 僅TS2的B首個view58被charge；roles=new_anchor、paid_views=[58]，actions=[]。初始八窗尚未完成，沒有第9/10回合，也沒有可判斷的verify-count或gain比較 |
| Scoring/parity | 首次callback失敗，保存1個 `pass=false` record，`checks={}`；七項完整parity未完成，0/5 series通過全scoring／23-arm驗證 |
| Label/control/quality | labels_read0、label_series_accessed=[]、new_encodes0；control_validation_records及prelabel_records均空。所有labels後品質、比較與method gate NOT_ASSESSED |

失敗stage：`all_five_no_label_scoring_policy_preflight`；error type：`ValueError`；error：

```text
P0 large branch contains non-finite values before fusion
```

[完整traceback](results_cpu_kill/partial_failure.json)顯示由 `h5_scoring.py::_explicit_p0_path` 的branch finite檢查拋出，經paid broker回到runner，保存terminal partial並消耗claim。原P0 source呼叫在此之前被執行，但目前保存輸出沒有branch值、非finite數量／座標或已完成的七項parity，**不能據此宣稱source parity PASS、原官方vector無效、或已辨識非finite的成因**。既有token finite PASS也不能排除此中間結果。

這是封存整合路徑的技術屏障觸發；未判斷是否為結構性support／中間運算或其他原因，未追加scoring/debug probes或以原P0的nan處理放寬H5屏障。禁止從此結果推論d·e有效／無效、H5_NO_ACTION、方法優於OR/S10、或當作selection/alert實驗失敗。

## Permanent claims, partials and transfer integrity

H5永久claim `/home/p76141495/vlm4ts_phase_r/h5_cpu_kill_once.claim` 保留 `H5_TECH_BLOCKED`、retry_allowed=false、失敗stage/type、owner ID、sealed head及output path；SHA-256 `414b09032a796c7a16988c181e08ae98ddc612c838ccb0deace0738c8649d701`。無移除/reset/新claim/新output重試。

舊H4兩個claim在此次執行前後雜湊不變：

- attempt1 `301a30aee487937c4b0f3977291daac0a8eb3b6414e8f2c7f5fceb98f403a8c6`
- attempt2 `72af074c8d15d13050155b5eda97cfde4e42ec7a177cf550f14a37044781d6f0`

保存[完整manifest](results_cpu_kill/run_manifest.json)、[partial failure](results_cpu_kill/partial_failure.json)（兩者byte-identical）、[grant](results_cpu_kill/owner_authorization.json)、[claim snapshot](results_cpu_kill/one_run_claim.json)、exit3及空stdout/stderr。全部7份下載artifact逐byte SHA-256對上遠端，見[transfer receipt](results_cpu_kill/TRANSFER_SHA256.json)。沒有no_label_preflight.json或h5_aggregate.json，因為對應階段未完成；不補造空的成功檔。

保存檔只含hash／token shape／selection-reference indices／paid-query metadata與錯誤，沒有raw tokens、branch maps、逐點score、labels、原始序列timestamp、事件／告警座標。新增結果commit與pre-run seal分開；所有source、protocol、兩份H5 seals及歷史S1/S2/H3/H4原樣保留。

**Decision: H5_TECH_BLOCKED，停止本次授權。** 全部H5 method AP/F1/FP／coverage／B對23-arms及G3m／去TS5／增量與新穎性結論NOT_ASSESSED。NAB Art/AdEx、A4、獨立confirm仍NOT_ASSESSED；PR21 Draft、Issue20 open。任何新debug／修正或再次執行須另有owner決定；本次不擴大範圍。

結果複核：獨立read-only reviewer檢查保存輸出、報告、7份artifact receipt及兩份source seal，未發現實質問題；核對了5/5前置檢查、首個付費view58、空parity checks、兩個elapsed數值與不作NO_ACTION/品質結論的界線。此複核只讀本機已保存檔案，沒有再次登入kuo或執行scoring，也沒有診斷非finite的成因。
