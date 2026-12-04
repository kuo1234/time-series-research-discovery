# Pilot 執行偏差紀錄

## 2026-12-04T04:06:09Z — 遠端部署路徑相容性

- **原因：** 遠端 `kuo` 有 GPU、canonical ledger 與凍結輸入快取，但沒有此 repo 的正式工作樹；此外，未納入 freeze bundle 的 S2B `s2_harness.py` 將 I102 資料路徑寫死為本機 macOS `/Users/kuo/Desktop/code/tsrd-i102/...`，該路徑在遠端 Linux 不存在。
- **最小修正：** 將凍結 commit 的 tracked source 部署至 `~/core2612/S2_PILOT/tsrd-core/`（只加 `.git` root marker 供 bundle 定位）；另外部署既有 I102 factorial 輸入至 `~/core2612/S2_PILOT/i102_source/`。遠端副本的 `s2_harness.py` 僅將 I102 根目錄改為讀取 `S2_I102` 環境變數（未設時仍保留原預設路徑）；執行時設定該變數指向已部署輸入。
- **Ledger RPC 相容性：** 遠端沒有 `kuo` SSH alias，且 canonical runner 需要自遠端經 SSH 呼叫同機 ledger。執行期間臨時建立專用 loopback key/`kuo` SSH alias，僅讓該遠端使用者以 SSH 回連自身；停機後已移除此 key 與設定。
- **規則影響：** 不改任何凍結檔、manifest、臂定義、遮罩、判定、forward 計數或 score；不改本機／bundle 內 `s2_harness.py`。這是僅為資料路徑可達性所做的遠端部署相容修正。
- **看到 pilot 輸出前：** 是。

## 2026-12-04T04:14:30Z — Smoke 輸出序列化失敗；依規則停止

- **【事實】** 正式 smoke batch `s2p-20261204-smoke-001` 已保留 54 forwards，worker 寫出 `smoke_tokens.npz` 後，在寫 `result_manifest.json` 時因 `token_outputs` 含 NumPy ndarray、`json.dumps` 不支援而失敗。runner 未能結案 reservation，也未產生成功 smoke receipt。
- **【事實】** `smoke_tokens.npz` 是 `_run_smoke` 返回後才寫出；該函式在返回前已通過無介入／全允許 parity 與 KB_ALL／ID3 的顯式檢查，worker 亦通過精確 54 計數檢查。惟正式批次交付失敗，未用此部分輸出授權後續 phase。
- **處置：** 依 smoke 停止規則不重試、不修補凍結 worker、不執行 M／D、不做效果分析。canonical ledger 保留 54 forwards／0.25 GPU-device-hour 的未結 reservation；實際 GPU 小時未寫入 ledger。
- **看到 pilot 輸出：** 是（僅 smoke token archive）；未讀取 M／D 結果，未進入後續 phase。

## 2026-12-04T04:22:01Z — Owner 授權的 smoke manifest 序列化修正

- **失敗原因：** smoke 的 `token_outputs` provenance 同時帶入 ndarray；token 本體已另存於 `smoke_tokens.npz`，但 worker 又將 ndarray 傳給 JSON encoder。
- **修正：** `worker.py` 的 result manifest 只保留 token provenance／SHA，token 陣列仍留在已輸出的 NPZ；JSON encoder 另支援 NumPy ndarray→list、NumPy scalar→Python scalar。補 CPU 單元測試，定向測試通過。runner／dispatcher 沒有同類 ndarray 序列化路徑，未改。
- **Bundle：** 依 Owner 授權執行 `pilot_v1p/build_freeze_bundle.py` 重建；40 個綁定檔，新的 `content_sha256=925ccac9f1595c9a965aa0db4cce7db1361dd7c8fbeac11f614af034906d6b17`。此工程修正不改臂、manifest、判定或 encode 計數。

## 2026-12-04T04:25:16Z — Owner 授權重跑 Smoke 的 ledger phase cap

- 舊 Smoke 的 54 forwards 已失敗結案並保守記 0.25 GPU-device-hour；原凍結 smoke phase cap=60 因而不足以原樣再跑一次 54。
- 依 Owner 明確指示重跑完整 smoke，將 canonical ledger `smoke` phase cap 從 60 調至 108（兩次各 54 的累積預留上限）。每批仍固定 54 forwards；manifest、臂、判定規則、M／D／sham cap 與總額度不變。此為執行額度偏差，非科學設計變更。
- 同步更新 canonical ledger 的內嵌 policy 與 policy JSON，並在更新遠端 canonical policy/server 後重建 bundle；保留 canonical ledger 既有歷史及失敗結果，不重寫／刪除任何事件。
- 第二次 bundle build（含 smoke phase cap 108）`content_sha256=912df6bdb793b4359bfe91ceb009302d413e919363ea969ab06e7bd95e3f1678`，40 個綁定檔。

## 2026-12-04T05:00:59Z — M 分析器 FINAL/N0 鍵集合檢查互相矛盾

- **原因：** 凍結分析器要求 FINAL pack 鍵集合「恰為」36 個 S 條件的 c／c̃，但後續共同 N0-IQR 計算又要求每個 base 的 `N0|c` token。符合兩項需求的輸入不存在。
- **最小修正：** 只把鍵集合驗證改為接受原 36 條件鍵加六個 `N0|c` baseline 鍵；ρ、R、bootstrap、CI、門檻與判決計算均未改。分析器單元測試 8/8 通過。為保持已完成 D scorer/decider 的 bundle provenance，原 D-run bundle 複本保存在 `pilot_results/FREEZE_BUNDLE_V1P_D_RUN.json` 及 sidecar。
- 修正後 bundle 已重建（40 個綁定檔），`content_sha256=d35b3f44c54a0b172f1ab8371205b05663d7284650c83323fcc47ef056691ca9`；不再派送 GPU batch。
- **發現時點／影響：** 發現時 M worker 輸出與 D 主臂判決均已存在。這是阻止分析器接受符合其後續計算需求之輸入的工程檢查矛盾；修改僅放寬該輸入鍵白名單，不讀取或改寫 M／D 數值、不改科學量、判定或門檻。M 效果分析在修正後才成功完成。
