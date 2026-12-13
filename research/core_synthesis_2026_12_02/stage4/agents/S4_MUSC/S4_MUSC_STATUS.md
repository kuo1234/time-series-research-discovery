# S4_MUSC 執行狀態（2026-12-08）

- 評分覆蓋率：**全量完成 289/289；合併、摘要、bootstrap、anchor parity 與 score-array 驗證皆通過**。
- E20/cache：E20 shards `e20_s0/s1.csv`、`e20_sr0/sr1.csv`、`e20_sc0.csv` 合計 289 個唯一 `series`，與 DEV-A 清單 289/289 完全吻合。精確 image-hash、cache shape/finite preflight 通過：289/289 token caches 有效，0 缺漏／無效、0 重複 E20 row。
- Interim artifacts：`musc_cache_audit_interim_20261207.csv`、`musc_eval_list_interim_20261207.csv`、`musc_pilot_list_interim_20261207.csv` 只作歷史覆蓋快照，不能作最終跑表。
- 首次 pilot 嘗試（tag `pilot20261208`）在 0 列輸出、0 ledger entry、任何指標計算前停止；實測 MKL 限制使 CPU 只用 1 core。第二次嘗試（tag `pilot20261208b`）已完成第一條全部 score-map 計算，但 metric worker dispatch 因 tuple 未解包而報 `TypeError`，CSV/ledger 同為 0 列；`lab.metrics` 未執行，沒有可用指標。修正 worker dispatch 並增加 spawn-process 單元測試後，pilot v3 通過。
- v2 runner metadata 確認 `torch_threads=3`、`metric_workers=1`、`distance_batch_size=4`、`device=cpu`、`n_forward=0`。啟動 banner 曾印出舊硬編碼 2/2（實際環境與 metadata 正確）；banner 已修正。
- Pilot v3（`pilot20261208c`）固定前 20 條/18 組通過：20/20 rows、56 個 metrics 有限、28 score maps shape/finite 完整；elapsed 6381.15s/6900s；8 個 anchor metric parity 最大差 `9.53e-5`；20 ledger entries forward=0 且 hashes 齊備。沒有用 pilot 候選分數選臂。
- Pilot gate pass 後首輪 GPU full 的 `full0` 在 0 列、`full1` 在 15 列後，於 LNAMD r=5 全序列 CUDA `unfold` OOM；兩個不完整輸出未合併／分析。score map、CSV、ledger 保留，不納入正式結果。
- 為保持數學完全不變，LNAMD 改成每批 16 個視窗執行獨立的 normalize/unfold/pool/normalize；CPU/CUDA、D=896、r=1/3/5 parity test 通過。score arrays 現按 tag 寫入 `scores/<tag>/`，避免技術 rerun 改寫歷史 artifacts。`full0b/full1b` 於 2026-12-08 06:54 UTC 啟動同一凍結的 `[0,145)`、`[145,289)` shards。`full1b` 完成 144/144；`full0b` 連續完成 list index `[0,86)` 共 86 列後，在 runner 單進程 6900 秒 hard timeout 停止，未見 CUDA OOM／程式例外。已驗證兩份輸出無重複且分別精確對應該 prefix 與 `[145,289)`；剩餘固定區間 `[86,145)`（59 列）以新 tag 補跑，最後再三檔合併並檢查 289/289。
- `full0c` 補跑 `[86,145)` 59 條後，`full0b + full0c + full1b` 合併為 289 條唯一序列；分析器產生組級摘要、paired bootstrap CI 與 E20 parity。遠端驗證 289×28 score maps 全部 shape 正確、有限；全量 ledger 289 筆均 CUDA、`n_forward=0`、hashes 相符。
- 預登記最佳臂為 `PCW_LNAMD_r1_x30`；ALL group-mean VUS-PR 0.753176，對 PCW-OEWK-x30 差 −6.8e-7（95% CI [−2.11e-6, 9.09e-8]），對 RAW-OEWK-x30 +0.00735（95% CI [−0.01274, 0.02773]）。24 臂同資料選擇，CI 未校正多臂選擇；結果屬探索性，未顯示對 PCW anchor 的改善。
- Pilot gate：20 列/≤40 組、所有 28 個 score maps 與指標完整有限、score shape 等於序列長度、4 個 OEWK anchors 的 VUS-PR/AUC-PR 對 E20 最大絕對差各 ≤1e-3、CPU 耗時 ≤6900 秒、forward=0 且 ledger hashes 完整。pilot v3 完成後由 `check_musc_pilot.py` 判定並通過，才啟動 full。

最終報告：`S4_MUSC_REPORT.md`。逐列 CSV、完整摘要/CI、parity、metadata 與 ledger 均保存在本目錄。S4_MUSC 新增 encoder forwards = **0**；未 commit/push。
