# Block D CPU scorer / blind freeze

- Freeze completed with Matplotlib 3.10.7 and exact P1 global-render parity: 144/144 cases.
- D manifest SHA-256: `5be3405eadee9eedbc8baa65279aad6959eba1efb17fab3b3b18f094697066fd`.
- Sham manifest SHA-256: `21f3c4b1ebd8af79391fa175fea512e9e5e68fe4bd1887e626cd25968933aca0`.
- Frozen repair set: 676 views/arm; KB+INTERP = 1,352 forwards, within the 1,400 cap.
- Sham set: 114 pairable cases; 30 unpairable; paired KB+INTERP budget = 1,352 forwards.
- `score_block_d.py` uses the six v2 outer-LOBO folds, all 144 held conditions, and fold-specific N0/N1 calibration.
- Candidate scoring is label/type/c-tilde invariant; masks and source manifests are hash-verified.
- `decide_block_d.py` applies the preregistered WS weak-local-AP Holm rule and safety/equivalence gates.
- CPU tests: 8 passed, including 144-case D_NONE parity, repair no-op parity, gate parity, and decision gates.
- No outcomes were accessed before the sham freeze; tests afterward covered D_NONE/D_GATE only. No encoder/ViT forward or training was run.
- Repair-score cache and outcome tables remain pending; this freeze is not a Block D result or decision.
- Score with a frozen cache: `python3 score_block_d.py --repair-view-scores CACHE.npz --out-dir RESULTS`.
- Decide afterward with `python3 decide_block_d.py --run-dir RESULTS`; add a sham arm only if its preregistered trigger is met.

## Erratum 1（Sol R3）

追加更正：以上命令與「8 項測試」是舊版紀錄；不得照舊命令提供裸 NPZ，也不代表已完成 v4 凍結或 Block D 結果。

- `decide_block_d.py` 現依 v4 §8.5 用 base-bootstrap 單側 p 值逐步 Holm：第一順位 `.025`、僅拒絕後第二順位 `.05`；未拒絕即停止；同 p 時 `D_KB` 優先。狀態分開輸出 `SAFETY_FAIL`、`NOT_DEMONSTRATED`、`PENDING_CONDITIONAL_SHAM`，等價性另報 90% CI。
- Sham scorer 一律以平移遮罩做 restore/clamp；由凍結偏移重生並核對 mask SHA。決定端要求 114 個 pairable case 的完整 sham score-hash 清單，並只以其中 72 個 WS 條件計算 WS weak-local-AP sham 增量。
- Conditional trigger 綁定兩個主臂的 S2C worker result-manifest SHA、prereg/bundle SHA 與 decision JSON/manifest；只列全部且僅列 PENDING 臂。觸發需主模型加 `approved_by=root` 及 canonical `approval_sha256`，否則 scorer 拒絕 sham 結果。
- Score CLI 先驗證凍結 `PREREG_V1P.md`、sidecar 與 v4 bundle（bundle content SHA、每個綁定檔 SHA、prereg 綁定及必要 manifest/runner/gate/dispatcher/worker/分析器/ledger/S2B 檔案），然後才開啟修補結果。`--test-only-no-bundle` 僅驗證 prereg、回報未讀結果，不能產生分數。
- 快取只接受 runner 指向且 SHA 綁定的 S2C worker result manifest；核對 phase/arm/bundle、676 個 fold/base/condition/view、`ref`、原圖與實際編碼 pixel SHA、recipe SHA、逐 view score SHA 及 21×240 cache SHA。結果 run-manifest 亦有 sidecar；decision/trigger 輸出各自 SHA 綁定。
- **S2C 交接阻塞**：目前 `worker.py` 的 `score_outputs` 有 `fold, arm, view, ref, base, condition, original_pixel_sha256, repair_recipe_sha256, score_sha256, repair_view_score_cache_key, repair_view_score_cache_sha256`，但沒有表示「實際送入 encoder 的影像」之 `pixel_sha256`。對 `D_INTERP`／`D_SHAM_INTERP`，`original_pixel_sha256` 不是被編碼的修補像素 SHA。正式快取因此 fail-closed；需由 S2C result manifest 增加並綁定 `pixel_sha256`（KB/sham-KB 為原圖 SHA；INTERP 為修補圖 SHA），並維持 `ref=original_c_FINAL`。Dispatcher envelope 仍須確認其傳遞 worker manifest 路徑與 SHA。
- 次要輸出新增 `ws_position_base_metrics.csv`（WS SAME/NEAR/FAR、每 base、每方法/指標）。
- 真實 CLI 合成測試 18 項全通過，涵蓋 Sol 的 `.0332/.0400` step-down 停止反例、兩臂 fail/單臂與雙臂 pending、±.02 等價、safety override、sham veto/confirmation/缺列不可評估、平移遮罩與 provenance/trigger SHA 驗證。未 encode、未讀取 D 結果。
- 未重建 sham manifest：現有清單具 `chosen_mask_sha256`，114 個 pairable case；清單與 D manifest SHA 保持原值（分別 `21f3c4b1…933aca0`、`5be3405e…697066fd`），無新 SHA。
- 目前仍沒有 frozen `PREREG_V1P.md`/sidecar 或 `FREEZE_BUNDLE_V1P.json`；故正式 scorer/decision 仍會拒絕執行。本 erratum 與測試不是凍結、簽核或 Block D 結果。
- 更新後流程（bundle 完成、含 S2C provenance 欄位後）：`python3 score_block_d.py --repair-result-manifest WORKER_RESULT_MANIFEST.json --repair-result-sha256 RESULT_SHA --repair-result-manifest ... --repair-result-sha256 ... --out-dir RESULTS`；正式 sham arm 另附 `--include-sham D_KB_SHAM` 和該臂 manifest/SHA。決定使用 `python3 decide_block_d.py --run-dir RESULTS --out-dir DECISION`。
