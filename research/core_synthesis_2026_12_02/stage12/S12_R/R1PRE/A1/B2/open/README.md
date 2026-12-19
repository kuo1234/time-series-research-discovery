# B2 開標輸出（主模型保管；只作描述，PREREG_S12_R1_MGH §4.3）

- 鎖定：`6da3dfc0`，2026-12-19T07:58:33Z 推送。標註下載於 07:58:46–08:01:15Z，100 個 `-arousal.mat` 的 SHA 都與 `A1/expected.csv` 相符（見 `label_sha256.json`）。只讀 `data/arousals`，不讀睡眠分期。
- 轉換：使用 `../../B1/open/reveal_batch.py`，同一支程式，SHA `35a25f10…`。它呼叫交件版的 `transfer.event_record(向量, 原始 T)`。`events.json` 的 SHA-256 為 `dae3d8cc34a85aa5dc80154740ca5387eff87cf2649650780674a2511b2844ec`，檔案留在 lab，不入庫。
- 評估：交件版 `readouts.py`，在 lab 上從 `git archive 1546461b` 執行，輸入為 manifest `ca9cc03f…`。產出 `estimates.csv`（SHA `58045681…`）與 `series.csv`（SHA `ed25e945…`）。
