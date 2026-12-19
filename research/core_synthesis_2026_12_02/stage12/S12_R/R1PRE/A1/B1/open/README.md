# B1 開標輸出（主模型保管；只作描述，PREREG_S12_R1_MGH §4.3）

- 鎖定：`8fe099e0`（2026-12-19T01:22:52Z 推送）。標註下載時間 01:23:42–01:24:54Z，100 個 `-arousal.mat` 都和 `A1/expected.csv` 的 SHA 相符（見 `label_sha256.json`）。只讀 `data/arousals`，不讀睡眠分期。
- 轉換：`reveal_batch.py`（本目錄）呼叫交件版 `transfer.event_record(向量, 原始 T)`。`events.json` 的 SHA-256 為 `9d57cdd150a2c1dcc8a6a502398f3df51ede3f14637eb4e3b7c8d95695a510cd`；它留在 lab，不入庫。
- 評估：交件版 `readouts.py`，在 lab 上從 `git archive ac913a21` 執行，輸入為 manifest `1b4b0390…`。產出 `estimates.csv`（SHA `093c1844…`）與 `series.csv`（SHA `91c59697…`）。
