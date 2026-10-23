# MUTATION_LEDGER_SCHEMA

每個 instrumented run 輸出 `ledger.npz` 和 `meta.json`，由 `src/harness.py::run_instrumented` 寫出，寫出後不再修改，sha256 記錄在 `results/ledger_manifest.json`。**ledger 本身不含任何 label**；label 由 `src/evaluate.py` 用穩定 window ID 另外 join。

## ledger.npz

| 欄位 | 形狀 | 語義 |
|---|---|---|
| `scores_tta` | (N_test,) | 每個 window 在**該 batch 更新前**的 anomaly score |
| `scores_frozen` | (N_test,) | 預訓練、無 SANA 的分數（FROZEN arm） |
| `batch_of` | (N_test,) | window 所屬的 test batch（256/batch） |
| `sel` | (K,4) | 選取紀錄：`window_id, batch, queue(0=hard,1=moderate), reason(0=fpm,1=replay,2=random,3=score)`。selected 不等於 written |
| `dropped` | (D,4) | 被 oracle 或 placebo 移出 buffer 的紀錄：`window_id, batch, queue, code(1=oracle,2=placebo)` |
| `ev_batch, ev_queue, ev_n, ev_skipped` | (E,) | update event：發生在哪個 batch 的 `adapt()` 之後、哪個佇列、buffer 大小、是否因空 buffer 跳過 |
| `buf_ids, buf_ptr` | | event i 實際進入 loss 的 window IDs 是 `buf_ids[buf_ptr[i]:buf_ptr[i+1]]`，也就是 actual nonzero-loss exposure。每個 event 做 `STEPS` 次 optimizer step，每次 step 以 1/n 平均權重曝光 |
| `pending_hard, pending_mod` | | 串流結束時仍在 buffer、沒有寫入的 windows（censored，不算淨化） |
| `val_scores, val_scores_final, train_scores` | | old-normal retention probe：最終模型在 validation split 上的分數（串流結束後 read-only） |

## meta.json

`policy, drop_mode, rng_seed, opts`（官方 script 參數 + SEED/RESULT_DIR/loader）、`threshold`（val-ratio）、`steps_per_update, n_adapt, n_events, n_skipped, shortfall`（SCORE_CM 可用 window 不足的數量）、`init_sana_hash, final_sana_hash, wall_s`，以及每個 event 每個 step 的 `losses`。

## 因果順序保證

1. `scores_tta[batch b]` 在 `adapter.adapt(batch b)` 之前算出。
2. batch b 的選取只用 batch b 的 x 和 scores、凍結的 validation reference，以及當下的 SANA。
3. update 發生在 batch b 選取之後、batch b+1 計分之前。
4. 參數變動只發生在 `_update()`（官方 operator），event 數與 `n_adapt` 一致。
5. label-free arms 的 adapter 拿不到 labels（`test_labels=None`、`oracle_labels=None`）。
