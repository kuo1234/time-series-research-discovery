# B2｜計分交件，待主模型回讀及鎖定

納入 100、排除 0。kuo 27、lab 34、lab2 39。依 `hashes.json` 的 `timing`，首人開始於 2026-12-19 00:03:29.950 UTC，末人結束於同日 05:44:31.668 UTC，共 20,461.718 秒。三機程式與權重指紋相同。

已在 lab 執行 `verify_batch.py B2 --scores ~/explore_2612/S12_R1PRE/A1/B2/batch`，結果 `B2 verified 100`。100 個 NPZ、各陣列雜湊、格點遮罩與五套選窗均通過核對。未下載或讀取標註，未開標。原始表頭不入庫。`delivery_manifest.json` 列大檔位置及 SHA，`manifest.json` 保留 lab 原始位元組，為開標程式的輸入。

## lab2 資源閘門退回與改派

依 lab `A1/queue.log` 與 `hashes.json` 核對，以下兩人均由 kuo 完成（`code=0`），各計入 kuo 一次。

| 作業 ID | lab2 退回原因 | 最終主機 |
|---|---|---|
| `cc5f582413ca8dc109bdfeab` | 可用記憶體 17 GiB，低於 20 GiB；空輸出，停派後續跑 | kuo |
| `4ff6060c573309176ba3d970` | 已有 9 個其他 GPU 計算程序，超過上限 6；自動退回佇列 | kuo |

## 主模型回讀

在乾淨研究分支的 `S12_R/R1PRE/` 執行，`REV` 指向本交件提交。使用獨立的 `checkB2` 目錄，勿覆蓋執行中的 `A1`。

```bash
git fetch origin research/core-synthesis-2026-12-02
git merge-base --is-ancestor "$REV" FETCH_HEAD
git archive "$REV" -- A1/B2 A1/order.csv verify_batch.py score_new.py windows.py readouts.py transfer.py |
  ssh lab 'mkdir -p ~/explore_2612/S12_R1PRE/checkB2 && tar xf - -C ~/explore_2612/S12_R1PRE/checkB2'
ssh lab '~/explore_2612/S7_SRC_RERUN/venv/bin/python -B ~/explore_2612/S12_R1PRE/checkB2/verify_batch.py B2 --scores ~/explore_2612/S12_R1PRE/A1/B2/batch'
```

主模型確認 SHA 後，另提交並推送「B2 鎖定」紀錄（交件提交、三個 SHA、核對結果、操作者與時間）。只有鎖定提交推送之後，主模型才可取本批指定版本標註並核 SHA。B2 僅作描述。

## 主模型鎖定後開標

在 lab 上從 `checkB2` 目錄執行。`events.json` 以 `inclusion.csv` 中納入的 `id` 為鍵，值為 `transfer.event_record(官方逐點向量, int(該人原始 T))`；官方記錄名用 `record`，原始 T 取 `inclusion.csv` 的 `T`，勿使用截斷後的 `end`。`EVENTS_SHA` 是主模型留存的事件檔 SHA-256，`OPEN_DIR` 必須尚未存在。

```bash
~/explore_2612/S7_SRC_RERUN/venv/bin/python -B readouts.py \
  ~/explore_2612/S12_R1PRE/A1/B2/batch \
  ca9cc03fcd5fae376d94b4181962c41d4f3c75a8c21954086694dcf9eb9c3a76 \
  events.json "$EVENTS_SHA" "$OPEN_DIR"
```
