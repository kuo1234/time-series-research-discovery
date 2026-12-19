# B3｜計分交件，待主模型回讀及鎖定

納入 100、排除 0。kuo 27、lab 38、lab2 35。依 `hashes.json` 的 `timing`，首人開始於 2026-12-19 05:37:41.939 UTC，末人結束於同日 11:10:42.295 UTC，共 19,980.356 秒。三機程式與權重指紋相同。

已在 lab 的獨立暫存目錄執行 `verify_batch.py B3 --scores ~/explore_2612/S12_R1PRE/A1/B3/batch`，結果 `B3 verified 100`。100 個 NPZ、各陣列雜湊、格點遮罩與五套選窗均通過核對。未重跑計分、未讀取標註、未開標。原始表頭不入庫。`delivery_manifest.json` 列大檔位置及 SHA，`manifest.json` 保留 lab 原始位元組，為開標程式的輸入。

## 資源閘門退回與改派

依 B3 佇列名冊核對 lab `A1/queue.log`，100 人各有一筆 `DONE`，無退回或改派紀錄。每人的 `shards/<id>/owner` 均與 `hashes.json` 的 `timing.host` 相符。

## 主模型回讀

以下命令供主模型在乾淨研究分支的 `S12_R/R1PRE/` 執行，`REV` 指向本交件提交。`checkB3` 由主模型建立，勿覆蓋原始 `A1`。

```bash
git fetch origin research/core-synthesis-2026-12-02
git merge-base --is-ancestor "$REV" FETCH_HEAD
git archive "$REV" -- A1/B3 A1/order.csv verify_batch.py score_new.py windows.py readouts.py transfer.py |
  ssh lab 'mkdir -p ~/explore_2612/S12_R1PRE/checkB3 && tar xf - -C ~/explore_2612/S12_R1PRE/checkB3'
ssh lab '~/explore_2612/S7_SRC_RERUN/venv/bin/python -B ~/explore_2612/S12_R1PRE/checkB3/verify_batch.py B3 --scores ~/explore_2612/S12_R1PRE/A1/B3/batch'
```

主模型確認 SHA 後，另提交並推送「B3 鎖定」紀錄（交件提交、三個 SHA、核對結果、操作者與時間）。只有鎖定提交推送之後，主模型才可取本批指定版本標註並核 SHA。B3 單批僅作描述。

## 主模型鎖定後開標

由主模型在 lab 的 `checkB3` 目錄執行。`events.json` 以 `inclusion.csv` 中納入的 `id` 為鍵，值為 `transfer.event_record(官方逐點向量, int(該人原始 T))`；官方記錄名用 `record`，原始 T 取 `inclusion.csv` 的 `T`，勿使用截斷後的 `end`。`EVENTS_SHA` 是主模型留存的事件檔 SHA-256，`OPEN_DIR` 必須尚未存在。

```bash
~/explore_2612/S7_SRC_RERUN/venv/bin/python -B readouts.py \
  ~/explore_2612/S12_R1PRE/A1/B3/batch \
  a37d5cb705925948a4d69e8b20c699a570b1b87b2bf6cf20137c8ab8c3954931 \
  events.json "$EVENTS_SHA" "$OPEN_DIR"
```
