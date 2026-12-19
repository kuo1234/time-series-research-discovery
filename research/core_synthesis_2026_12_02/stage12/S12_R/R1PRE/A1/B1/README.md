# B1｜計分交件，待主模型回讀及鎖定

納入 100、排除 0。kuo 46、lab 23、lab2 31，首人開始至末人結束 35,407.848 秒。三機程式與權重指紋相同。已在 lab 對照本次交付的 JSON 重核 100 個 NPZ、各陣列雜湊、格點遮罩與五套選窗；無標註下載或開標。原始表頭不入庫。`delivery_manifest.json` 列大檔位置及 SHA，`manifest.json` 保留 lab 原始位元組，為開標程式的輸入。

## 主模型回讀

在乾淨研究分支的 `S12_R/R1PRE/` 執行。以下使用遠端提交內容，`REV` 指向本交件提交；暫存目錄須由主模型建立，勿覆蓋執行中的 `A1`。

```bash
git fetch origin research/core-synthesis-2026-12-02
git merge-base --is-ancestor "$REV" FETCH_HEAD
git archive "$REV" -- A1/B1 A1/order.csv verify_batch.py score_new.py windows.py readouts.py transfer.py |
  ssh lab 'mkdir -p ~/explore_2612/S12_R1PRE/checkB1 && tar xf - -C ~/explore_2612/S12_R1PRE/checkB1'
ssh lab '~/explore_2612/S7_SRC_RERUN/venv/bin/python -B ~/explore_2612/S12_R1PRE/checkB1/verify_batch.py B1 --scores ~/explore_2612/S12_R1PRE/A1/B1/batch'
```

主模型確認 SHA 後，另提交並推送「B1 鎖定」紀錄（交件提交、三個 SHA、核對結果、操作者與時間）。只有鎖定提交推送之後，主模型才可取本批指定版本標註並核 SHA。B1 僅作描述。

## 主模型鎖定後開標

在 lab 上從 `checkB1` 目錄執行。`events.json` 以 `inclusion.csv` 中納入的 `id` 為鍵，值為 `transfer.event_record(官方逐點向量, int(該人原始 T))`；官方記錄名用 `record`，原始 T 取 `inclusion.csv` 的 `T`，勿使用截斷後的 `end`。`EVENTS_SHA` 是主模型留存的事件檔 SHA-256，`OPEN_DIR` 必須尚未存在。

```bash
~/explore_2612/S7_SRC_RERUN/venv/bin/python -B readouts.py \
  ~/explore_2612/S12_R1PRE/A1/B1/batch \
  1b4b0390994044416d622cc5fa04e83670801be467e6c0d7722256dafb5c91fc \
  events.json "$EVENTS_SHA" "$OPEN_DIR"
```
