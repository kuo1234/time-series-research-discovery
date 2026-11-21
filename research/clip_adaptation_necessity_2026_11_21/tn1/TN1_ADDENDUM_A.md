# TN-1 Addendum A — 配對負例與內部負例（POST-HOC，計算前宣告；不改動事前判定）

日期：2026-11-21。在看到 TN-1 主結果（`full/tn1_results.json`，事前判定 `INSUFFICIENT_EVIDENCE`）之後寫成，計算之前推送。

## 為何需要

主分析的負例是「乾淨測試窗口中所有含墨 token」。matplotlib 邊框（上、左 spine 與右、下緣的反鋸齒）讓第 0／14 列與第 0／14 欄的 token
在每張影像都含墨且幾乎相同，kNN 距離近乎 0。結果是：幾乎不可見的 0.5–4 px 尖峰在所有 CLIP／像素層級都得到約 0.75 的 AUROC，
而不受邊框影響的 NUM kNN 是 0.50。也就是主分析的 AUROC 下限約為 0.75，不是 0.5，絕對值不可直接解讀。這是我協定設計的缺陷。

## 做法（其餘一切與主分析相同，同一程式路徑、同一種子、同一參考庫）

* **A1 配對負例：** 每個正例 token 對應同一窗口位置、同一 token 位置的**乾淨影像** token。AUROC = 正例 vs 其乾淨對應。
* **A2 內部負例：** 乾淨測試窗口中含墨、且 token 列與欄都不在 {0, 14} 的 token。
* 對兩種負例都報 kNN AUROC（全部層級）與監督線性探針 AUROC（同設定；A2 每基底至多 400 個負例）。
* 下限參考：`SPKA_0.5` 在各層級的 AUROC 視為「幾乎無訊號」的經驗下限。

## 解讀規則（描述性，非判定）

* 某層級的「可用訊號」= 該類別 AUROC − 同層級 `SPKA_0.5` 的 AUROC。
* 「監督讀出的最大空間」= probe AUROC − kNN AUROC（同層級、同負例）。
* 「Transformer 線性可解碼性變化」= probe(F) − max(probe(PIX), probe(B0))，以及 probe(B6) − probe(F)。
* 這些量不改變事前判定 `INSUFFICIENT_EVIDENCE`；它們只用於 01 文件中的瓶頸描述，並一律標 POST-HOC。
