# WP8｜WHITEN 第八次修正自審

- **M4 已更正。** 最大降幅在 L2 換外部參考，SS .7979 → SC .4961–.5369；扣中心後才一致反向，ZCA 加深。下一問改為外部近鄰為何沒有資訊。
- **M5 已重算入選。** lab 106 份 `windows.npz` 逐一核對 `summary.json` SHA。`donors8.csv` 共 20,352 列（106 × 4 庫 × 3 表示 × 16 圖），保留 donor、起點、重疊／正常入選次數與總距離。按 donor 合併同一目標的兩圖，核對每庫 9 ID、每目標 8 組各 2 張、單條來源 6/16。固定查詢與自身庫、輪換 6/9 donor，不能推論獨立重複。A PCW 單條佔 .376，略超 .375；B 扣均值事件與正常約差 .031，故未沿用審查文字的嚴格上限。
- **M5 反事實已核對，未另跑 GPU。** Opus [腳本](../../reviews/review8_scripts/subset.py)的 lab `/tmp/review8/subset.json` 與 [repo 結果](../../reviews/review8_scripts/subset_result.json) SHA-256 均為 `356b2450e15c2a9879594e3646f69939265243a6e4535eed67ecdf9d9f56da01`。全部參考的 1,272 格 SC AUC 與原結果逐格相同。重建三種集合的均值、低於 .5 件數及四庫交集。去掉或只留單條來源均仍反轉；近鄰數也改變。
- **L4 已補。** 餘弦忽略長度，正常小殘差與外部一致方向是可能解釋。未量測方向集中度，同位置中心不能代表跨位置近鄰。
- **界線。** 已曝光 E1 上的探索，補核舊實驗與審查者的事後描述；未新增驗證或碰 E0、封存資料。

本目錄重跑如下。第一行只供重建；第二行以標準庫重算含兩張新增表的 `tables.md`，已通過且不寫檔。

```sh
ssh -q lab 'cd ~/explore_2612/S12_WHITEN && ../S7_SRC_RERUN/venv/bin/python -B -' < donors8.py > donors8.csv
python3 tables.py --check
```
