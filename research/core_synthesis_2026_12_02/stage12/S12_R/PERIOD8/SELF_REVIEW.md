# PERIOD8｜自審

- **§7.4 停損已執行**：全體 134/180、近界 42/72、慢漂移誤開 5/20 均未達標，未開下游。未改舊檔。lab 沿用 CPU Agg 繪圖與 GPU 編碼，未另做 GPU 繪圖器。
- **實測**：`python3 S12_R/PERIOD8/tables.py --check` 回傳 `TABLES_MATCH`；檢查曲線與程式 SHA、新表與第七次三表不同、輸入 SHA 唯一且不重用、原法逐條相符、端點與空峰。另將三段曲線前補五個零以對齊外審索引，直接呼叫 `reviews/pr123_review8_followup.py` 的 `lag`（僅讀第六值起），兩模式共 752 個答案全相符。未獨立重跑第二次 GPU。

- **M11／外審 §5**：`affcf2d8` 先固定新輸入、單表、兩臂與停損。只改 32 左鄰；28 不進最高分，600 保留，缺峰拒答。三段共用全前綴模板，不能推論線上追蹤。兩臂共用同一份曲線。舊曲線的事後修正不追認第七次通過。
- **L7**：格外另列最近格（等距皆算），與 ±10% 分開；長週期的寬容差可能高估精確度。噪音是絕對標準差，強諧波的訊噪比較高。單一起點表不能檢查跨表穩定性；每類 20 個負例只判本批件數。
- **資料**：只生成合成訊號。前綴正規化只供畫圖；估計端僅見時間與末層欄向量。無真實標籤、E0、EDB、CONFIRM 或封存資料。無訓練或真實來源組，LOGO、五版、分層、來源組重抽與告警窗評分不適用。

## 重跑

在 `stage12` 下，用 lab 既有 `S12_PERIOD`、`S7_SRC_RERUN` 環境。保留原結果，另建同層空目錄；中斷時沿用該目錄重啟，逐條比對程式、輸入與起點指紋、NPZ SHA。原始路徑 `lab:~/explore_2612/S12_PERIOD8/cols_NNN.npz`，NNN 為 CSV 的 i 補足三位；`sha` 為各 NPZ 的 SHA-256。`index.json` 記錄程式與曲線 SHA、起點、版本。每欄 j 名義範圍 [s+16j,s+16j+16)，可用時刻 s+239，重疊處等權。`curves.csv` 的 full/left/right 各依序保存 28..600 的 144 個值，`original` 為第七次程式直接給的答案（0 拒答）。

```sh
ssh -q lab 'mkdir -p ~/explore_2612/S12_PERIOD8_replay'
scp -q S12_X/P1B_P2A/{run.sh,encode.py,score.py,validate7.py} S12_R/PERIOD8/run8.py lab:explore_2612/S12_PERIOD8_replay/
ssh -q lab 'cd ~/explore_2612/S12_PERIOD8_replay && { nohup setsid bash -c "bash run.sh run8.py && touch DONE || touch FAILED" </dev/null >job.log 2>&1 & }'
```

完成後可在另一份 checkout 取回 `curves.csv` 和 `index.json` 至同相對路徑，執行 `python3 S12_R/PERIOD8/tables.py --check` 比對原表。編碼耗時會改變 CSV 雜湊。省略 `--check` 才會重建表格。
