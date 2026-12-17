# ONLINE7 自審

- **§6.1 已做**：計畫 `6575f01d` 先推。改前 49 項通過，新增五種故障都未被攔；改後 49＋6 通過。原小型合成測試僅在測試作用域替換設計常數；新增案例用真實歷史設計，核可前直接驗證，重驗刻意更新複本 SHA 以免只測到檔案變更。歷史核可及 v3 分數綁定通過，未更新舊檔、未對新程式發核可。舊 v3 無狀態欄的 legacy 檢查另驗過目標、時點與可比集合。
- **§3 已做**：重建敏感度、13 件逐件表、g2 可達 14 件、109×2 逐流繪圖率，核對 #015/#123。以 SHA 報任一及全部切點。只重播 F1_ALL、ppp_ALL；誤報配平沿用審查解讀，無調參。§1 條件界限見報告。
- **資料與限制**：只讀 E1 白名單、既有合成測試及核可證據，未讀 E0、Part V 或封存資料。CPU 重畫受渲染版本、抗鋸齒和邊緣寬度影響；同輸入切點相關，來源集中，首響與等待長度有關。無法由空框推論及時差距，亦無法外推到新來源。

在 `S12_PREFIX/online` 實跑：

```sh
python3 -B -m unittest test_online test_online_runner test_review5 test_review6 test_review7
python3 -B review5/check_review6_fr.py review5/data/review6_future_replacement.json --check
python3 -B review5/tables.py --check
python3 -B review7/tables.py --check
```

lab 重建（NumPy 1.26.4、SciPy 1.16.3、Matplotlib 3.10.7；既有公開序列、v3 scores 與 `env.sh`）。首次讀檔遇上游匯入改變工作目錄，改用腳本絕對位置後完成。`--check` 僅用標準庫從 CSV 重建並比對 `TABLES.md`，不寫檔；重新繪圖另行執行：

```sh
ssh lab 'mkdir -p ~/explore_2612/S12_PREFIX/online/review7'
scp review7/replay.py ../../reviews/pr123_review6_aliases.csv review5/data/v3_manifest.json review5/data/test_events.csv cohort.csv lab:explore_2612/S12_PREFIX/online/review7/
ssh lab 'source ~/explore_2612/S12_PREFIX/env.sh; CUDA_VISIBLE_DEVICES="" "$py" online/review7/replay.py'
scp lab:explore_2612/S12_PREFIX/online/review7/diagnostics.csv review7/
python3 -B review7/tables.py --check
```

`diagnostics.csv` SHA-256：`fc391674b19c7f85e26a4fcc59c128cbcec06dd68ba12e6cda59b64035e7f11e`。
