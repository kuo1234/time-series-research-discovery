# ONLINE7 自審

- **§6.1 已做**：計畫 `6575f01d` 先推。改前 49 項通過，新增五種故障都未被攔；改後 49＋6 通過。原小型合成測試僅在測試作用域替換設計常數；新增案例用真實歷史設計，核可前直接驗證，重驗刻意更新複本 SHA 以免只測到檔案變更。歷史核可及 v3 分數綁定通過，未更新舊檔、未對新程式發核可。舊 v3 無狀態欄的 legacy 檢查另驗過目標、時點與可比集合。
- **§3 第七輪部分重算**：重建敏感度、13 件逐件表、g2 可達 14 件、109×2 逐流繪圖率，核對 #015/#123。以 SHA 報任一及全部切點。當時只重播 F1_ALL、ppp_ALL；下表項目由第八輪補算。計畫提交時審查數字已公開，屬對照重現。§1 條件界限見報告。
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

## 第八輪補算｜已曝光資料上的探索

除標明臂名外，順序為 F1／ppp。全池以各流前綴 p99 超額除以 IQR，SC16 先取負；取正常窗由高至低第「上限＋1」分數，嚴格大於才報，同分整批處理。逐條則計入所有不低於及時最高分的正常窗。兩者都用了測試標籤，僅供事後診斷。

|項目|第七次審查|第八輪重算|
|---|---:|---:|
|§3.3 全池 789，F1 誤報／及時／首報|789/40/25|789/40/25|
|同上 ppp|779/14/7|779/14/7|
|同上 SC16 低尾|789/28/12|789/28/12|
|全池 370，及時|34/10|34/10|
|逐條用原 F1 誤報額度，及時|43/45|43/45|
|逐條最多 1%，floor(正常窗數/100)|50/44（未註明取整）|50/44|
|逐條 ceil(正常窗數/100) 對照|未列（內審 M8：54/47）|54/47|
|§3.1 允許晚 60 點（含）|58/64|58/64|
|§3.2 移除 #015、#123 的正常誤報|773、4,330 / 67,542|773、4,330 / 67,542|

最後兩列從 `diagnostics.csv` 取首個重疊警報的逾時量、逐條誤報及正常窗數。其餘從 lab 的 v3 NPZ 重算，逐檔核對 manifest SHA；在上列 lab 目錄與資料已備妥時，由本機 `online/` 執行：

```sh
ssh -q lab 'cd ~/explore_2612/S12_PREFIX/online/review7 && ~/explore_2612/S7_SRC_RERUN/venv/bin/python -B -' < review7/audit8.py | diff - review7/audit8.json
python3 -B review7/tables.py --check
```

`--check` 從 CSV 與 `audit8.json` 核對表格；重播原分數需另跑第一行。
