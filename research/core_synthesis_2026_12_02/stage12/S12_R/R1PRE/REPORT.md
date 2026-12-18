# R1PRE｜已曝光資料上的探索：一次性確認前的實作核對

**偏離與限制。** 依禁止建立 `PREREG_*` 的指示，草案存 [DRAFT.md](DRAFT.md)，現以 [v1＋A1 §4](../../PREREG_S12_R1_MGH.md) 為準。MGH CinC18 僅研究「睡眠 EEG 覺醒的單領域轉移」，核可後已開始取得訊號，本工作未取得標註或開標。DEV 用已公布點分數，未重編碼；讀取 R01 外折選擇，未重做選臂。lab 用三條合成輸入，延長第三條做成本檢查。原 `score_one` 依賴舊 S7 檔，故直接呼叫 Part V 的 PCW、兩種 L12 讀出及回填，另由同批特徵重算 S7 B0 作對照；此核對共用編碼。第一次 lab 啟動因上游載入改變工作目錄，找不到相對輸入路徑；修正為載入前解析絕對路徑，原三條重跑成功。

## 核對結果

[目標、重算、逐項相符表](TABLES.md)｜[每條成本及命中](dev/series.csv)｜[全部配對與區間](dev/estimates.csv)。`replay.py` 依 226 組逐組獨立執行固定臂，無擬合；核 226 折皆選 `2/4:L12OM`。559 條 × B0、R1、Q1 的入選起點與順序、相交件數均與 R01、BUDGET 相符。B0、R1 的出窗支高亮點及另兩種同分件數逐條相符。無非有限候選；取晚、同分先碰最少事件及逐條最低均未改變主差。558 條／225 組有事件，無事件仍計成本。

* R01 主差 **+1.859 [0.557, 3.291] pp**。K=1 有事件 154 條差 0；K≥2 有事件 404 條 +3.052 pp。ID +1.961、同 SHA 切點先平均 +1.852、E0 +1.837、去 g2 +1.867；TSB-MULTI、TSB-SINGLE、UCR 分別 +1.898、+0.522、+3.546。ID/SHA 重抽按組攜帶權重，成本仍列原始總量。
* 外審九 R1 中點 +1.803、半段 +1.894；U −7,140、R −60，固定 B0 高亮 −5,371，R1 內換成出窗支 +44,772，淨 +39,401。逐條 U、R 雙上限 R1UR +0.996 [−0.075, +2.192]。Q1 相交 +2.179、中點 −0.074、半段 −1.124；R1−Q1 依序 −0.320、+1.877、+3.018 pp。
* 同 seed 202712161000，R01 `random.choices` 與外審九 `default_rng.integers` 重抽序列不同。外審九 R1 相交區間 [0.592,3.326]，R01 抽法的 R1UR 區間 [−0.091,2.162]。各自對應原值均相符。表內 `review9` 是後者程式庫 NumPy 的個別區間，其他列一律 Python；未重建 BUDGET 的 23 對同時帶。
* 規劃估計：組間 SD 10.53920 pp，雙側 .05、80% 常態近似偵測 +1.86 pp 需 **252 個有事件獨立單位**。若僅 100 個，MDE 約 2.95 pp。單席多或來源相關時不宜沿用此檢定力。

## 長度及成本檢查：初步抽樣

補充計畫 `562b8169`。lab `/dev/shm` 16 GiB 不足；改由 `xlib.encode` 僅輸出 L12，用磁碟映射存 token 與 PCW 中間檔。三條與先前 Part V 雙層編碼入口產物逐檔 `diff` 無差異。[計時](profile.txt)：第三條延長至 900,000 點，切點 90,000，全格 14,997 視圖、1,500 參考、13,497 候選、K=135，預留暫存 38,699,458,560 bytes。全格選窗用合成數列作假分數，僅測尺寸。均勻抽 1,500 視圖實跑編碼 21.06、PCW 11.68、B0 39.92、S7 32.57、OM 3.56 秒，CUDA 峰值約 3.04 GiB。抽樣無回填，PCW 也只擬合該樣本，未作全長預測。若只將三個讀出秒數按查詢數線性放大，約 760 秒／人，且尚未含編碼與 PCW；81 GPU 小時只是 Part V 編碼估計。正式啟動前仍須依草案逐機完整合成壓測。

## v1 §2.2、2.4｜全長壓測

計畫 `4409be73`，使用同一份第三條延伸檔。三機第一輪 `stress1` 因少帶 `a_eval` 相依模組，在編碼前停止；補齊該模組與 `evalx`。`stress2` 本地 SSH 包裝器有非零退出，取回遠端 `status=0`、GNU time `Exit status: 0`、NPZ 與 manifest 並核 SHA 後才計入。lab、lab2 兩機使用 `stress2`。未修改 v1 引用的四個原程式。

**§2.4 先回報的超時情境**：kuo `stress2` 的共用 S7 `encode_s7_tokens.py` SHA 為 `11d6de9e…`，GPU 份額 .08，與 lab 兩機的研究版 `8f02eb02…` 不同，舊版也少了顯式關閉 TF32；`transfer.merge` 會拒絕混版。該次仍完整跑通同機 S7；逐項秒數 encode 264.956、PCW 142.255、B0 833.759、S7 870.344、OM 44.325、選窗 .008、總牆鐘 2166.560。峰值 RSS 35.444 GiB、CUDA 3.066 GiB，系統可用 RAM 最低 101.34 GiB、swap 可用最低 4.44 GiB、工作目錄峰值 33.789 GiB。NPZ `22720fd171aeaa15688fd579e12ca8b46243f8e51a9e9ab2aad72cf4d5f994a7`，manifest `9fe8413d4dacdffff49a0faaa4380c83e2162b6900516bfac6a5b70e93e47181`。按 kuo 332 人計，不核 S7 119.54 小時，核首兩人 **120.02 小時**，逐人核 199.80 小時。已回報超過五天；不能以另一輪較快結果消除此風險。未調格點、參考數或長度。

**統一研究版重跑。** kuo `stress3` 改用 `8f02eb02…`；與 lab、lab2 `stress2` 的全部九個程式及權重 SHA 一致。三機完整 S7 同特徵核對皆逐點相同。kuo 兩版 NPZ 同 SHA；兩台 A6000 亦同 SHA。跨 GB10/A6000 最大絕對差 B0 8.345×10⁻⁷、OM 2.477×10⁻⁵，低於既知約 10⁻⁴ 的差異量級。五套窗的順序、出窗支、起點一致。此例不能保證其他輸入排序不變。

[全長計時、RSS、CUDA、RAM、swap、磁碟、SHA 及逐對差異](STRESS.md)｜[重現](STRESS_REPLAY.md)。三機各一張 GPU；lab、lab2 在 30–31 GiB RAM 下 RSS 已達 23.95、25.52 GiB，磁碟約 34 GiB／程序，建議各一工。kuo 共享記憶體可用約 110 GiB、RSS 35.44 GiB、磁碟充足，兩工可望容納，但同卡另有工作，未測並行吞吐，採一工。輪派 994 人的歷史情境：不核 S7 118.98 小時、各首二人核 119.47 小時、逐人核 199.70 小時，接近或超過五天。

**現行 A1** 已改為 300 人動態領件、不重算 S7；按三機不含 S7 秒數取吞吐量之和，三機全程可用約需 **22.13 小時純計分**，未含取得、等待優先工作、收尾及開標，無法保證一天內完成。依 Owner 最新指示讓 G60、PERIOD10 優先。狀態及實際啟動方式見 [A1/RUN.md](A1/RUN.md)。

## v1 §2.3 取得端（核可前的離線測試）

[取得說明](ACQUIRE.md) 及 `acquire.py` 將預期 SHA 清單與訊號抽取分成兩個命令，禁止自動跟隨重新導向。只解析標註的預期 SHA，沒有標註下載入口。`python3 -B test_acquire.py -v` 五組本機假檔測試通過。真實 `RECORDS` 佈局、導程名稱、MAT 版本及標頭格式尚未驗證；不符停止。

## 重現

在本目錄跑，`PACK_ROOT` 指向兩個包的父目錄，輸出目錄須不存在。`--check` 只用標準庫，重建表及獨立重算主區間；全量重算需 NumPy（本機 2.5.3）。

```sh
python3 -B replay.py "$PACK_ROOT" /path/to/new-dev
diff -qr dev /path/to/new-dev
python3 -B tables.py --check
```

lab `~/explore_2612/S12_R1PRE/` 放 `smoke.sh`、`score_new.py`、`windows.py`，借用 R01 的 `src` 程式、S7 venv 與 PERIOD 權重。執行 `bash smoke.sh scores3`（重跑用新輸出名），三條長度 2400/8401/14523、切點 600/1021/1357、K=1/2/3，S7 逐點相同。[實跑指紋](smoke_manifest.json) 同 `scores3/manifest.json`，SHA `1e4d9f749c5260494d00527e060dbecd5a1f34bc9df7c140266ddf985137f324`。所有九個程式雜湊與本分支相符；重跑計時會改變 manifest SHA。複製該批至本機，用 `python3 -B smoke_open.py /path/to/scores3 <manifest_SHA>` 測合成開標。

正式入口示例（未授權執行；計分環境變數見 smoke.sh，正式環境只放鎖定程式與盲輸入）：

```sh
python -B score_new.py inputs units.json shard1 /path/to/S12_PERIOD
python -B transfer.py input_hashes.json batch shard1 shard2 shard3
python -B readouts.py batch "$MANIFEST_SHA" events.json "$EVENTS_SHA" opened
```

`inputs/ID.npz` 只允許有限實數單通道 `x` 及整數純量 `train_end`。`units.json` 是該片 ID 到自身的物件，`input_hashes.json` 是全體合格 ID 到凍結 NPZ SHA-256 的物件。輸出每條 `B,O` float32、`valid` 兩列候選有效遮罩、切點與五套 `[起點,支別]`（0=B0、1=OM）依席序。合片後先鎖定 `batch/manifest.json` 與各片 SHA。開標用絕對半開事件與未評段，格式見草案。`series.csv` 含所有 ID；`estimates.csv` 只列有事件的子集，若全無事件則保留逐條表後報錯。評估器需能在記憶體保存兩流點分數（994 人上限約 6.67 GiB）。實際隔離、遠端簽核及鎖版須由保管人另行執行。
