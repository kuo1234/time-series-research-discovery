# 第三批外審｜一次重驗

從本次 **review commit** 取本目錄的 `verify.py`，不要直接執行下載包內的程式。從 PR #128 頂部的同一個 Pre-release 下載 `vit_parallel3_results.zip` 和 `vit_parallel3_results.zip.sha256`，放在一起。先比對 PR 列出的 SHA，再從本目錄執行（Python 3.11+，僅標準庫，不開 `-O`）：

```bash
python3 -I verify.py /path/to/vit_parallel3_results.zip
```

程式不解壓、不聯網、不讀 pickle、不需 GPU；先查外部摘要、路徑、大小、重複、內部 manifest、程式釘選的 transfer 清單及 46 個凍結檔。逐檔核封存時序、登錄臂、原生狀態、作者式 F1 與 B0、事件/一對一、四格與每個匿名槽的守恆；重建 16 組抽樣權重摘要，從原生分數與權重另算 R1 對 M2 的 U350、CHECK3、SHIFT3 區間及刪群極值。核對所有對比的方向、刪群、有效性和正式判定。內建負例把 B0 的 380 改成 381，必須拒絕。這不是從原始圖、時序或真值重跑推論或 TSB-AD；公開包不能重建這些輸入。完整合成規則、私有資料處理程式供程式審查。

## 閱讀順序與另算統計

1. `freeze.json` 的版本、排除、成本上限；`jobs.csv` 是原計畫，`decision.json` 是執行及判定。`receipts/` 保留 B0、dev、輸入摘要、封存/開標時序、分片收據摘要、五組終態、合成配對驗證、跨架構 AP、舊資料分箱與任務時戳。`checks.json` 給每表列數。`manifest.sha256` 不列自身；`transfer.json` 釘住匿名資料、判定與凍結版，不含交付說明、後處理腳本與驗證器。
2. `roster.csv`：`key` 為獨立隨機密鑰產生的匿名聯結鍵。`old`=U350；`extra`=New472；`tune`=Tuning48 描述。前兩者各取 overlap=0 為 U279/New248。U279 依 T≤20k 或 >20k 分 Old129/REST150。Other327 去 Stock/TAO/TODS；Minus3 去 YAHOO/Exathlon/WSD；NoYahoo 僅去 YAHOO。合成 `block` 為開標時隨機次序，變體同行。真實資料不能用作未曝光確認；同一檔不同子表不是新增樣本。
3. `rank/rank.csv.gz` 的 `digest` 是同檔內可比的加密鑰摘要，非原曲線雜湊。T、w、原生全欄、獨立 AP、full、快慢差 check、診斷 fast250、秒數及重用旗標分列。`cache_hit` 表示同檔內相同曲線重用，不代表跨機排程命中；時數看 `stats/cost*`，不能逐臂累加。`rank/exchange` 預算 0…5 分別為 floor(B/2)、B、min(2B,T)、ceil(.025T/.05T/.10T)，B 為原 M2 Bi .1 點數。交換前後各自取前 k，保留點數 cap−swap，單點秩增益正為提前。稀疏分箱 `index:count`，省略為 0；`rank/risk` 的 population 為同一分母，在三層重複，total/valid 也只算一次。index=6×距離類+2×深度類+孤段旗標。距離類 0…6 為事件內首尾兩點、內部、正常距離 1–2/3–12/13–60/>60、全正常。深度類 0/1/2 為 q4 低、q4 高且 q12 低、兩者高（.90）。`lost_pair_set/new_pair_set` 是兩事件都落在同一差集，非雙中淨差。`stats/exchange_bins` 彙總五個對照，逐臂原始分箱仍可自算。`exchange_strata` 的分數差只列這五臂。
4. `alarm/alarms` 的數字 α 為固定操作點，`K_M2/K_N0` 為同平滑下等警報點數重切。C/P 代表覆蓋/主峰；s、1、l、p 代表短、單點、長、密集雙中。`alarm/events` 以匿名 eid 和 `local/windows.hit_ids`、`alarm/recut_events` 聯結；size_bin 0/1/2/3 依序 1、2–5、6–60、>60。重切三臂固定 .1 提供逐事件 C/P；其餘 α 與探索臂僅列 C/P 計數。`grid` 每格依序是空框、誤標點、短覆蓋；j=20…80，α=10^(−j/20)。`matched_risk` 的 risk 0/1 分別為空框、誤標點；limit、value、gap 是計數，除 denominator 後前者再乘一萬。未達點留空。`stats/f1_zero.csv` 僅列來源/族合併後零分母，無則只有表頭；F1 零分母規則為 0。
5. `local/windows` 以 (split,key,curve,sm,budget,arm) 作主鍵，.1 固定，K2 縮額。A/B/C/D 分別 DONLY_RAW、L4_RAW、DONLY_LOCK2、L4_LOCK2。`four` 相對 ref 的 11/10/01/00 依序保留/丟失/新增/皆未中，s/l 短長。`slots` 的 box 是檔內匿名框，order=0 鎖定主峰；shift 只給相對移動。width_bin 分界 120/240/480/960；loss_bins 距兩側最多記到 4。`pairs` 六組間隔 1–4、5–12、13–32、33–59、60–119、120–239，無對檔省略；`recut` 另列 K=4 與同框。`choices` 的 misses 是無同分箱對象，不能假設交換等量。`stats/transitions` 同一選入名額 D→GUARD，重複歸屬按匿名框次序，非原始時間順序。D3 按弱單點、缺峰、移位與弱脈衝分解；正常漂移見 D2。
6. `handoff/availability` 限固定 M2 Bi K；H0_views 是既有排程，三路共用，不可相加。H1 為原 seed，H2 為提案經實際可見/合法/投影窗與回退檢查後的模擬。max11 含回退點，safe_short 另強制保原長；offered11 是只取可送集合的匹配上限；joint 是逐對可達，不代表所有對可同時達成。E 重切並未沿用舊答案，新增 VLM 視圖成本未測。`visual/global` 的 images_shared 各路重複，不加總，flip_mae 是和翻轉平均版的差。`receipts/visual.json` 僅含合成模板控制。
7. `stats/paired`：estimate/reference 各自重算，delta 為原方向，direction=−1 時判定反號；`stable` 只是數值門檻，`role=ordered_not_reached` 不得解讀為通過。denom 是候選端分母或計數母體，重切正常/重複率的對照 K 可能不同，見 `local.csv`。`E` 取 (R1_SAFE−R1_A)−(M2_SAFE−M2_A)。`protection` 標出點估計不退但區間容許退步者。`bootstrap_order` 依面板列序，`weights.bin.gz` 解壓為連續 uint8，逐面板 10,000×區塊數，行優先，摘要先轉小端 int32；真實來源整群抽取，合成族內抽母波。`by_source` 淨占比按有符號分數總差；`by_variant` 的 PERM 為診斷非原生，STRESS3 的變體 `texture_kind_length_shared`，601 指 600 點段還原中央 12 點。`stress` 依區塊配對，只包含可排名變體，正常風險另見 by_variant。

若要以已驗證且解壓於隔離目錄的公開表重建 16 面板統計，可用受信任 checkout 的 `release3/stats3.py`（Python 3.12、NumPy 1.26.4、pandas 2.3.3；輸出到不存在的新目錄）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I release3/stats3.py /path/to/verified-data /path/to/new-stats
```

比較 CSV 內容而非 gzip 時戳，`matched_risk.csv` 發行時移至 alarm/。`recheck.py` 另需原機舊統計；`export.py`、`bins3.py`、`cross3.py` 等只供審查，依賴原機私有封存，不要在外部執行；不發私有路徑、原圖、真實檔名、可逆時間位置、逐點標籤、權重、密鑰或工作目錄。上游渲染與模型釘選見 freeze。相對連結以 GitHub 的版本庫為準。
