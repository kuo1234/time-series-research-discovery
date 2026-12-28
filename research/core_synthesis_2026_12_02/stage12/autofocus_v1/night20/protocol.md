# NIGHT20 v1｜執行與結果解讀

依 [PR #128 指定計畫](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8151684405)，實驗起點 `5fdae5cc8c86f811f32258e14f33cb24e7f0449a`，原型包 SHA-256 `c74dcacdd0f628b1ecd360b9e2debdcdd478e074928542ea9a723120655ea4b2`。父實作 `c37272e9f36560b2a897d2077d78556fe70039af`，NIGHT19 ZIP `507c083476bef874fc16fe04cdfba7986b3d120b2cbe12739387157a0a884c76`。實作與發行包的對應見根目錄 `manifest.json`。本輪是已曝光資料上的離線開發實驗；前後文含未來資訊。兩個假設、四個控制與停止條件完全沿用計畫。

## 原機環境與命令

原機 Python 3.12.3；兩個既有 VP4 分片 Python 3.12.12。計分環境沿用 NumPy 1.26.4、SciPy 1.16.3、pandas 2.3.3、scikit-learn 1.7.2。`audit.json` 保存評分器、環境及每階段摘要。原機保留所有私有前件，公開包只供重算匿名彙總。以下命令以原機的 `night14` 為工作目錄，需另建乾淨輸出環境；請勿在封存目錄重送。以原有 VP4 工位鎖控制 CPU，關閉 CUDA、每工 BLAS／OpenMP 一執行緒、`NUMPY_MADVISE_HUGEPAGE=0`、umask 077。`run20.sh 1` 與前輪單工入口使用相同環境和鎖。多工先取得整批名額，遠端各工另取分片鎖。

```bash
export NUMPY_MADVISE_HUGEPAGE=0
export H=../night20
export P=../night20_plan
export PREVIOUS=../night19/release_c37272e9f365/night19_results_v1.zip
export INDEX=f1201205004f3f038df697ccfaf1faccee426e062053d1636065cbe3963a97a0
bash ../night10/run.sh ../night19/cache19.py verify "$INDEX"
bash ../night10/run.sh "$P/audit19.py" "$PREVIOUS" > "$H/audit19.log"
bash ../night10/run.sh "$P/post20.py"
bash ../night10/run.sh "$H/tests20.py"
bash ../night10/run.sh "$H/prepare20.py" export
H20=$(sha256sum "$H/export.json" | cut -d' ' -f1)
mapfile -t samples < <(python3 -IB -c 'import json; print(*(f"../night20/input/{k}.npz" for k in json.load(open("../night20/export.json"))["smoke"]),sep="\n")')
bash ../night10/run.sh "$P/check_host.py" "${samples[@]}"
bash ../night10/run.sh "$H/prepare20.py" freeze "$H20"
S0=$(sha256sum "$H/freeze.json" | cut -d' ' -f1)
python3 -IBu "$H/launch20.py" predict "$S0"
S2=$(sha256sum "$H/opened.json" | cut -d' ' -f1)
WORK=$(sha256sum "$H/work.json" | cut -d' ' -f1)
bash "$H/run20.sh" 1 "$H/test_post20.py"
python3 -IBu "$H/launch20.py" score 22 20 8 &
bash "$H/run20.sh" 2 "$H/shadow20.py" "$S2" 2 &
bash "$H/run20.sh" 1 "$H/d20.py" d_old 64286ec34db9fdb982fd6c9f546929984553e57914d6fe71a130892ccb38c5e0 1
bash "$H/run20.sh" 1 "$H/d20.py" d_new "$S2" 1
python3 -IBu "$H/finish20.py" "$S2" "$WORK"
wait
bash "$H/run20.sh" 1 "$H/detail20.py" "$S2" "$(sha256sum "$H/d_old.json" | cut -d' ' -f1)" "$(sha256sum "$H/d_new.json" | cut -d' ' -f1)"
bash "$H/run20.sh" 1 "$H/support20.py" "$S2"
bash "$H/run20.sh" 1 "$H/combine20.py" public1 "$(sha256sum "$H/public1/audit.json" | cut -d' ' -f1)" "$(sha256sum "$H/detail.json" | cut -d' ' -f1)" "$(sha256sum "$H/support.json" | cut -d' ' -f1)"
bash "$H/run20.sh" 1 "$H/test_public20.py" "$H/public2"
```

實跑時各階段用獨立 session 和獨立日誌執行。`launch20.py predict` 依序執行 `blind20.py S0 INDEX20 12`、`open20.py S0 S1`、`native20.py prepare S2`；INDEX20 是本輪盲輸入清單摘要。`score` 使用一個傳輸控制工位與八個本地評分工位。`finish20.py` 透過檔案事件等到預定收據齊全，再執行 `ledger20.py S2 WORK 12` 與 `report20.py LEDGER public1`。工作時數、原機峰值常駐記憶體與各階段牆鐘秒數見 `cost.csv`。分片 job_seconds 包含傳輸，各分片的 wall 均為同一段工作表至最後收據的時間，不能相加。分片端未量測 RSS；CPU 秒數只計對應函式內的計算，環境啟動與程序間等候不在其中。磁碟邏輯位元組、前輪硬連結實際配置量分列於 `cache.json`。

## 信任邊界

1. H20 驗上一包外部、內部清單、全部 189 個歷史程式檔、`audit.json`、原機帳冊、原型與本輪輸入。凍結 OpenCLIP ViT-B-16-plus-240，沿用 laion400m_e31、FP32、eval、TF32 關閉的舊位元。逐鍵 `blind19.inputs`、`blind19.features` 驗 870 份收據、時間軸、三層、批次和裝置來源，重複組逐一比對向量摘要。只匯出 J14 與 CLS。六個私有測例覆蓋無可用格、單／雙／三尺度、兩種裝置和重複組。`tests20.py` 直接呼叫本輪 `check_host`，另在原環境以同一批 NPZ 跑 CLI。
2. S0（2026-12-28 13:32:16 UTC）釘選盲分、環境、舊帳冊與評分器、假設、抽樣及停止規則。受限程序以 Landlock 限制檔案讀取；驗證舊輸入、原始向量目錄、身分、舊分數、標記和官方窗均不可讀。輸入清單中僅有匿名鍵及摘要。六條曲線與遮罩、逐尺度的原索引、替身、距離、可信、峰值與觸發標誌均由未改的 `rank20.predict` 產生。首末格不查詢，尾部不延伸。先正序再反序重播，每個陣列逐位核對，13:33:23 UTC 完成 S1。
3. 獨立程序檢查全部 870 鍵、輸入與輸出摘要、時序、時軸、四個遠區、錯配移位、聯集遮罩和實際改分。13:33:58 UTC 完成 S2，才允許本輪讀取真值。S0、S1、S2、工作表與帳冊完整摘要見 `audit.json`。
4. 所有正式紀錄按同一檔、同一標記與官方窗檔摘要、相同評分器、float64 曲線位元組核對。舊 40 臂另驗；本輪 5,220 筆中，3,103 筆實算，2,117 筆同檔共用。沿用原生 `get_metrics` 與 `generate_curve(...,'opt',250)`，核對 AP、Standard-F1 和常量處理，容差 1e−9。42 個來源長度兩端鍵 × 7 臂反臂序無快取重算。中央逐工作鎖，傳送到既有分片的只有記憶體中的匿名曲線及驗證所需摘要，不跨機寫快取。
5. 14:13:39 UTC 最後一筆收據落盤，從建立工作表起計 2,377.67 秒。三個工位池的作業時間合計 116,970 秒，約 32.49 工時，含通訊。14:13:48 UTC 封存正式帳冊，14:14:36 UTC 產生第一份完整主表。分片 0、1、原機依序完成 1,187、526、1,390 筆實算和 67、44、183 筆重算，總計 3,397 筆。

## 表格口徑

- `ranking`、`paired`、`cluster`：Full822 原生 NONE 的 R20−J14、C20−J14 共用 23 來源、PCG64(16)、10,000 次有放回整來源抽樣。每次以總差除以總檔數，取 2.5% 和 97.5% 線性分位，中心化雙側 p 加一修正，只有此二項做 Holm。作者 F1 先在來源內加總，再等權平均。來源編號只在該面板內有效。`worst5` 取最差 ceil(.05n)，`trim` 去兩個最大正貢獻來源；正貢獻不足兩個時只去存在者。單一來源不估來源區間。
- Full822＝U350＋New472；New472＝New248＋YAHOO224。NoYAHOO 和 NoUCR 從 Full822 整個移除該來源，Unique 依舊輸入摘要每組取匿名鍵排序首檔。All870 及 Tuning48 只描述。`strata` 沿 D19，length 分界 2,640、50,000；陽性率分界 .001、.01、.1；官方窗除事件中位長的分界 .5、1、2、10。scales 是舊幀供給，active 是可檢索尺度數。`overlap` 同時報舊一對一及全組長減中差，後者按可配長檔數加權。
- `retrieval` 的距離分位按查詢計。`trigger` 依尺度、原峰中秩五分位、中央真值類別統計；相同事件優先，異類共存列 mixed。`same/other/normal` 為四個參照的分類，`multi` 是同一長件在至少兩個入選遠區重現。`real` 只計本尺度觸發且至少一點實改的格。跨尺度可重複，`edits` 依聯集只算一次；`rank_changed` 是最終中秩改變的點數。`worst5` 為各臂自己的最差檔組。稀疏交叉格少於五檔隱去數值，空格與無支援另列，`all` 保留總數。
- `trigger.multi` 限於查詢本身所碰到的長件。`reference_overlap.repeated` 放寬到**任何**長件在至少兩個參照中央重現，包含查詢以外的長件；每次查詢最多算一次。`repeated_hits` 再限當臂觸發，`hit_files` 計這些觸發分布的檔數。`support20.py` 直接讀 S1 的參照索引，另用合成長件核對。兩項補充診斷的 CPU 秒數見 `audit.json` 的 `detail_cpu`、`support_cpu`。
- `pair_cost` 以每檔為界，正例分單點、2–60、≥61，正常點分距陽點 ≤60 和 >60。每對記 0、1、2；正差為變差。mean 是有支援檔先除以兩倍有效對數的平均，rate 是加總後再除。拆平手採舊、新分數字典序，strict 為餘額。`top` 的 1% 用先早、先晚與同分比例分攤，250 個原生閾值另計。這些統計無法直接分解 VUS-PR。
- `detail20.py` 在兩張 D20 帳冊完成後獨立執行。`anchors` 計算完整查詢可見的遠區候選數，未重做檢索。`mechanism` 合併六格再算逐檔點對代價。每條曲線各取 250 個原生閾值，比較相同序號下的入選集合；in、out 是點 × 閾值的毛進出次數，crossed 是入選次數有變的點數。low_lifted 指原入選不超過 125 次而入選次數上升的陽點，僅作描述，不能視為警報救回。這兩表另留摘要後併入 `public2`，原 `public1` 全部保留，未更動任何分數或門檻。
- `alarm` 等表沿 `alarm19.analyze`。Bi／CAP240 各驗固定 .1、.01、.001、同方向 M2 .1 等點與等框等點。w0 到 w5 對應權重 1、.5、.25、.125、.0625、0，fallback 是完全退回比例。Q_ 是映回 J14 經驗分位的影子版本。對 M2、J14 分別按事件 ID 直接比對，涵蓋兩種首峰、單點容差、長件母框相交邊、覆蓋、破碎和密集全中。另從原輸入重播鎖定的生產輸出，逐檔核對既有摘要。
- `oracle` 庫為舊 20、加前輪六臂、加六個舊控制、加兩主臂、加兩錯配、加兩錯位。每檔四格重新切框，依序加入長件接觸、平滑峰、原分峰、覆蓋、每條長件相交邊、單點與短件接觸及兩峰和密集全中的無毛失條件，最後再要求逐檔正常點與空框不增。八層均有 M2 可選。這是逐檔使用真值選擇的上限，沒有解全域 F1 最佳化，也不回饋盲分。
