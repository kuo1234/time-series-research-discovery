# NIGHT16.1｜ALL870 補測

採用[官方四份清單](https://github.com/thedatumorg/TSB-AD/tree/2d7471eb05d94061bdb5ffbbc38741201124e9e9/Datasets/File_List)。完整評估集 Full822 是補測主要面板；U350 沿用原預設評估，All870 含調參資料。各組資料先前均已曝光。

|面板|檔數|點數|17 臂組合|
|---|---:|---:|---:|
|U350|350|18,160,361|5,950|
|New472|472|13,344,977|8,024|
|Full822|822|31,505,338|13,974|
|Tuning48|48|2,262,879|816|
|All870|870|33,768,217|14,790|

另列 New472 四個來源及排除 YAHOO 後的 New248。各表按官方檔數加權；來源宏 F1 先合併每個來源的計數再等權。`rank_values` 的三指標各自排序，僅提供互斥面板，無跨指標檔案對應。`paired` 的原生與查閱差按檔均，宏 F1 差按來源均；只有一個來源時不推區間。成本表內重用 U350 指正式評分的沿用；預測另外完整重建以核對相等。`opt_shared` 包含在 `opt_reuse` 內。

正式評分沿用 U350 的 5,950 筆；新增 8,840 筆當中，2,357 筆快取相符、6,483 筆新算。新增檔內 6,506 條相異曲線各重算官方 opt-250，另有 2,334 筆同檔同曲線共用結果。全體共 10,975 組相異檔案與曲線。`cost.csv` 多工時間取最久一工，記憶體取各工最大值；NA 表示未獨立量測或不適用。U350 原始計分成本見原發行。

## 追溯

* [預測規約](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8127261557)與[開標前摘要](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8129534228)。合核、GitHub 公告與開標時間依序為 Unix UTC 秒 1798402636.6216226、1798402650、1798402664.207973。`freeze_public.json` 為僅含摘要及時間的合核檔。
* 匿名 ZIP 比對外部 SHA-256 後，在解壓根目錄執行 `python3 -IB verify_public.py`。檔數、檔均、加權回歸、來源 F1、事件增減、同額、單窗共用及配對總差均由公開資料核對。逐檔標記、評估窗及相異曲線核對只在原機進行。
* 原機具權限重播時，將 `night10/gpu/cache.py` 原樣部署為 `night16_all870/gcache.py`，`night10/universe/stage.py` 原樣部署為 `night10u/stage.py`。另需原機視覺快取、引擎、權重、評估環境與歷史封存。重新產生隨機鍵時需另行固定新摘要並公告。使用新目錄，勿重用已開標收據。
* `prepare.py` 匯出不含檔名的 520 份正規化輸入。`gpu.sh smoke` 及 `gpu.sh full` 參數依次為輸入摘要、引擎目錄、權重。`visual870.py` 讀原視覺封存及定位。`blind870.py overlap VISUAL`、`verify_overlap.py OVERLAP VISUAL` 通過後執行 `blind870.py new VISUAL DEEP`。
* 開標程序從 `night14` 透過 `bash ../night10/run.sh` 執行。先 `score870.py bind MATCHED NEW`，公告並核 GitHub 建立時間後才能 `score870.py open PUBLIC EPOCH`。`workers.sh` 接受工作名（native 或 alarm）、開標摘要、工數和新日誌目錄，內部逐工申請共享名額。最後 `report870.py OPEN U350_LEDGER public`、`audit870.py public LEDGER`。`test870.py` 可獨立在科學運算環境用合成數據驗算。
