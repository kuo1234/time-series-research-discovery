# 原機執行與回傳｜NIGHT21 v1

[規約](PLAN.md) · [工作依賴](jobs.csv) · [入口](README.md)

## A　先做接線與資源盤點

以 PR #128 的 `71995c883a65aa00ac85549638532ddec9d7323d` 審查後版本為背景，另建 `night21/`，不可覆寫歷史資料。原機實驗人員負責所有運算。計畫包提供盲分、GPU 提取、定位與核對函式，仍需接上原機的帳冊、權重、程序隔離、資料匯出、逐件求解器、原生評分與發布。交付時計畫原型尚未試跑，請先執行下列原機測試。

1. 下載計畫 ZIP 及同名外部 SHA-256，先驗摘要並拒絕重名、絕對路徑、越界與符號連結。解壓至乾淨目錄，進入 `night21_plan/`。原機原有 Python 3.12 與 NumPy 1.26.4 可優先使用，保留斷言。紀錄 Python、NumPy、SciPy、torch、open_clip、CUDA、driver、GPU、原生函式及整個容器摘要。
2. [NIGHT20 結果](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-night20-b6bd272e) SHA-256 `3a52dccba42a932fa6ab81f8dcd133f93cc2e1ce00b74ba833aa3e564de6ab2c`。驗外部與內部清單，再跑原驗收器。接 `night20/native20.Batch`、`ledger20`、`shadow20.ARMS`，重現 870 × 46 舊帳冊，舊 R_SHIFT 使用 R_SHIFT_legacy。用原 `night19/freeze19.py`、`night16_all870/visual870.py`、`night18/loc18.py` 取匿名渲染輸入、幾何、母框、D0、PEAK、CTX、keep、H18 及所需歷史分數。只給各程序需要的欄位。
3. 信任端驗 `night19/freeze19.py` 固定的引擎、frame.npy、權重 SHA-256 及原 gcache hook。程式不同先報差異，核對後另封。原始對照如下。

|項目|SHA-256|
|---|---|
|eng.py|`e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee`|
|frame.npy|`276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9`|
|權重|`f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`|
|原機 gcache.py|`b936a00618e674ff5eac15be8f510c159a2afeb3ab625a30a929f7f4338a2ee2`|

```bash
# CPU shell, in night21_plan/
umask 077
export CUDA_VISIBLE_DEVICES="" NUMPY_MADVISE_HUGEPAGE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c SHA256SUMS
python3 -B test_host.py -v
python3 -B host21.py estimate "$PRIVATE/lengths.json"
python3 -B "$NIGHT20_ROOT/verify_public.py" "$NIGHT20_ROOT"
```

`lengths.json` 只含依原匿名鍵排序的 870 個整數長度。`estimate` 回傳全檔各尺度幀數、padding 與白圖槽數、三層空間特徵本體 bytes、每裁切幀數及單一追加池的上界。需另計索引、檔案開銷、對照新池、合成、F21、重播、分數及原生評分。原機以實測吞吐估時間，不預設夜間能跑完。對每種 W 實測一次最長檔的記憶體及 I/O，封存實際分片與保留空間。限制沿原機 VP4 配額、單工單執行緒及既有 GPU 鎖。允許分批及斷點續跑，不用成果挑子集。

## B　新增 GPU 和 CPU 的接口

GPU 在另一 shell 使用原有 CUDA 環境、離線本機權重、FP32、eval、禁 TF32 和 autocast。載入 `night19/blind19.g` 對應的 gcache 模組，核對是原版 encode。原型假定 g.setup 已掛好第 4、8、12 層，回傳按層順序的三個單位 patch 張量。勿先呼叫 scene19.cls_batch 或再次安裝重複 hook。原機包裝器在有讀權的獨立渲染程序執行下列接線，`x` 是已核摘要的原版正規化一維陣列，`record_hashes` 由原機記錄每批起點、影像及描述張量摘要。

```python
import space21 as s
import locate21 as loc

g.setup(dict(engine=engine, weights=weights))
g.net.requires_grad_(False)
global_bank = s.extract(g, x, s.GLOBAL, batch=32, on_batch=record_hashes)
s.save(new_private_file, global_bank)
# Repeat for each distinct 120-sample crop from the sealed proposal list.
a0 = loc.zoom_start(window_start, len(x))
zoom_bank = s.extract(g, x[a0:a0+120], s.ZOOM, batch=32, on_batch=record_hashes)
s.save(new_zoom_file, zoom_bank)
```

- 原型每次擷取有全白基準一批，批尾以白圖補滿，實圖和填充數分報。多窗提速可共用相同權重與同批次白圖或跨裁切併批，先證明同裝置、同槽位輸出與原版逐位相同，否則固定批次與槽位另封。原型以單檔或單裁切為記憶體單位。對最長檔可按層及幀分塊暫存；投影分位必須在完整同檔同格網計算，禁止各分片局部排名。
- 每個收據綁定匿名鍵、父輸入摘要、模型、圖軸、渲染、起點清單、格網、W、層、裁切原點、batch、dtype／shape、token、特徵檔、裝置及 S0。舊紀錄能否沿用由原機判斷。CLS、近鄰分或行平均不足以復原本輪空間描述。同內容可共用實體結果，但 870 個鍵各有獨立映射與證明，不得把標記也視為相同。
- 全部視圖取自同一正規化，不按局部重新拉高訊號。原機另用 hook 對每層驗序列軸長 226，去掉 index 0，核 row-major，對照每行描述的獨立慢算。驗 batch 1、7、32 的最大差、順位翻轉與實付峰變動。正式以 32 為準。若兩裝置不一致，按原機預先鎖定的裝置規則保存證明，不依結果挑裝置。

CPU 端每個特徵包只有 `t{W}` int64 和 `w{W}_l{L}` float32，均長度驗收。先驗外部私有收據。示範重播命令如下，每個輸出路徑須全新。

```bash
python3 -B host21.py read "$BANK" "$N" "$NEW_CURVES"
python3 -B host21.py read "$ZOOM_BANK" 120 "$NEW_ZOOM" --zoom
```

全檔輸出 `space21.ARMS` 各一條長 N float64、每個 W 一張 `dual{W}` 布林遮罩。裁切輸出 `MICRO` 九條各 120 點及支持遮罩。另存得分分尺度、支援 W、雙視圖可見性與平頂摘要。`host21.py` 僅重播特徵，不讀真值、不連接 GPU。原機照下列介面接回歷史程序。若分片時間有限，先跑兩主臂及 ONE、MIS、POOL、60，另兩層只延後原生評分，盲分和控制仍須全部封存。若無法完成，全案標 INCOMPLETE，各表保留預定分母。

|接口|原機需完成|
|---|---|
|`locate21.tracks(n,starts,zoom)`|zoom 是同臂以裁切起點為鍵的 120 點軌跡，取回每窗 61 點。以絕對起點加回偏移，不使用裁切內的相對位置付款|
|`replace(n,starts,old,p0,track)`|只給已重播的五窗及 25 枚 O。J14 等歷史臂按 a:a+61 切片，少窗走外層原解。記 offers、attempts、fallback、marks 與逐步淘汰理由|
|`supply(score,boxes,first,ctx)`|first 是原 PEAK 窗**起點**，ctx 是最多十窗。無母框或無合法 PEAK 時依舊規約保留原解。另核與 `shared.outside` 合法域一致|
|`window_trial(n,starts,old,extra,score,tracks_by_window)`|starts 依原 CTX 優先順序，含原五窗及新增窗的 Z21 軌跡另給。先驗所有排除和實付條件|
|`secondary(case,score)`|沿 H18 首框同額付款。先核 `bridge18.seal`；另跑同框原二選項限制版|
|`phase21.intervene / fixtures`|固定 32 張含白圖，去 padding 再計分。原機需實作像素放大、行打亂與相同槽數重算控制；資料產生、推論、開標分程序|
|`post21`|只交評估端，來源重抽、同額事件及寬鬆界。另接原生與作者計分、完整窗邊／毛失、可行性證明、配對表與驗收器|

## C　盲端隔離、封存與原機測試

1. **H21_setup。** 舊帳回歸，測無尺度、單尺度、三尺度、重圖、長序列、常量、密集及檔端。真實接線樣本由幾何或匿名順序選，禁止用結果調整。`test_host.py` 包含獨立逐點回投、投影雙尾慢算、常量和平臺、錯軸、NaN、交換、換窗與毛失。原機另驗 GPU 真實輸出，以及 W15 的 15 個點各佔一欄、單點跨 patch、相鄰兩窗衝突、0 額窗、重疊尾窗與少窗退回。合成合約測試不能取代真實接線。
2. **S0。** 封此計畫 ZIP、實作 commit、父鏈、程式及環境、870 鍵、42 抽查鍵、模型、原生評分器、兩主臂、全部控制、支付規則、停止條件與 CPU／GPU 預算。若修改原型，保留差異與原因，先修測試再重封。按 [jobs.csv](jobs.csv) 執行。歷史 D21 只能讀舊收據。渲染程序不讀標記，空間排名程序只讀匿名特徵；定位程序另接盲幾何和原支出。三者都不可讀來源、評分窗、歷史命中表或真值。
3. **S1。** 全部 870 鍵、14 臂、定位決策、校驗組、真實與合成對照封存。以反檔序 CPU 重播，核點分、支付、單視圖遮罩及摘要。抽查 GPU 對同圖重畫，不把時間反轉誤當反檔序。先在 #128 留 UTC、S0、S1、實作 commit 與鍵數，禁止曝光分數後改付款。
4. **S2。** 另一程序驗公告與時間鏈後讀真值。原機以 `native20` 同版本評分。新臂 870×14 的收據和歷史 870×46 分開，新算／同檔共用／舊引用各自對帳。沿原 42 鍵的來源最短、最長兩端，J14 及 14 臂反序無快取複驗。原生差 >10⁻⁹、少一臂、混入測試調整集或標記提前可見即列 INCOMPLETE。不得用 J14 補缺。
5. **獨立驗收。** 另建慢算器核起點、尾窗裁決、白圖、欄序、兩種 profile、26 方向、原分回投與單換。負測試含交換同形狀錯層、漏幀、錯貼裁切、跨檔共用、偽雙視圖、遮罩錯移、重複鍵、漏一個失敗檔、變更付款、少長件交集、錯分母、以真值上限冒充盲成績。每張關鍵表至少破壞一格驗拒絕。公開核驗與原機私有驗證分欄。

## D　結果包與回報

完成交 `night21_results_v1.zip` 及同目錄 `night21_results_v1.zip.sha256`，ZIP 內唯一根目錄 `night21_results_v1/`。**與本次提供的計畫 ZIP 分開**。資料齊全再標 COMPLETE，技術失敗或部分完成仍須附可重現的失敗紀錄。所有未跑組填狀態與理由，NA 不當成零。

|公開成員|必要內容|
|---|---|
|`README.md`、`protocol.md`、`decision.md`、`deviations.md`、`commands.md`|版本、復現命令、主次假說、封存公告、成敗和未跑項。明列歷史曝光及原作可比性|
|`manifest.json`、`audit.json`、`jobs.csv`、`code/`|計畫與實作 commit、父 SHA、S0/S1/S2 UTC 和摘要、環境與依賴、匿名鍵集摘要、實跑程式及修訂差異。留相對匯入路徑|
|`cost.csv`、`frames.csv`、`cache.csv`、`blind_checks.csv`、`regression.csv`|每階段裝置、牆鐘／CPU 秒、尖峰 RAM／VRAM、磁碟、每 W 幀數、去重、白圖與 padding、重畫、hook、原 46 臂回歸及摘要對帳|
|`native.csv`、`ranking.csv`、`cluster.csv`、`paired.csv`、`stress.csv`、`gap70.csv`|各面板、臂、來源內序、檔數和未捨入 VUS-PR／AP／Standard-F1 加總、配對總差、CI、p、Holm2、逐來源移除、.69／.70 點估與下界、距目標總分|
|`d21.csv`、`strata.csv`、`phase.csv`、`support.csv`、`top.csv`、`synthetic.csv`|舊 C20 去重後得失、遮罩面積、單／雙視圖、錯位、像素與時間相位、尺度／層、峰偏差、低盛行率、背景反例、合成配對結果|
|`alarm.csv`、`f1_source.csv`、`gain_loss.csv`、`parent_edges.csv`、`dense.csv`|方向、預算、臂及比較對手，作者 F1 原始三個計數、一對一與逐點 TP／FP／FN，實付、正常點、空框、長短件及逐框毛得毛失|
|`proposals.csv`、`window_transfer.csv`、`paid.csv`、`guard.csv`、`inside.csv`、`location_source.csv`|Z0／Z1／H21 分列。已見、不可見、提案第一第二順位、幾何拒絕、捐點、接縫退回、支付、正常、重複、精確、近失與舊命中分解。按來源附可加總計數|
|`oracle.csv`、`oracle_source.csv`、`witness_checks.csv`、`status.csv`|自由到保成本各級候選數、可行檔、強制、同解最大、上界與 gap、無解／逾時、見證摘要、排名／警報／定位逐項門檻|
|`verify_public.py`、`verify.log`、`tests.txt`、`SHA256SUMS`|離線重算與負測試，內部清單涵蓋除自身以外所有成員。外部 SHA 對整份 ZIP|

共通欄位用 `version,panel,arm,reference,mode,policy,n,missing,status` 加分組與指標。來源表加 `group,units,total`，原始整數完整保留。點數、事件、框、邊、群、檔數分母分欄。另附小樣本合併規則，不能藉稀疏交叉表還原個別紀錄。私有保留完整逐檔映射、軌跡、事件 ID、分數、求解見證及批次收據；**禁止公開原序列、圖、權重、逐點分、可還原座標、私有路徑和 token**。如需補件先報缺哪張匿名表。

原機在公開暫存目錄的上層執行。先完成去識別、拒絕符號連結、關閉 bytecode 並清除非交付檔，勿在私有工作母目錄直接打包。新驗收器需支援傳入解壓根目錄，先驗內部清單，再從來源表重建主判定、成本與保護；輸出只寫 stdout。

```bash
set -eu
name=night21_results_v1
test ! -e "$name.zip"
test ! -e "$name.zip.sha256"
test -z "$(find "$name" -type l -print -quit)"
(
  cd "$name"
  find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
)
python3 -B "$name/verify_public.py" "$name"
zip -q -X -r "$name.zip" "$name"
unzip -tq "$name.zip"
sha256sum "$name.zip" > "$name.zip.sha256"
sha256sum -c "$name.zip.sha256"
clean=$(mktemp -d)
unzip -q "$name.zip" -d "$clean"
(cd "$clean/$name" && sha256sum -c SHA256SUMS)
python3 -B "$clean/$name/verify_public.py" "$clean/$name"
```

上傳 pre-release 後從發布連結重新下載核 SHA。請在 PR #128 貼實作 commit、兩個下載連結、bytes、外部 SHA-256，並列 Full822／U350／New472 原生分數及配對區間、.70 判定、四格 F1、正常點、空框、舊事件毛失、單點與密集雙中、Z0／Z1／H21 實付、控制、資源與停止建議。無須回傳私有答卷或另開 VLM 任務。
