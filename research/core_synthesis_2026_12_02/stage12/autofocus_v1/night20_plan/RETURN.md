# 原機執行清單與回傳格式

## 由原機實作

- 另建 `night20/`，沿用 NIGHT19 的可信輸入整理、受限盲分、正反重播、開標、原生評分、分片鎖、警報重切、彙總與公開驗收。依 [PLAN](PLAN.md) 更換臂表、版本、任務數與判定。不得改舊資料夾或將 NIGHT19 的 PASS 當作新驗收。原型提供盲分核心與開標後點對診斷，尚未接到原機私有資料和排程。
- S0 前核對上一輪 ZIP 與原機帳冊，原生指標收據重用由原機判斷。真實樣本至少含無可用格、單尺度可檢索、三尺度可檢索、重複輸入與兩種裝置。私有測例 NPZ 合併 `J14` 與原幀鍵 `w60_l4`、`w60_l8`、`w60_l12`，同理含適用的 W240、W960。檔內標記和原序列不匯出。原始 `t60/t240/t960`、每層摘要與裝置收據由外層單獨核對，原型只見向量。
- 原型的 `records[W]` 依格序保存 `high`、`flags`（R、C、R_BREAK、C_BREAK 四欄）。`ref/rewired/trust/fourth/typical` 只列內部格，第 r 列的查詢是 t＝r+1。參照索引為本尺度完整格零起算位置，對應原機第 2t 幀、點區間 [tW,(t+1)W)。殘尾不延伸。後處理只依此還原，不再檢索一遍猜測索引。
- S2 後用 `post20.pairs(y, J14, curve)` 消費點分。group 1／2／3 為單點、2–60、≥61。zone near／far 以距陽點 60 分界。必須滿足 `new_cost2-old_cost2 = tie_delta2+strict_delta2`，且六格 pairs 合計等於正點數×正常點數。這些量用整數儲存，不要跨檔做點對。逐檔平均先除 2×pairs，零分母單列。
- 較嚴格的逐檔上限需要舊 20 臂、六個舊新增臂、六個舊控制及六個新臂的四格逐件／逐框證明。已有證明不足時按原曲線串流重切，可逐檔棄去細節、保留釘選摘要與合格位元。不可用來源總失或兩筆對 M2 的差推測逐檔可行性。缺的診斷列 INCOMPLETE，與已完整的主檢定分開。

## 最小測試

在計畫目錄用原機環境執行，CLI 的路徑替換成私有實檔。`-I` 使本機 Python 路徑設定不干擾，若使用原環境須確認能匯入 NumPy。不要啟用 `-O`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python3 -IB audit19.py /private/night19_results_v1.zip
python3 -IB check_host.py /private/short.npz /private/medium.npz /private/long.npz
python3 -IB post20.py
```

本包已在公開 NIGHT19 壓縮包跑過獨立重算，也在構造資料跑過無參數 `check_host.py` 和 `post20.py`。原機另做以下三組驗收。

1. **正例與反例。** 以獨立慢速實作抽查每尺度首、中、末與最接近可信門檻的查詢。驗四個不同遠區、參照三圖不共點、平手取前、改同格 L8 不影響自身檢索、錯配不同錨點、SHIFT 同遮罩點數。測相同背景、反覆高峰、單一中央改變、單長件跨區、密集兩件、檔端、常量、平台和三個門檻前後一點。禁止把真實成績用來調門檻。
2. **失敗要被拒。** 錯檔、錯層或時間軸偏半窗、漏一幀、漏一鍵、串入原數列／身分／標記、摘要錯、NaN、零向量、漏臂、重複收據、跨檔錯誤共用、先開標後封存、分母 821 冒充 822、控制位移錯、同區原索引冒充錯配、將棄權檔刪除、舊證明缺邊。外層負責無法靠形狀發現的錯誤。回傳逐項 PASS／REJECTED／FAIL 及原因。
3. **公開驗收器。** 重算分區加總、同檔收據分母、曲線不變者的零差、兩主差和 Holm2、等點等框支付、三套 F1、點對恆等式、可行上限單調性、上限與主分分離。每張關鍵表至少改壞一格，驗收器必須拒絕。保留失敗和重跑記錄。只用公開資料能驗的事項才標作公開驗證。

## 必交檔案

每表附 version、panel、arm、reference、mode、policy、n、missing、status，另列相關分母。來源彙總可用面板內匿名序；稀疏交叉格比照前輪保護，留總量、壓抑格數和未分類數。無支援與零效果分開。

|檔案|必備內容|
|---|---|
|README.md、protocol.md、decision.md、deviations.md、manifest.json、audit.json、code/|實作 commit、環境、原型與實作差異、完整命令及實際執行程式、S0/S1/S2 時序、父摘要、假設與逐項判定、缺件|
|tests.txt、blind_checks.csv、cache.json、cost.csv|852／870、recipe 與摘要、尺度、缺幀、裝置、正反重播、隔離、重用、CPU 工時及牆鐘、峰值記憶體和磁碟|
|native.csv、regression.csv、ranking.csv、cluster.csv、paired.csv、stress.csv|舊／新／複驗筆數、最大差、每來源 comparison/group/n/total、三項排名、絕對及配對區間、兩主差與對照差、分母及所有敏感度|
|retrieval.csv、edits.csv、trigger.csv|逐尺度候選／可信／棄權、距離分位、四遠區、替身、參照碰真值型態、遮罩與實改、衝突、未動檔數、僅改 h 檔上限及實得分|
|pair_cost.csv、top.csv、strata.csv、overlap.csv|六格成本、檔均及總量、1% 與 250 閾值、長中配對、裝置及來源限制、兩種 125 檔交集|
|oracle.csv、oracle_source.csv|每層庫大小、可行量、勝者數、增量、控制庫、逐來源貢獻與去來源、M2 可行及巢狀檢查|
|alarm.csv、f1_source.csv、gain_loss.csv、parent_edges.csv、dense.csv、status.csv|固定系統不變證明、影子警報、來源內原始計數、四格支付、兩基準直接得失、峰／覆蓋／破碎／密集、停止理由|
|verify_public.py、verify.log、SHA256SUMS|可離線重算與拒絕測例，內部清單涵蓋除自身以外每個檔案|

**只上傳匿名彙總和可重現程式。** 原機保存私有帳冊、事件與框索引、座標、每檔遮罩、向量、曲線、原圖、標記與權重。不公開原檔名、私有路徑、細粒度識別鍵或主機連線資訊。

## 打包

使用乾淨目錄，先產生驗收日誌。以下命令在父目錄執行，不得沿用同名舊 ZIP。

```bash
set -euo pipefail
test ! -e night20_results_v1.zip
test -z "$(find night20_results_v1 -type l -print -quit)"
(
  cd night20_results_v1
  find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z |
    xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
)
zip -X -qr night20_results_v1.zip night20_results_v1
sha256sum night20_results_v1.zip > night20_results_v1.zip.sha256
sha256sum -c night20_results_v1.zip.sha256
unzip -tq night20_results_v1.zip
d=$(mktemp -d)
unzip -q night20_results_v1.zip -d "$d"
(cd "$d/night20_results_v1" && sha256sum -c SHA256SUMS && python3 -IB verify_public.py)
```

另檢查 ZIP 只有一個根、無重名與越界路徑。發布獨立 Pre-release，重新下載驗雜湊。PR #128 留實作 commit、ZIP 與 .sha256 連結、兩主差與區間、控制、誤報和峰值毛失、是否達 .69／.70、停止判定和未完成項。
