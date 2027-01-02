# 原機交付　一次實驗，一個 ZIP

[總計畫](README.md) · [實作與測例](IMPLEMENT.md) · [合成](SYNTH.md) · [驗收](EVALUATION.md)

**請在原機完成實作、測試及計算後，把公開結果打包成 `clip_context_v1.zip`，連同 `clip_context_v1.zip.sha256` 上傳本 repo 的新 pre-release，再到 [PR #123](https://github.com/kuo1234/time-series-research-discovery/pull/123) 貼兩個下載連結與摘要。** 不覆蓋舊 release，不向 TSB-AD 投稿。合成未通過也交同名包，保留失敗證據，U 明記 `NOT_RUN`。

## 1　需要寫的原機程式

交一份實際執行的程式碼和最短重現說明。至少涵蓋生成器、拆分及查重、匿名資料轉接、四種讀出、無標記推論與封存、舊評分器白名單差異、指標、配對統計、判決與驗包。每一步列命令、輸入、輸出、退出狀態、可否續跑及環境變數名稱。固定舊程式可以提交版本及摘要索引，不用複製整個倉庫。實際程式若另行提交，附不可變 commit 連結及檔案清單。敏感路徑用環境變數代替。

原機流程依次為 `test → dev → freeze → confirm predict → seal → confirm score → M,D → U predict → seal → U score → CPU audit → verify → pack`。前置檢查或合成未通過時跳至可做的稽核及交付，不產生空白成功表。

## 2　ZIP 最小內容

允許等價檔名或 CSV 壓成 `.csv.gz`，請在 README 對照。文字 UTF-8，CSV 含標頭，機率及原分數保留全精度 0–1，百分點差欄尾加 `_pp`，其餘差明訂單位。原始數量用整數。空值附原因，時間用 UTC。每個表有階段及唯一鍵，不能把複本、方向、分數層或同名方法混在一起。

### A　所有批次必交

|檔案|最低內容|
|---|---|
|`README.md`、`protocol.json`、`freeze.json`|本計畫原設定、實際版本與偏離理由。開始、確認鎖定、預測封存、首次讀取真值和完成時間。列已曝光的資料與是否曾改版，確認與 U 分開|
|`code/`、`environment.txt`、`commands.txt`|上述實作與測例、版本及摘要、Python 和套件、CPU／GPU 類型、權重摘要、精度、執行緒及分塊、實際命令|
|`checks.json`、`tests.csv`、`errors.csv`|逐項預期／觀察／狀態、N0 與零混合差、慢版及分塊差、同批摘要、非有限值、資料洩漏測例、名冊與統計檢查、例外、重試和缺件。無錯仍交表頭。跨機未做就寫 NOT_RUN|
|`receipts.csv`、`time.csv`|每階段、匿名鍵、方法、方向、輸入、共用 token、未平滑點分、H、三檔遮罩／段／峰的摘要索引，dtype、形狀、序列化規則、快取來源、實際編碼／匹配／評分時間與記憶體。共享成本只計一次|
|`decision.json`|M、D 各原值、分母、條件、通過與原因。U 各表的 V、F1、R、L、`stable_both`、警告、總判決。未執行者寫 null 與原因，列缺件清單|

### B　合成必交，開發與確認分列

|檔案|最低內容|
|---|---|
|`synth/manifest.csv`|split、family、base_id、module、variant、匿名 key、種子、T、支撐寬度及題型、底圖／配對摘要、重複檢查。合成答案可附生成參數和區間|
|`synth/pairs.csv`|每查詢 × 方法 × 分數層一列。兩庫配對、背景、峰有無、寬、預期反轉、查詢像素與 token 一致性、中心像素多重集、兩邊 z、δ、平手、方向得分、同背景比率|
|`synth/neighbors.csv.gz`|M 的量測欄兩庫完整入選三筆，列查詢 j、r、k、S 的 k′、排序成本、左右四欄距離、原中央及實讀距離。N0 不虛構實例。D 另交固定抽樣及失去／新增短事件附近的診斷|
|`synth/mechanism.csv`|兩類方向、各族、寬、整體正確率、原始與混合差、C 對 G／S／N0、區間、刪族、平手、M 放行|
|`synth/stages.csv.gz`|D0 對 D1–D7 的逐題像素、token、P、回投、平滑、峰和閾值差。正常峰被碰、回退、近鄰碰到異常、合段與偏移旗標，含失去或未中的事件|

### C　長序列共用表

合成放 `synth/`，U 實際執行才放 `u/`。各方法用 `N0,ctx_center,ctx_flank,ctx_swap`，方向 `F,Bi`，α 固定字串 `0.1,0.01,0.001`。至少有逐檔、來源和 ALL 三層所需資料。合成來源為背景族。U 逐檔只交 U350 一次，以子集旗標重建 U279、U281，彙總列各自範圍。

|檔案|最低內容|
|---|---|
|`roster.csv`、`references.csv`|匿名 key、來源、T、w、有效性、U 原序與 dropna 數、範圍旗標。每檔窗數、參考數分箱、各類回退原因與比例、有效格占比、三窗占比、兩路選中相同率、S 同窗與欄映射核對、分數尺度。原機保留抽樣用的完整窗索引|
|`series.csv.gz`、`metrics.csv`|逐鍵與彙總，方向、方法、mode、α、指標、權重、值、總檔數／雙類／有效／缺失數。官方九項、三檔固定八項、作者與一對一事件計數、各群三個 F1、最高值及全部並列 α|
|`risk.csv`、`events.csv.gz`|每檔或可重建的計數及每群合計。TP、重複 TP、最大匹配、FP、FN、outside、正常點、警報、全漏、空報、純正常、合段和破碎。事件用檔內匿名 ID 和寬度組，按方法列 covered／exact、相對 N0 的得失與原因，不必公開真實座標|
|`matched_k.csv`、`swap_peaks.csv`|等量前後逐檔原段數、K、FP、outside、FN、三寬覆蓋及標中，K=0 狀態。N0／C 的兩種段乘兩種定位，原段與遮罩不變檢查、事件得失|
|`paired.csv`、`drop_one.csv`|比較雙方、指標、分母、權重、原值、直接差、配對區間、抽樣摘要、有效次數、來源勝平負、逐一刪除來源後的差及最差來源。合成按底圖及刪族。U281 僅描述，無須另抽|

**U 額外項目**　`u/release_gate.json` 指向合成判決與原鎖定版本。`u/overlap.csv` 列原排除 71 鍵、整條／子段／部分常數分類。`u/official/Uni_<method>_<direction>.csv` 每組每方向一份，共八份，各有 350 列匿名 file、Time 與九項。交 `u/n0_replay.csv` 對照歷史 N0、同版重播和不符原因。未做 U 時只需 `decision.json` 說明，不建立假的 U 預測。

**原機私留**　真實原檔名、標記與座標對照、原波形、渲染圖、權重、原始 token、每條點分、H、各段與峰及逐窗明細留原機供補查。逐檔四路未平滑點分建議另存 `private/local/<key>.npz` 並保留 SHA-256。大檔 token 可在各方法算完、封存摘要、重播核對後釋放，保留重建方式。不要把工作目錄、個資、憑證或上述私有內容整包公開。

## 3　驗包、上傳與留言

先用本輪驗包程式比對應有名冊、方法鍵、行數、唯一性、每一關的分母、子集、門檻原值及判決。每一個成員都須有可說明的用途。下列命令在原機完成匯出和人工檢視後執行，使用 [舊 nf_export.py](https://github.com/kuo1234/time-series-research-discovery/blob/edfcc62793975e5aac13017b3f2fb9ee16e8c808/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/neural_fusion/driver/nf_export.py) 和同版本 nf.py，僅處理打包、隱私掃描和校驗。請使用未啟用 Python 最佳化的環境。

~~~bash
set -euo pipefail
: "${WORK:?set experiment directory}" "${NF_DRIVER:?set pinned driver directory}"
PY="${PY:-python3}"
PUB="$WORK/public"
OUT="$WORK/out"
NAME=clip_context_v1
mkdir -p "$OUT"
test -s "$PUB/README.md"
test -s "$PUB/decision.json"
test -s "$PUB/checks.json"
test -z "$(find "$PUB" -type l -print -quit)"
test ! -e "$OUT/$NAME.zip"
test ! -e "$OUT/$NAME.zip.sha256"
"$PY" -B "$NF_DRIVER/nf_export.py" scan "$PUB"
"$PY" -B "$NF_DRIVER/nf_export.py" pack "$NAME" "$PUB" "$OUT"
(cd "$OUT" && sha256sum -c "$NAME.zip.sha256" && unzip -tq "$NAME.zip")
"$PY" -B "$NF_DRIVER/nf_export.py" verify "$OUT/$NAME.zip"
~~~

檢查 ZIP 無重複路徑、絕對路徑或上層跳轉，內部 `SHA256SUMS` 覆蓋所有其他成員。新 pre-release 標籤建議 `s12-clip-context-v1-<實作短SHA>`，上傳 ZIP 及外部校驗檔。核對遠端 bytes 及 GitHub asset digest，無 digest 則重新下載驗 SHA-256。若修正另發版本，保留原包。PR #123 回報可用以下格式。

~~~text
純 CLIP 背景匹配 v1　實作 commit ……　總判決 ……　偏離／例外 ……
合成 M　額外峰／缺峰方向，C 與 G、S 差及區間 ……
合成 D　VUS-PR、實際與等量 FP、單點及 2–60 點 covered／exact ……
U350、U279 分兩行　C Bi 對 N0 Bi 的 VUS-PR、作者 F1-max、差、95% 區間、刪一最低差 ……
固定 0.1　FP 段、outside、FN、全漏、等量 FP、短事件覆蓋與標中、原命中失去幾件 ……
固定段換峰結果 ……　V／F1／R／L ……　若未跑 U，原因 ……
ZIP 連結 ……　bytes ……　SHA-256 ……　校驗檔連結 ……
~~~
