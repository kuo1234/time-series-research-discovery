# CPU 補查完成後的 ZIP 與 PR 回報

[總計畫](README.md) · [工作單](RUN.md) · [統計判定](METRICS.md) · [設定](protocol.json)

**請原機在計算完成後，將公開結果打成 `m2_n0_cpu_v1.zip`，另附 `m2_n0_cpu_v1.zip.sha256`，上傳到本 repo 的新 pre-release，並在 PR #123 貼下載連結。** 原 M2 release 保留不動。這次提交的是計畫，正式結果包由原機產生。負結果、未通過與缺件都要交代。

## 1　格式與覆蓋範圍

`out/` 專放可公開的成品。CSV 使用 UTF-8、有標頭，長表可 gzip。保持 float64 可逆精度，建議寫 17 位有效數字。分數與比例用 0–1，百分點欄以 `_pp` 結尾，計數和每萬點率分開。缺值保留空白並附原因。表名可對應舊流程，在 README 明列映射。

- 逐檔鍵 `key,method,smooth`，每檔只存一次，帶 `source,overlap,T,w`。方法 `N0,M2,B0_new,B0_old`，平滑 `NONE,F,Bi,CAP240`。主對照 N0、M2 全格必交，兩代 B0 是消融，若缺要明列。
- 警報鍵再加 `rule,alpha,merged,peak_source`。固定門檻 `fixed` 含三個 α，各有合併前後。`matched_points` 用同方向 N0 0.1，未合併。主峰 `raw_self`，跨方法選峰與舊版 `legacy_H_peak` 另表，不能覆寫。
- 整體表加 `scope,source`，範圍 U350、U279，合計用 ALL。F1-max 的 ALL 是來源等權，VUS-PR 主值是檔案等權，風險和事件率以合計分子分母計。必須寫明 `weight,unit,n_files,n_sources,n_valid,missing,status`。
- 若先交區間，請標 `PARTIAL_RANK_ONLY`，與最終包分開。無法完成時保留可核對的表和錯誤紀錄，勿以空白檔代表已完成。

## 2　ZIP 清單

|檔案|必要欄位或內容|
|---|---|
|`README.md`、`protocol.json`、`freeze.json`|主結論、使用的計畫 commit、原設定與任何偏離、實際命令、開始與封存時間、預測封存時間、評分器與輸入摘要、是否有缺件。保留計畫原檔，偏離另列|
|`code/`、`environment.txt`、`run.log`|實際執行的轉接、評分、統計、測例及打包程式，原依賴用 commit、路徑與 SHA-256 指明。Python、NumPy、pandas、SciPy、TSB-AD 版本、CPU 執行緒、快取、各階段耗時和續跑|
|`roster.csv`、`receipts.csv`|匿名 key、原順序、來源、T_raw、T、dropped、w、overlap、匿名相同訊號群、原輸入與標籤摘要、檔名配對狀態。逐臂 d、H、遮罩、區間、峰摘要和快取來源。原始檔名映射可留原機|
|`checks.json`、`errors.csv`|主清單、NPZ 雜湊與鍵檢查、N0 重播、原 M2 區間重現、官方最大差與對應鍵、單元測例、歷史基準差、重複訊號、缺值、刪一與有效抽數檢查。錯誤列階段、鍵、原因、影響及解法，無錯也留表頭|
|`direct_per_file.csv`|逐檔鍵、跨度、VUS-PR、原表值、重播值、絕對差、來源版本與計分狀態。每個平滑一列，無須按 α 或合併複製。若有快取明列證據|
|`direct_pairs.csv`、`drop_one.csv`|每一對照、方向、操作點、寬度、指標、權重、單位、分母、左右均值各自的區間、差值與配對 95% 區間、seed、重抽總數與有效數、勝近負及其單位、最差來源、刪一最低與最高、狀態。刪一表保留每個被移除來源、剩餘分母與差值|
|`source_metrics.csv`、`sensitivity.csv`|逐來源與 ALL 的排名、風險、固定 α 與 F1-max。來源等權、排除 YAHOO、長度層、同訊號等權、F、CAP240、合併、同點數與種子敏感度。各列標主分析或診斷|
|`f1_by_source.csv`|每來源每 α 的作者與一對一 TP、FP、FN、Precision、Recall、F1、零分母旗標。各自的 max、所選 α、所有平手 α。附固定三 α 的宏平均|
|`alarms.csv.gz`、`risk.csv`|前者逐檔、後者逐來源及 ALL。門檻或 K、報出點數、段數、段長統計、作者及一對一計數、重複 TP、FN、inside、outside、正常點分母、純正常檔數及觸發、空警報、全漏檔、切碎與共段。比率及配對差可放 direct_pairs|
|`events.csv.gz`、`event_summary.csv`|逐件最少交 Bi、固定 0.1 與同點數兩套、N0 和 M2。匿名 key、事件序號、寬度組、鄰近距離組、各方 C／P、交集警報 ID、最近峰距、保留／新得／失去及失去原因。彙總表交所有固定 α、方向、合併與同點數的 N、C、P、C/N、P/N、P/C、兩種四格轉移、舊命中保留率|
|`peak_swap.csv`、`dense.csv`、`shift.csv`|Bi 0.1 固定 N0／M2 區間 × N0／M2 原始取峰，另標歷史 matched 用 H 的結果。逐來源及 ALL 列密集、孤立、相鄰兩件皆短、共段、兩峰雙中、合併失峰、K*、長段代價。200 次位移的機會均值與實際減機會。保存種子與索引摘要|
|`decision.json`、`decision.csv`|下列逐項狀態、兩範圍判定、失敗原因、是否重現、未驗證的主張與限制|
|`SHA256SUMS`|ZIP 內除本檔之外的全部檔案。外部再附 ZIP 本身的 sha256|

只留原機的資料包括原始序列、逐點標籤與分數、乾淨索引映射、原圖、權重、完整絕對座標和私人機器路徑。匿名逐件表只列組別和相對距離，不放真值起訖點。若逐件紀錄不宜公開，可私下交付或保留原機，公開包至少交逐檔逐寬度的四格計數、共同覆蓋、失因、摘要與原機一致性檢查，標記逐件外審限制。不要把私人目錄或憑證打包。

## 3　交付前檢查

1. 所有表主鍵唯一，U279 使用 U350 的同一列預測。若四方法四方向齊全，逐檔排名應覆蓋 `350 × 4 × 4` 個鍵。每鍵均有三個固定 α × 兩種合併設定與一個同點數版本。分母不依結果變動。
2. 每個峰都位於自己的區間，`inside+outside=報出點數`，`覆蓋+FN=真事件數`，`TP=覆蓋+重複TP`，`tp11+fp11=警報數`，`tp11+fn11=真事件數`。同點數各方法逐檔報出點數等於 K。固定段換峰前後 F1 和 FP 一致。
3. 每種事件轉移四格合計等於 N。舊命中＝皆中＋失去，新命中＝皆中＋新得。單點加 2–60 等於短事件，短加長等於全部。大量零分母要附原因。U350／U279 的 N0 基準與 [工作單](RUN.md) 一致。
4. `decision.csv` 一列一個 `scope,claim,metric,smooth,rule,alpha,width`，保留 `left,right,delta,lo,hi,drop_min,drop_max,status,reason`。至少分列 `VUS_NONE,VUS_BI,AUTHOR_F1MAX_BI,MATCH_F1MAX_BI,F1_FIXED,FP_SEGMENTS,FP_POINTS,FN_GUARD,SHORT_COVER,SHORT_PEAK,ONE,TWO60,DENSE,LONG`。不符合穩定條件時列原方向和缺哪條，不能只交 PASS 或 FAIL。

## 4　原機打包與上傳

完成上述檢查並確認 `out/` 只含本次公開結果後，在其上一層執行。以下是結果封裝命令，不會執行實驗。請從新的工作目錄開始，勿更新舊 ZIP 或覆蓋已有 release。

```bash
set -euo pipefail
name=m2_n0_cpu_v1
test -s out/decision.json
test -s out/checks.json
test -s out/direct_pairs.csv
test -s out/protocol.json
test ! -e "$name.zip"
test ! -e "$name.zip.sha256"
(
  cd out
  test -z "$(find . -type l -print -quit)"
  find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z \
    | xargs -0 sha256sum > SHA256SUMS
  sha256sum --check --quiet SHA256SUMS
  zip -q -r "../$name.zip" .
)
unzip -tq "$name.zip"
sha256sum "$name.zip" > "$name.zip.sha256"
sha256sum --check "$name.zip.sha256"
```

上傳兩檔至 `kuo1234/time-series-research-discovery` 的新 pre-release。若需分包，依表類切成可獨立解壓的 ZIP，交總索引、每包摘要與合併方式。請從 release 頁核對檔名、大小與摘要，並在 PR #123 留下以下內容。

```text
M2 vs N0 CPU v1 已完成／部分完成，計畫 commit、實作版本、ZIP 連結、SHA-256
完整性與偏離項目，U350／U279 的來源數及可用檔數
NONE 與 Bi VUS-PR，兩臂均值、差 pp [95% CI]、刪一最低
Bi 作者 F1-max、一對一 F1-max、固定 0.1 F1，同樣列兩表
Bi 0.1 的 FP 段、正常誤標點、FN、全漏檔，兩種誤報率的區間
單點與 2–60 點的 N、覆蓋、精確、新得／失去，固定 0.1 與同點數
密集短事件雙中、固定區間換峰、長事件代價
哪些主張成立、哪些退步、哪些仍缺證據
```
