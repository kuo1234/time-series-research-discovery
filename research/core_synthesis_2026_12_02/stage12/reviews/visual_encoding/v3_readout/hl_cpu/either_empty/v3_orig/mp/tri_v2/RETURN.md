# 交付單　原機計算完成後打包 ZIP 並上傳

[計畫](README.md) · [原機步驟](RUN.md) · [方法](METHOD.md) · [評分](EVALUATION.md)

**請分兩階段上傳到本 repo 的新 GitHub pre-release。每份 ZIP 同時附同名 `.sha256`。上傳後換空目錄重新下載驗證，再到 PR #123 貼出連結、大小、完整摘要、完成項目與缺口。** 保留本機完整工作目錄至複審結束。不要覆蓋上輪或把正式真值混進預測封存。

## 1　這次要回傳的檔案

|階段|公開檔名|應有內容|
|---|---|---|
|CPU C0–C7 完成|`tri_v2_cpu.zip`|v1 回歸、舊批所有 v2 結果、校準、資料隔離、程式與測例。舊點分不必重傳|
|正式開標後|`tri_v2_results.zip`|新批完整彙總、合成明細、預測、封存、全批驗證、評分、程式與授權允許的 R 摘要|
|與正式結果一起|`tri_v2_S7_points.zip`、`tri_v2_S8_points.zip`、`tri_v2_S9_points.zip`|各批 576 個 `local/<key>.npz`|
|與正式結果一起|`tri_v2_CLOSE2_points.zip`、`tri_v2_Q3_points.zip`|各 672、544 個 NPZ，照批名解壓，不混放|
|有授權的 R_NEW|原機保留 `tri_v2_R_NEW_private.zip`、`tri_v2_R_NEW_points.zip`|預設不公開。公開版只列狀態、獲准彙總及限制，另行交付受限檔要依授權|

### 兩個主包都要有

以下為 ZIP 根目錄相對路徑。CSV 可用 UTF-8 的 `.csv.gz` 無損壓縮。數字保留往返精度。空值、未執行、無分母及 0 必須分開。程式中使用的未入版依賴也要有摘要與可重建步驟。

```text
README.md
protocol.json
config.json
code/                     v2 完整實作、舊版依賴清單、環境鎖定、測例
code/commands.txt         各批實際指令，私人路徑改環境變數並附對照說明
checks.json               測例、回歸、封存核對、表間恆等式與差異
isolation.json            新舊版本、種子、輸入數與碰撞彙總，無可識別個案的摘要
calibration.csv           QUIET95 來源、T、方向、方法、n、k、門檻、資格與摘要
summary/
  coverage.csv            errors.csv              resources.csv
  thresholds.csv          contrasts.csv           decisions.csv
  event_cells.csv         event_exchange.csv      original_retention.csv
  normal_overlap.csv      risk_by_arm.csv         stage_cost.csv
  proposals.csv           capacity.csv            split_quality.csv
  paired_controls.csv     sensitivity.csv         quiet95.csv
SHA256SUMS
```

CPU 包另有 `legacy_manifest.csv`、`legacy_regression.csv`、`width_check.csv`、`claim_tests.csv`、`tests.log`、`dev/<舊合成批次>/` 下的 v2 預測與評分明細。舊合成真值、公有 ID、舊 NPZ 可由原包對回，不重打包點分。CPU 階段尚未登記新樣本時，隔離表先列已核對的舊來源和待辦，正式包附登記當下的完整新舊彙總與 SHA。

正式包另有下列資料。若同時有受限 R，全批清單以授權允許的批名和摘要對外證明，完整紀錄保留原機。

```text
registration.json         計畫及實作 SHA、環境與相依、清單摘要、批次及登記 UTC
published_seals.json      PR 公告網址及每批完整摘要
verified/<batch>.json     各批唯讀驗證完成 UTC、狀態及核對過的檔案摘要
verified/all_pass.json    全批通過紀錄，失敗時不得建立
reveal.json               各批開標、結束 UTC 及所依據的 all_pass SHA
R_NEW/status.json         若未跑保留原因、資格與候選數
R_NEW/approved_summary/   僅獲准內容
<batch>/                  S7、S8、S9、CLOSE2、Q3 各一
  manifest.csv
  seal.json
  seal.json.sha256
  checks.json
  run.log
  predictions/
    parents.csv.gz        proposals.csv.gz       candidates.csv.gz
    decisions.csv.gz      cuts.csv.gz            alarms.csv.gz
  tables/
    per_series.csv.gz     events.csv.gz          widths.csv.gz
    by_source.csv.gz      by_length.csv.gz       cut_truth.csv.gz
    pairs.csv.gz          S7–S9 及 Q3
    blocks.csv.gz         CLOSE2 及 Q3
```

## 2　欄位最低要求

通用設定鍵為 `batch,method,direction,alpha`，逐條加 `key`，群組表加 `source,lineage_group,T,scope`。同條同檔 `parent_id` 連同來源臂唯一，補段與拆分另設 `proposal_id,component_id,child_id`。ID、座標、平手順序和來源關聯需可回推。方法可共用檔案，須有 `mask_id` 映射及列數校驗，不能因共用遮罩漏掉一個定位器。

|表|最少內容|
|---|---|
|registration、manifest、seal、checks|每條長度、窗數、輸入摘要、狀態、全部成功與失敗、NPZ 和每陣列摘要、設定／校準／程式／權重及全部預測檔 SHA，重播差異、非有限值、常數路及重啟紀錄。評分後另記每份表 SHA|
|parents、proposals|三臂原段、H 峰與檻、A 原峰與 U 峰、core／agree／rescue、支持路、guard 與 quota、保護點、縮前後座標。每份提案來源、原座標、過檻條件、段內外、距離、裁切範圍、合併關聯、名額、排名、取捨原因，含拒絕項|
|candidates、decisions、cuts、alarms|候選池、各路未平滑值、平台、去重來源、u、l、R、E、IA、IY、平手、選擇順位。每次嘗試的峰對、禁切點、谷值與差、接受／拒絕、最終切點。所有方法每個輸出段起訖與唯一峰。全空也可由逐條設定索引重建。將預測設定清單及各法每條的輸出段數一併納入 seal，避免把漏檔當作全空。**預測表不得有真值或獨中旗標**|
|per_series、by_source、by_length、thresholds|逐檔作者 TP／FP／FN、P／R／F1、零分母、最大檔和平手、一對一、相異覆蓋、重複 TP、事件與段數、空預測、內外點及分母、正常與含事件條 FP。最高檔對應風險另列|
|events、widths、cut_truth|真事件 ID、半開邊界與寬度、各臂交疊段和標中點、是否仍覆蓋、命中位元格、共享／重複、各階段損失、同事件及同座標保留。每條每個子集重新配對的上限。每個切點位置類別、真間隙、有效分離與被切事件|
|pairs、blocks、paired_controls|僅開標後加入 seed、pair、block、正常／注入側、投影四格、寬度向量、g、強度、符號、條件、平台、受影響段。每塊正常條數、近距離子集及分母核對|
|event_cells、event_exchange、original_retention|A3P 與 ORIG 各自的八格、四位標中格。逐種長度、每格原件數、每階段新舊皆有／僅新／僅舊／皆無、失峰仍覆蓋、原座標留存、未救回原因與額外損失。含空格及缺分母標記|
|normal_overlap、risk_by_arm、stage_cost、proposals|正常點八格、FP 段交疊分類、純正常／前／隙／後、正常觸發、階段的絕對值及直接差、刪除與增加的 FP／FN、外點與最後覆蓋／標中、拒絕和補回來源。記清 `ref_method`，另列僅移除 A 或 Y 的直接差|
|capacity、split_quality|按長度類、確切寬度及共段子集列 N、C、K_any、K4、Kwide、實際標中與候選量。拆後新容量、正確分離、切入長事件、額外 FP、重複 TP、全漏及共段。近距離與單一 g 分表|
|contrasts、sensitivity、quiet95|兩側設定、方向、族群、原分、來源差、勝平負、輸掉來源、刪群、重抽單位／種子／次數／上下界、各種子結果與方向交互。舊 P11 排除、壓力條件、校準逐 T 與正常側成本|
|coverage、decisions、errors、resources|應有／實有、缺失、重複、失敗、排除、續跑及原因。每一判決列 `test,scope,method,ref_method,direction,alpha,denominator,numeric_status,eligible_independent,claim_status,gap`。記每張圖編碼次數、CPU 時間、牆鐘、尖峰記憶體、並行及偏離|

**點分 ZIP** 根目錄只放 `local/<key>.npz` 和 `SHA256SUMS`。依 [v1 的 29 路清單](../tri_validation/RETURN.md)存未平滑、連續小端 float64、長 T、一維無 pickle 陣列。每份收據有檔案 SHA 及每路名稱、dtype、shape、C 順序位元組 SHA。檢查 `A=A11, B=B11, D=D111`，不能只交遮罩、選峰表或圖。分卷時按完整檔案分開，各卷獨立可解壓，附卷號、清單與總索引。各卷聯集須與該批 seal 完全相符且無重複。

## 3　公開前檢查與上傳

1. 僅從乾淨的可公開 staging 目錄建立 ZIP。原始序列、權重、token 快取、帳號與私人路徑不得入包。P11、EXT6、R_NEW 的逐條識別碼、座標、稀疏可回推欄位、逐條摘要、具個案常數的程式與完整 seal 留原機，按授權只公開群組結果。另列 withheld 清單與版本。檢查程式、指令、日誌、圖片與跨表還原風險。
2. 每個包的 `SHA256SUMS` 覆蓋除自身外所有檔案。輸出到新空目錄，先驗 ZIP、內部摘要、列數、檔案名集合和父子關聯。將上傳清單與上表比對，未完成項務必另附原因。
3. 以新 pre-release 發布 CPU 與正式包。可用 `s12-tri-v2-cpu-<實作短SHA>` 和 `s12-tri-v2-<實作短SHA>`，避免使用舊 tag。避免把未授權的原機程式分支公開。逐包附位元組數與完整摘要。重新下載後逐位元比對上傳前原檔，再驗每個內部摘要，確認預測摘要仍與開標前公告相同。

以下是**原機**對單一已檢查 staging 目錄的打包範例，前提為 Bash、GNU coreutils、zip、unzip。`NAME` 不含副檔名，`stage/$NAME` 內已有全部核准檔案。分批建立新目錄，勿將整個 WORK 遞迴壓入。

```bash
set -euo pipefail
: "${WORK:?Set WORK}" "${NAME:?Set NAME}"
STAGE="$WORK/delivery/stage/$NAME"
OUT="$WORK/delivery/upload"
mkdir -p "$OUT"
test -d "$STAGE"
test ! -e "$OUT/$NAME.zip"
test ! -e "$OUT/$NAME.zip.sha256"
(
  cd "$STAGE"
  test -z "$(find . -type l -print -quit)"
  find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS
  test -s SHA256SUMS
  sha256sum --quiet -c SHA256SUMS
  zip -q -r "$OUT/$NAME.zip" .
)
(
  cd "$OUT"
  unzip -tq "$NAME.zip"
  sha256sum "$NAME.zip" > "$NAME.zip.sha256"
  sha256sum --quiet -c "$NAME.zip.sha256"
  stat -c '%n %s' "$NAME.zip"
)
```

## 4　PR #123 分次回報

- **CPU 完成**　貼 CPU ZIP、校驗檔與資料缺口，附回歸是否一致、A／Y 獨中救回和成本、共段限制、校準與失敗反例。
- **正式前登記及開標前公告**　先貼計畫、實作、參數、資料清單與隔離摘要。全部預測封存後再一次貼出全批 seal 摘要，這時不得列任何正式真值成績。
- **正式完成**　貼正式包及每批點分 ZIP 的下載網址、大小、SHA-256、重新下載核對結果。列全批驗證與開標 UTC、FULL 對雙向 A、釋出版單向 A、同向 X 的穩定性、風險與短事件、原 A 獨有保留、拆段真收益、未見 R 資格及未過項目。若只完成部分就明列缺口，不能標記整輪通過。
