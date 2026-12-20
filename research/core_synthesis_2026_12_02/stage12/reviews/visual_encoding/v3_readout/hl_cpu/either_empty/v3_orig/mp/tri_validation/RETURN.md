# 原機交付清單　計算完成後打包、上傳及核對 ZIP

[三組方法](README.md) · [原機工作單](RUN.md) · [驗收標準](EVALUATION.md)

**完成一個階段就交付該階段的 ZIP。** 請上傳至新的 GitHub pre-release，PR #123 保留長期連結、檔案大小和完整 SHA-256。不要覆蓋上輪 release。未獲准公開的部分留在原機，或經獲准的私下管道交付。若其中一批失敗，已完成部分仍要回傳，另列失敗原因。

## 1　交哪些檔案

|時間|公開檔案，每份另附同名 `.sha256`|內容|
|---|---|---|
|CPU 補查後|`ad_cpu_audit.zip`|舊資料補查、修正回歸、正常校準和程式。無需重傳舊 NPZ|
|正式評分後|`tri_v1_results.zip`|本次完整摘要、新合成批次的清單、預測、評分表、封存、檢查、程式及 R 獲准彙總|
|同次交付|`tri_v1_S4_points.zip`、`tri_v1_S5_points.zip`、`tri_v1_S6_points.zip`、`tri_v1_CLOSE_points.zip`、`tri_v1_Q2_points.zip`|每批一包原始點分及檔案校驗。勿只傳遮罩或圖|
|有 R_NEW 時|按授權單獨處理|原機保留 `tri_v1_R_NEW_private.zip` 和 `tri_v1_R_NEW_points.zip`。預設不公開，公開報告只列許可摘要、封存證明與限制|

每個 ZIP 根目錄均有 `SHA256SUMS`，覆蓋包內其他所有檔案。以下顯示相對路徑。CSV 可無損壓成 `.csv.gz`，請用 UTF-8、保留精度、識別碼用文字。將本機路徑轉為相對路徑，移除帳密、個人資訊、權重、原始序列、token 快取及未核准檔案。**開標前就生成可分享的合成封存，不得為公開版事後改寫 seal。**

### CPU 補查包

```text
README.md                 原機順序、版本、母包與六批 seal、缺項
config.json               方法、資料版本、參數、相依檔和 SHA-256
code/                     補查與回歸程式、環境鎖定、實際指令
checks.json               重播、別名、ORIG、計數與修正不變項
width_check.csv           精確寬度及混合寬度測例
claim_status.csv          數值通過與獨立資格的分離測例
risk_by_arm.csv           各臂各方向三檔與誤報分解
controls.csv              母段、保護、等名額的新增與代價
location_by_mask.csv      各區間上換峰，以及同峰換區間
overlap.csv               三路八格與融合新命中
capacity.csv              任一點及候選限定的一對一上限
sensitivity.csv           重複值、DEV、8 條受影響及刪家族
index.csv                 原址、零起算及 ±16 診斷
contrasts.csv             主次配對、固定檔及最佳檔
calibration.csv           正常側每 T × 臂 × 方向的 n、k、c、來源摘要
SHA256SUMS
```

CPU 包只交群組層級表格。舊資料一律標為開發或已曝光。缺表時附同名表頭或未執行登記，說明無法驗收的範圍，禁止以 0 假裝完成。

### 正式結果包

```text
README.md
config.json
protocol.json
calibration.csv
code/
summary/
  coverage.csv
  decisions.csv
  contrasts.csv
  thresholds.csv
  risk_by_arm.csv
  controls.csv
  location_by_mask.csv
  capacity.csv
  overlap.csv
  index.csv
  sensitivity.csv
  errors.csv
  resources.csv
S4/                       S5、S6、CLOSE、Q2 同結構
  manifest.csv
  seal.json
  seal.json.sha256
  checks.json
  run.log
  predictions/
    alarms.csv.gz
    markers.csv.gz
    decisions.csv.gz
  tables/
    per_series.csv.gz
    events.csv.gz
    by_source.csv.gz
    by_length.csv.gz
    widths.csv.gz
    pairs.csv.gz          S 與 Q2
    blocks.csv.gz         CLOSE 與 Q2
R_NEW/
  status.json
  approved_summary/       僅有授權時
SHA256SUMS
```

若合成細表太大，按批次獨立成 `tri_v1_<batch>_tables.zip`，結果包保留檔案對照與外部摘要。每分卷均可單獨開啟，不將單一 NPZ 切半。針對每個點分 ZIP，內容為 `local/<key>.npz` 和 `SHA256SUMS`。分卷時另列 `part001` 等序號、每卷筆數及完整的 key 對照，驗證聯集恰等於 manifest，無重疊或缺漏。

## 2　必需欄位和核對方式

每個設定以 `batch,source,lineage_group,arm,direction,alpha,policy` 識別。定位另加 `marker,length_class`。逐條資料另加 `key`，段加 `parent_id`，事件加 `event_id`。固定原段 ID 不隨刪報重新編號。逐條明細僅供合成公開及真實資料原機稽核。

|檔案|至少保留的內容|
|---|---|
|README、config、code|計畫提交與實作提交分開，含完整依賴清單、實際指令、環境、模型和評估器雜湊、發布前後 UTC、種子、門檻、校準摘要、批次與可公開範圍、偏離及重現步驟|
|manifest、seal|匿名 key、長度、窗數、輸入摘要、狀態。seed、pair、block 等配對資料與預測函式隔離。seal 存排序後清單與 SHA、預測程式／設定／校準 SHA、每條每路陣列收據、NPZ 與三份預測檔 SHA、成功、失敗、續跑、UTC。seal 自身摘要另存|
|alarms、markers、decisions|原段起訖、門檻、段峰值、各標點器原座標與平手、唯一輸出。每個母段保留 core、支持路、rescue、是否額外救回、名額、排序、原因、各政策保留旗標和原段 ID。不可含真值|
|checks、run.log|封存逐項重播、三別名、浮點有限性、特殊歸零、常數路、作者計數、逐表回推、相同段遮罩與峰範圍、精確寬度上限、保護包含關係、嚴格檔恆等、無重複或缺失的核對及具體差異|
|per_series、by_source、by_length、thresholds|各檔 TP、FP、FN、P、R、F1、分母零標記、重複 TP、相異覆蓋、警報與正常點數、事件內外陽性點、純正常 FP／觸發與分母、含事件序列 FP。來源表另列 F1-max、所有最佳 α、一對一敏感度。無警報條目也必須留在分母|
|events、widths、capacity、location_by_mask、overlap|真事件數、寬度、長度類別、重疊與標中的母段、增失四格、同段不同峰、同峰不同段、八格、K_any／K_pick、實際命中、四種缺口。精確寬度與三類都需分開驗算|
|pairs、blocks|正常對照及注入側配對 ID、投影覆蓋與峰的四格。CLOSE 另列向量、間隔、區塊及共段事件。Q2 另列平台、內外推、跨邊緣、符號與強度。只在評分後產生|
|controls、risk_by_arm|每臂對原版、自己母臂、同政策 A。刪除與救援的 FP、最後覆蓋及標中得失、誤標時間和純正常觸發。另列 cal95 和 5% 目標。相同名額的最高峰對照不可省略|
|contrasts、index、sensitivity|目標與參照的臂、方向、政策、指標與檔位，逐來源原分與百分點差、等權平均、勝平負、輸掉來源、重抽單位／種子／次數／上下界、刪一結果、方向交互差。保留全群與有事件群。S 另列逐種子及配對重抽|
|coverage、decisions、errors、resources|各批應有／實有、缺失、排除、失敗、續跑及 seal 摘要。每項判決列分母、`numeric_status`、`eligible_independent`、`claim_status`、資格原因、未過條件及缺口。報兩視圖與原版耗時、視窗、尖峰記憶體及 CPU 補查成本|

**NPZ 以舊版 29 路為準。** 每條均為一維長 T、連續小端 float64、無 pickle，存未平滑點分。收據對每路記 key、dtype、shape、`sha256(array.tobytes(order="C"))`，並記壓縮檔本身 SHA。時間平移、各種平滑、融合、門檻及峰由此重建。

```text
A A00 A01 A10 A11 B B00 B01 B10 B11 C D
D000 D001 D010 D011 D100 D101 D110 D111
v3_P align_MS within000 within111 local_P overview_P rot1 rot2 rot3
```

## 3　R 的公開範圍與交付前檢查

1. **R 原機完整版**保留姓名對照以外的必要稽核資料，包括原始清單、來源血緣、資格依據、預測與逐事件評分、各路收據及重播紀錄。原始序列與原始標籤依資料授權另存，不加入公開 ZIP。需要另交受限資料時先確認許可與管道。
2. **R 公開版採白名單**。預設只放狀態、核准的批次／來源群彙總、授權與限制說明、封存摘要。無 R 也交 `status.json`。禁止直接匯出逐事件表、警報或峰座標、逐條表、完整 seal、可連回個案的 key／檔名／值摘要，以及從多張表交叉可識別個案的小格。檢查 CPU 包、正式 summary、範例、日誌與程式內常數。必要時合併或隱藏欄位並記錄理由，不能將隱藏值填零。
3. 任何公開包都只從已檢查的乾淨交付目錄建立。不可直接遞迴壓縮整個工作目錄。原機用完整資料驗算，公開版另記允許核對到的層級。保留完整工作目錄至複審完成。

## 4　打包、重新下載及回報

下例只供原機在整理好**可公開**的獨立 staging 目錄後執行，用 Bash、GNU coreutils、zip 及 unzip。將已檢查的 `ad_cpu_audit/`、`tri_v1_results/` 或 `tri_v1_S4_points/` 等逐一放到 `$WORK/delivery/stage/` 下。出現既有 ZIP 或校驗檔時換新版本路徑，避免混入舊檔。

```bash
set -euo pipefail
OUT="$WORK/delivery"
pack_tri_public() (
    name="$1"
    case "$name" in
      ad_cpu_audit|tri_v1_results|tri_v1_S[456]_points|tri_v1_CLOSE_points|tri_v1_Q2_points) ;;
      *) echo "unexpected public package" >&2; exit 1 ;;
    esac
    dest="$OUT/$name.zip"
    test ! -e "$dest" && test ! -e "$dest.sha256" || exit 1
    cd "$OUT/stage/$name"
    test -z "$(find . -type l -print -quit)"
    test -n "$(find . -type f ! -path './SHA256SUMS' -print -quit)"
    find . -type f ! -path './SHA256SUMS' -print0 |
      LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum --quiet -c SHA256SUMS
    zip -q -X -r "$dest" .
    unzip -tq "$dest"
    cd "$OUT"
    sha256sum "$name.zip" > "$name.zip.sha256"
    sha256sum -c "$name.zip.sha256"
)
# CPU 階段完成後
pack_tri_public ad_cpu_audit
# 以下各行於正式計算與公開範圍檢查完成後另行執行
pack_tri_public tri_v1_results
for batch in S4 S5 S6 CLOSE Q2; do
    pack_tri_public "tri_v1_${batch}_points"
done
```

若用分卷或分批發行，另提供同等的逐包校驗及索引，勿將 R 私有檔加入公開白名單。建議新 tag 為 `s12-tri-v1-cpu-<實作短SHA>` 與 `s12-tri-v1-<實作短SHA>`。上傳每個 ZIP 及對應 `.sha256` 後，換空目錄重新下載，先比對 PR 所列完整外層摘要，再做 `sha256sum -c <包名>.zip.sha256`、`unzip -tq`，每包解壓至不同空目錄並在根目錄執行 `sha256sum -c SHA256SUMS`。最後核對檔名清單沒有多檔、缺檔、重複路徑，逐批按 seal 檢查收據、每路陣列和預測。失敗時先標明未驗證，不把只在原機通過的結果當成可下載完成。

### PR #123 回報範本

```text
三組 ViT v1｜CPU 補查 / 預測封存 / 正式評分（分次留言）
計畫 SHA、實作 SHA、校準 SHA、環境與 UTC
資料批次、應有與實有、重複／續跑／排除／失敗、獨立資格、每批 seal SHA
正式評分前只公布以上項目。開標後另列下列內容
主比較 AB3P_Bi 對 ORIG_Bi，及 AB3P_Bi 對 ORIG_F
逐種子、背景與群組的差、區間、刪一最小差、未過來源
A3P 區間不變檢查、AM03P 與索引對照、同段定位結果
固定檔與嚴格檔的誤報、漏檢、正常觸發、單點及 2–60 覆蓋與標中
CLOSE、Q2、獨立 R 是否足夠，數值／研究判決各自列明
每份 ZIP 的 release 連結、位元組數、SHA-256、重新下載檢查結果
未公開內容及原因、缺檔、偏離計畫、已知問題
```
