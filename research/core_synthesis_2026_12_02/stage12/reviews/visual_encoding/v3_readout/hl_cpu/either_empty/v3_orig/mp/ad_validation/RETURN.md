# 計算後必做　打包 ZIP、上傳與回報

[驗證計畫](README.md) · [原機工作單](RUN.md)

**所有計算完成後，請在原機將本輪結果和逐點分數打包為 ZIP，上傳到 GitHub pre-release，在 PR #123 留下下載連結及 SHA-256。請勿只貼成績、只上傳報表或事後刪除點分。** 可使用新的 release tag `s12-ad-v1-<實作短SHA>`，不要覆蓋上輪 `mp_full*.zip`。若資料不能公開，請用獲准的私下方式交付該批，PR 只登記可公開的摘要和限制。

## 1　先準備乾淨的交付目錄

一份總結果包，點分依批次分成各自可獨立開啟的 ZIP。每個 ZIP 都附同名 `.sha256`。S1、S2、S3、Q 須交，R 有跑才交。R 缺席時在總包寫 `NOT_RUN` 和原因。SMOKE 只留預檢紀錄。

```text
ad_v1_results.zip
  SHA256SUMS
  README.md
  config.json
  code/                             新驅動程式、環境鎖檔與重播說明
  summary/decisions.csv             各項判決、分母、依據與缺口
  summary/contrasts.csv             各批、合併 S 及 R 的配對比較
  summary/coverage.csv              應有與實有筆數、缺檔、排除與續跑
  S1/                               S2、S3、Q、R 同格式
    manifest.csv
    seal.json
    checks.json
    predictions/alarms.csv.gz
    predictions/markers.csv.gz
    tables/...
    run.log

ad_v1_S1_points.zip                 每個已跑批次各一份
  SHA256SUMS
  local/<key>.npz                   一條一檔，key 對應同批 manifest
```

總包 README 寫計畫提交與實作提交或完整程式摘要、執行順序、UTC 時間、硬體、工作狀態、回傳檔案對應、偏離計畫之處及是否已開標。`config.json` 記各臂、三檔、種子、窗、平滑、索引、標點、閘門、重抽、版本與完整檔案雜湊。若驅動程式已在可存取的 Git 提交，可在 `code/` 放提交及相依清單、補丁與實際命令。保留可重現的相對路徑。R 如有跑附 `real_manifest.csv`、來源授權範圍及新舊來源重複檢查。

### 點分與封存

- `manifest.csv` 每條含 `cohort,seed,source,group,key,pair,T,windows,input_sha256,status`。R 的 seed、pair 可空。S、Q 額外的側別、注入位置、幅度、方向及 block 在評估後的表中保存。Q 的共用 block ID 不得當成多份獨立證據。
- 每份 NPZ 保存下列未平滑、已拼回 T 點的陣列，包含舊有別名。全部為一維連續 little-endian float64、有限值、禁止物件與 pickle。可用 `numpy.savez_compressed`。不要只留二元遮罩。`A11=A`、`B11=B`、`D111=D` 應逐點相同。

```text
A A00 A01 A10 A11
B B00 B01 B10 B11
C D D000 D001 D010 D011 D100 D101 D110 D111
v3_P align_MS within000 within111
local_P overview_P rot1 rot2 rot3
```

- `seal.json` 在**開標前**寫入，記錄方法與實作摘要、設定、預測清單、陣列 key/dtype/shape、每條 NPZ 的檔案 SHA-256、每一路 `sha256(array.tobytes(order="C"))`、兩份 predictions 檔的 SHA-256，以及成功與失敗項目。先公布 seal 摘要，再評分。開標後的標籤、評估表、整包摘要與時間紀錄另存，勿改寫 seal。
- `checks.json` 寫入逐項通過、失敗和具體差異，含各批完整性、三組索引等價、舊版回歸、作者計數、峰座標合法、換峰區間不變、三路互補守恆、封存重播、排除與續跑。若失敗而中止，保留原診斷及已封存的完整部分，標為 `INCOMPLETE`。

## 2　表格與可追溯欄位

使用 UTF-8。整數座標均為零起算半開區間 `[start,end)`。浮點另留足夠精度可重播，百分比只用於顯示。長表可用 `.csv.gz`。共用鍵為批次、來源群、序列 key、方法、方向及 α。母段 ID 不因刪除、縮邊或換峰而重排。

|檔案|至少要能讀回的內容|
|---|---|
|`predictions/alarms`|每個原段、母段 ID、起訖、方向、閾值、峰分、A 與 D 各自支持、保護條件、保留／刪除／縮邊、原因與新起訖。無警報條目另在每序列表以 0 保留|
|`predictions/markers`|方法、母段 ID、標點器、候選座標、分數、平手與最終唯一峰。不能有真值或事後命中欄|
|`tables/per_series`|全序列每臂每檔的 TP、FP、FN、真事件量、相異覆蓋、重複 TP、警報數、事件內外陽性點、正常點分母、純正常 FP 與有無觸發|
|`tables/thresholds`、`tables/by_source`|每來源三檔 P、R、F1、F1-max、最佳 α、固定檔及分母。對照 A 的未捨入差|
|`tables/events`、`tables/markers`|匿名事件 ID、寬度類別、相關警報 ID、覆蓋、標中、相對 A 的新增／失去、同段換峰得失。另列每類可達上限及一對一敏感度。真實原始標籤不得公開|
|`tables/overlap`|兩種 M 配置下各自的三路 000–111 組合、邊際、獨中、聯集、融合峰命中，另列未覆蓋事件|
|`tables/index`、`tables/lag`|H／R／S 與 X／Z 的條件差及平均貢獻、A00 對稱實驗、時移對照、相關、提前量、有效支撐及無法定義原因|
|`tables/fp_controls`|母臂、變體、等量對照、刪除 FP、失去最後覆蓋、保護救回、帶回 FP、正常觸發、事件外陽性點、各類標中|
|`tables/pairs`、`tables/square`|僅合成。正常和注入同位置四格、T、寬度、正負、強度。Q 附共用 block、平台內推／外推／跨邊緣與方向|
|`summary/contrasts`、`summary/decisions`|固定與最佳檔分開，基準、差、勝平負、95% 區間、重抽單位與種子、逐一刪群結果、雙向交互差、支持範圍與未通過原因|

## 3　原機打包範例

先將**可交付的檔案**依上述結構整理到 `$work/export/results/` 與 `$work/export/S1_points/local/` 等。不得直接壓縮整個工作目錄。不要包含原始波形、真實逐點標籤、模型權重、token 快取、私人路徑、密鑰或含權杖的日誌。若 R 受限，另建非公開交付目錄。本段限原機執行，需 GNU coreutils、zip、unzip。

```bash
set -euo pipefail
: "${work:?請沿用本輪工作目錄}"
out=$(mktemp -d "$work/upload.XXXXXXXX")
pack_ad_zip() {
    local src="$work/export/$1" file="ad_v1_$1.zip"
    test -d "$src"
    test -z "$(find "$src" -type l -print -quit)"
    test -n "$(find "$src" -type f ! -name SHA256SUMS -print -quit)"
    (
        cd "$src"
        find . -type f ! -path './SHA256SUMS' -print0 |
            LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
        sha256sum -c SHA256SUMS
        zip -q -r "$out/$file" .
    )
    (
        cd "$out"
        unzip -tq "$file"
        sha256sum "$file" > "$file.sha256"
        sha256sum -c "$file.sha256"
    )
}
pack_ad_zip results
for batch in S1 S2 S3 Q; do
    pack_ad_zip "${batch}_points"
done
if test -d "$work/export/R_points"; then
    pack_ad_zip R_points
fi
printf 'Upload files in %s\n' "$out"
```

檔案若太大，依 key 排序分到多個可獨立開啟的點分 ZIP，各自附內外摘要和分卷清單。不得切掉低分或全正常序列。上傳後在不同空目錄重新下載、驗外部摘要、各自解壓驗 `SHA256SUMS`、逐份對 manifest 和 seal。不可用同名檔覆蓋前版。

### PR 留言欄位

- 計畫及實作完整 SHA、裝置與版本、預測封存時間、各批 seal SHA、開始評分時間。
- 各批預期／實際序列、配對、NPZ、缺檔與失敗，R 的資格和分享限制。
- 所有 ZIP 與 `.sha256` 的連結、大小、摘要及重新下載核對結果。
- 主比較、同方向雙向對照、固定檔誤報和三種寬度定位結論。清楚標記未通過、證據不足與未執行項目。
