# 原機完成後打包 ZIP 並上傳

[總覽](README.md) · [工作單](RUN.md) · [計分](EVALUATION.md) · [設定](protocol.json)

**全部計算由原機完成。** 請建立新 pre-release，建議標籤 `s12-m2-multipeak-cpu-v1-<實作短碼>`。上傳 `m2_multipeak_cpu_v1.zip` 與 `m2_multipeak_cpu_v1.zip.sha256`，再把下載連結、版本和摘要貼到 PR #123。勿覆蓋 CPU v1、Eva 或 VLM 的舊檔。

## 1. 主鍵與最少覆蓋

- 逐檔鍵 `key,method,smooth,rule,alpha,stage`。method 為 N0、M2。smooth 為 Bi、CAP240。`fixed` 取原字串 `0.1,0.01,0.001`，`matched_points` 取 `K`。不把合併版混入。P0、P1、P2、P3 四個主版本每個都有 `350 × 2 × 2 × 4` 個格，另交 G、GT、S_ONLY、MID。G_COUNT、TIME 與同額對照只需固定 .1 和 K。每個 key 同一條預測進入適用範圍，不能為 U279 另產生一份。
- 對照另加 `base_stage,control,budget`，曲線另加 `cap`。逐件加 `event_id`，相鄰對用 `left_event_id,right_event_id`，峰和段 ID 按檔、方法、方向、操作點編號。跨步以 `parent_id,candidate_id` 追溯。寬表容許以階段欄取代 stage，但要有欄位字典。期望值用 `kind=expectation`，實測用 `observed`，上限用 `oracle`。
- 彙總加 `scope,source,width,gap`，ALL 為合計。配對長表保存左右完整臂名、方向、規則、α、指標和權重。比例用 0–1，顯示百分點用 pp，段和峰的每萬點單位分開。UTF-8，浮點可逆精度，未定義留空並註明原因。空段或空峰仍有逐檔主列。缺檔不等於零命中。

## 2. 請交付的公開檔案

下列為建議固定檔名。大型明細可依範圍分片，以 `schema.json` 提供映射及主鍵。分片仍須打包到同一 ZIP，若超過 release 限制再分成可獨立解壓的 ZIP 並給總索引與每包校驗檔。

|檔案|必要內容|
|---|---|
|`README.md`、`protocol.json`、`schema.json`|本次計畫與原機實作 commit、執行結果、實際命令、偏離、未完成項、檔案映射與單位。保留原計畫設定，修正另記|
|`code/`、`environment.txt`、`run.log`|實際預測、計分、多峰轉接、統計、測例與打包程式，舊依賴版本與摘要、CPU 時間與記憶體、快取及續跑紀錄|
|`freeze.json`、`pred_seal.json`|執行前整套程式和輸入版本、設定、種子、UTC 時間、逐檔私有預測摘要及接回標籤時間|
|`roster.csv`、`receipts.csv.gz`|沿用 v1 匿名鍵、來源、overlap、T、w、raw_group、輸入／標籤摘要。逐格 d、H、門檻或 K、母段／子段遮罩與邊界、錨點、候選池、最終峰、切口摘要、各步計數與快取路徑代號|
|`checks.json`、`errors.csv`、`replay.csv.gz`|P0 各欄與 v1 比對、最大差、相同跨度一致性、事件對賬、必要測例、鍵數、缺件與無分母。錯誤列階段、影響、原因、解法與版本，無錯也要表頭|
|`alarms.csv.gz`、`risk.csv`|逐檔及各來源／ALL 的作者與一對一計數、FN、全漏、空報、inside、outside 與兩類正常點、段長、重複 TP、切碎、共段、總峰 F、正常峰 O、重複 D、相異命中、峰精確率。各版均保留|
|`f1_by_source.csv`|固定三 α、作者及一對一的 TP／FP／FN、P／R／F1、零分母，每來源最佳 α、所有並列與來源等權平均。K 不選 max|
|`funnel.csv.gz`、`events.csv.gz`|前者逐檔、寬度、階段的失因和四格轉移。後者固定 .1 與 K 逐件，含原分數峰、平台、高度與突出程度、D_q／D_equal／H_equal 存活、候選名次、各階段 C／P、峰距、相交段 ID、第一失因、P0 損失清單對照。兩方向兩方法皆交|
|`candidates.csv.gz`、`peaks.csv.gz`|母段內候選 ID、平台寬度、錨點或邊界、相對高度與突出程度名次、各步入選和淘汰原因。最後峰對應母子段 ID、命中事件 ID 或正常、重複。段外全量候選留原機，回傳逐事件歸因與逐檔總量|
|`changes.csv.gz`、`cuts.csv.gz`|母段是否拒絕與理由、G_COUNT、縮邊及切谷移除正常／異常點、子段數、新增 FP、失去最後覆蓋、重複 TP。切口左右候選、深度、寬度、低谷與 MID 是否落在真間隙、是否切入真事件。含未切原因|
|`event_summary.csv`、`dense_pairs.csv.gz`、`dense.csv`|全分層 N、C、P、P/N、P/C、C/N、得失、距離、長事件。相鄰對逐對候選、雙覆蓋、共段、雙峰、有效分離、失去第二峰、間距組及來源彙總。逐對至少固定 .1、K|
|`capacity.csv.gz`、`controls.csv.gz`、`shift.csv.gz`|全檔自然峰、合格峰與段內自然峰的密度和正常峰數，逐檔任意位置／自然峰／合格峰三種圖、自由及保護錨點上限。P1 名額曲線、P2 同額對照、PROBE2、同點數與同切數、隨機期望分母及雙中、位移索引摘要與機會均值。另交來源與總表|
|`direct_pairs.csv`、`drop_one.csv.gz`|左／右原值和 95% 區間，差與配對區間，單位、分母、權重、seed、有效來源與抽數、未定義數、狀態、刪一極值與逐來源全表。主表與條件式敏感度分列|
|`decision.csv`、`decision.json`|逐方向、範圍、操作點、比較、主張的觀察值、區間與判定，跨範圍和跨方向結論。明列退步格、保護條件、是否只因重複 TP 或峰數增加、未驗證主張|
|`SHA256SUMS`|ZIP 內除了自身以外每個檔案的 SHA-256|

所有逐件資訊用檔內序號、寬度組、相對距離及分箱。具體座標只要雜湊，表內可用檔內 ID 關聯。只在原機留存完整真值與時間座標、索引對照、逐點曲線、原始序列、影像、私有 NPZ、權重、個人路徑與憑證。大表只傳必要的局部資訊。若某份細表無法公開，請交逐檔分層與可核對摘要，註明外審限制。

## 3. 打包與發布

在獨立工作區完成檔案檢查和公開內容檢閱後，將核准公開的檔案放進 `out/`。以下命令只在原機計算完成後執行。使用新的輸出目錄，先確認檔名未占用。請勿在 `out/` 內打包自己。

```bash
set -euo pipefail
name=m2_multipeak_cpu_v1
test -s out/protocol.json
test -s out/decision.json
test -s out/checks.json
test -s out/pred_seal.json
test -d out/code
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

上傳到新 pre-release 後，核對 GitHub 顯示的資產大小和 SHA-256。重新下載兩檔到空目錄，驗外部校驗檔和解壓後的內部清單。保留原機私有快取，無須另外上傳點分。

## 4. PR #123 回報範本

```text
M2 P0～P3 CPU v1 完成／PARTIAL，計畫提交、實作版本、release、ZIP 與 .sha256 連結
輸入快取、P0 驗證、完整性、偏離與失敗項
分列 U350／U279 × Bi／CAP240，N0-P0、M2-P0、N0-P3、M2-P3
作者與一對一 F1-max、固定 .1 F1、配對差 [95% CI] 和最差刪一
固定 .1、K 的 FP 段、正常誤標點、正常峰、重複峰、FN、全漏檔、長事件
單點、2–60、密集短事件的覆蓋與精確、新增／失去、舊 10 件與新增 6 件去向
相鄰雙中及有效分離，候選可用、P1/P2 回收、同額控制與無第二峰比例
弱段拒絕、縮邊、低谷相對中點的代價，新增作者 TP 有多少是重複
各主張通過／未確認／退步／不足，下一步建議
```
