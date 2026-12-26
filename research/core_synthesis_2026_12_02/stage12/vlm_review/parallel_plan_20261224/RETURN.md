# 回傳 ZIP 與驗收清單

實驗端完成能跑的批次後，**各線先打包上傳並在自己的 PR 留言，不必等待另一線**。可一次回傳所有方案。這是待實作的輸出規格，未提供現成 runner。結果不可混入計畫文件或冒充已執行。

|研究線|預發布 tag 建議|公開檔名|留言位置|
|---|---|---|---|
|ViT|`s12-vit-parallel1-<code8>`|`vit_parallel1_results.zip`|[#128](https://github.com/kuo1234/time-series-research-discovery/pull/128)|
|VLM|`s12-vlm-parallel1-<code8>`|`vlm_parallel1_results.zip`|[#129](https://github.com/kuo1234/time-series-research-discovery/pull/129)|
|JOIN 條件批次|`s12-joint1-<code8>`|`joint1_results.zip`|#129 發布，#128 留同一資產連結|

## 1　兩條線各自必備的公開內容

複製 [freeze.template.json](freeze.template.json) 為實際 run 的 `freeze.json`，補齊所有空欄、逐臂參數與缺件理由，核對程式及文件 hash 後才改為 `FROZEN`。模板是啟動清單，不能當預測收據。確認資料在封存後生成，輸入封存先放生成器與預定 seed，另以 `input_seal.json` 記實際清單與摘要，禁止回改 freeze。

ZIP 根目錄放以下檔案。CSV 為 UTF-8，整數匿名編號及 `000`、`011` 這類答案當字串。每個資料表攜帶適用的主鍵 `run,split,panel,key,arm,smooth,alpha,budget,seed`，唯一性依粒度追加欄位。未執行、無分母與實測 0 分開。彙總不得覆蓋逐檔表。

|路徑|最低欄位或內容|
|---|---|
|`README.md`、`reproduce.sh`、`code/`、`env.txt`|基準 commit、乾淨的新增程式與差異、精確命令及啟動順序、套件／裝置／權重版本和隨機性、先預測再評分的重建說明。腳本只引用環境變數|
|`plan/`、`freeze.json`|本計畫全部文件、實際 job 表、全部參數、模型與提示、圖形版本、資料清單、seed、欄位版本、事前接受標準和每個檔的 SHA-256|
|`roster.csv`、`jobs.csv`|匿名 key、split、family/base/variant 或 source/overlap、T、角色、可用快取、job、預計／實際數、狀態、未做原因、開始結束 UTC。供評分後發布|
|`pred_seal.json`、`score_seal.json`、`checks.json`|程式與輸入摘要、各臂各檔預測 hash、預測完成與開標 UTC、上游 evaluator 版本、基準逐檔核對、幾何與預算檢查、錯誤數|
|`files.csv.gz`|逐檔臂的 VUS-PR、VUS-ROC、AP、AUC-PR、AUC-ROC、標籤是否可估、官方 window、常數旗標、輸出 hash|
|`alarms.csv.gz`、`events.csv.gz`、`pairs.csv.gz`|每檔每臂各讀出與分層的 TP/FP/FN、tp11/fp11/fn11、T、正常點／誤標正常點、原框與最終框數、N/C/P/Pmulti、保留／新增／失去／皆漏、±距離、可拆對／嘗試／雙中／真拆／錯拆、無事件與全漏旗標。提供足夠分子分母重算|
|`transitions.csv.gz`|匿名事件或相鄰對 ID、長度桶、間隔桶、共同父段旗標，逐臂覆蓋、主峰／任一峰命中、拆分狀態、失敗原因。匿名 ID 跨臂一致，不附真實時間座標|
|`summary.csv`、`source.csv`、`f1_by_source.csv`|面板、來源、方法、分層、讀出、全部 α、各 F1 與選中 α、平手及零分母、其他指標與樣本數|
|`paired.csv`、`leave_one.csv`、`decision.json`|明列左右臂、指標、單位、方向、估計值、差、CI、重抽有效數、刪一來源／族、每項判定及總結，未過原因逐項列出|
|`cost.csv`、`errors.csv`、`logs/`|每個 job 的 CPU/GPU 時間、峰值記憶體、影像及請求、命中快取、失敗、重跑、拒答和有效成本，去識別化日誌|
|`SHA256SUMS`|所有公開檔案的相對路徑與 SHA-256，排除本檔|

專項表和只適用某階段的內容見各線 README。若停止在固定題，仍打包已有表格與 `decision.json`，未到的表在 `jobs.csv` 標明 `NOT_RUN` 及原因，不產假資料。執行中斷須另存最後成功分片、失敗命令與 hash；復跑只可復用版本與資料摘要一致的分片。

## 2　原機保留與公開界線

- 原機 `private/<run>/` 保留點分、遮罩、完整交接 JSON、候選座標、父子段、真值配對、每層快取引用、完整題圖與原收據。保留獨立 `private_manifest.json`，公開版只放不帶路徑的內容摘要。
- GitHub 為公開倉庫。公開版不含原始序列、真實標籤、可逆時間位置、真實檔名、私有路徑、權重、token、識別資訊、真實圖或可還原曲線的資料。需要逐題重播時，合成題可回傳完整匿名列序與原答。真實題只回傳匿名分桶、題型與決策紀錄。不要公開整個 WORK。
- 逐檔指標可重算彙總，不能重算逐點模型輸出。若後續要逐點審查，再透過私有管道轉交必要的匿名衍生資料。不得在公開 ZIP 混出真值最佳候選或明碼對照表。

## 3　封裝與回報

只將檢查過的白名單檔複製到全新 `public/`。以下是**供實驗端執行**的 Bash 範例，使用 GNU 工具、zip 與 GitHub CLI。從 run 目錄執行，先設定上表對應的 `NAME`、`TAG`、實際提交 `CODE_SHA` 和 `release-notes.md`。使用新 tag，不覆蓋舊結果。

```bash
set -euo pipefail
: "${NAME:?}" "${TAG:?}" "${CODE_SHA:?}"
test ! -e "$NAME.zip"
test -z "$(find public -type l -print -quit)"
(
  cd public
  find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
  zip -q -r "../$NAME.zip" .
)
unzip -tq "$NAME.zip"
sha256sum "$NAME.zip" > "$NAME.zip.sha256"
gh release create "$TAG" "$NAME.zip" "$NAME.zip.sha256" --prerelease \
  --repo kuo1234/time-series-research-discovery --target "$CODE_SHA" \
  --title "$TAG" --notes-file release-notes.md
```

例如 ViT 的 NAME 為 `vit_parallel1_results`。CODE_SHA 必須已在倉庫存在。過大先把匿名逐題或逐事件明細獨立成 ZIP，每包同樣驗證並附總索引。上傳後重新下載核對外部摘要及內部 SHA256SUMS。

PR 留言列出 tag、下載連結、檔案大小及 SHA、程式 commit、完成／停止臂、主比較與區間、最差來源、誤報及短事件得失、額外成本、未做與缺檔。明列是否曾開啟 U 的真值、是否正式跑過模型。任何負結果或不完整批次也一併回報。
