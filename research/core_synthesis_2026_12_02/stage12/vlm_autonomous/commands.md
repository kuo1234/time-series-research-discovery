# 驗收、重算與資料範圍

## 公開離線核對

兩個獨立壓縮包的根目錄各自與檔名相同。以下以 H 為例，E0 使用 `rel4_bridge_cpu_v1`。驗收使用 Python 3.12.3 和 NumPy 1.26.4，保留斷言。先用發布的外部摘要核對原檔。解壓前拒絕絕對路徑、重名、越界及符號連結；`code/check_archive.py` 是原機採用的檢查程序，另含五項破壞測試。

```bash
name=rel4_autonomous_history_v1
sha256sum -c "$name.zip.sha256"
unzip -tq "$name.zip"
unzip -q "$name.zip"
cd "$name"
sha256sum -c SHA256SUMS
python3 -IB verify_public.py "../$name.zip"
```

驗收器亦可不給 ZIP 路徑，僅檢查解壓檔。它核對清單、來源摘要、各面板分母、逐臂加總、配對及刪除來源的敏感度，逐位元重建衍生 CSV。H 另重算機會上尾與判定，核對公告時間、程式、計費和格式統計。`verify.log` 取自加入此紀錄前的同版驗收，最終內部摘要多含該紀錄一項。

`manifest.json` 列實作、審查和父提交，UTC 為 Unix 秒數。公告編號指 PR #129 的留言。成本表以主要成功階段計算，含私有產物的邏輯位元組，排除既存資料、快取、權重、未成案的環境探查、測試、傳輸與發布。模型容器 CPU 欄為啟動端程序計時，無容器內 CPU 及 GPU 核心使用率積分；`gpu_reserved_s` 是服務起迄的牆鐘秒數，不能和請求延遲相加。未定義的欄位以 0 占位。

## 讀表

- `source` 是各面板、匿名來源、表、臂、量的可加總統計，同一面板同一來源的檔數只計一次。不同面板不可相加。`fixed` 的 author 為原 M2 警報作者分、vus 為 J14 VUS-PR 的逐檔總和。正式曲線、遮罩、母框、首窗、D0 及原定位只在原機核對。
- `paired` 是同一批檔案相減；`stress` 逐來源刪除，也去掉最大正貢獻、前三正貢獻或 S17–19。分母為零標 NA。H33 依歷史結果選來源，三個來源無法支持自然分布推論。72 檔內容各異，按輸入去重後統計完全相同。
- E0：`W` 全窗，`without` 禁 M，`UP` 為 U 與七臂前二聯集，`UPM` 再加 M。`OM` 只開放 O 與 M，`remote` 允許所有距全檔 O 至少 3 的新位置，`raw` 與 `61` 分別關閉與啟用區間保護。`/S` 最大化單點，`/min`、`/max` 固定 S 再求 M 兩端，`/first` 固定 M 最大再求 S。每檔最多 25 點，可等價表示為 26 倍主目標加減次目標。`original` 兩列是舊見證，未重求界。`possible` 逐一強制可行，`at_best` 能在某份最優解中，`required` 是排除後 S 降低的個數。`attained` 指 O 已選完池內新單點的直接證明。MILP 每次都核最優界，逾時即中止。
- H：`sample` 的 prior350 與 prior_rel1 分別核對既有 U350 和原 REL1 登錄，兩者重疊；previous_position 為歷史位置分析。`repeated_images` 計有相同請求內容的題數。`views` 是加總量，寬、高與格距分別除以 images。`calibration` 的端點、中心、其他格依獨立三角位置分層，無樣本的層無列。`responses_summary` 中 seconds 是請求延遲總和。`format` 僅統計外層格式，沒有讀取圍欄內座標作第二次評分。
- `supply` 為每窗最多兩點，`same_` 依當窗交集數截斷；`first`、`second` 分順位，`near` 僅為距最近提案一格或兩格，無得分。`Z` 為 U 外新真單點，`F` 再限遠點，`Fs` 另須全窗逐件可行。`empty` 依無事件、只有已覆蓋件、含新件拆分。`opportunity` 另驗 O、U 加各組位置、只留新真單點、僅填位、去掉 M 及單換安全上限。`solver` 記計算量。
- `null_input` 提供每種 k 與目標數、61 種位移命中 0／1／2 的次數及萬次置換總分直方圖；前兩者獨立卷積，後者含等號加一修正。重做檔內置換仍需私有窗表。`gate` 的技術、背景、機會與提案條件是整批共同判定，成本、毛失及淨增按面板各算。技術失敗時不推論模型效力。
- `paid` 中 single、short2、long 為 1、2–60、至少 61 點的新事件，先排除與原框或首窗相交的整件。`guard` 的 lost 與 added 另含已覆蓋件；unsafe 計任一原事件、長件邊、完整群受損或正常、重複增加的檔數。`far_` 採遠點，`any_` 允許近移，`expect_` 是同窗同交換量的合法組合精確期望。`adoption` 的 donor 與 reselect 是固定實際交換窗後的真值診斷，無解時 fallback 退原 O；不回寫盲決策。

## 私有程序順序

兩包的 `code` 直接列出所用模組。為保持表格匿名，打包時只將 `history.py` 和 `join.py` 的來源名稱斷言換成等價的名單摘要核對。`anonymous_checks` 列原版與公開副本兩個摘要。原機重播使用原提交的程式，依固定計畫原目錄分別放置 pilot、nulls 和相鄰的 controls，並還原父版程式目錄及環境，不能直接把所有同名模組加到一個搜尋路徑。原機使用獨立工作目錄、CPU nice 19 與閒置 I/O、單執行緒數值庫，模型僅在專用本機容器執行。原機專屬路徑、私有映射、來源檔、服務日誌及模型不公開。

1. 核父 ZIP、計畫、pilot、controls、audit。E0 獨立執行 `bridge.py regress`、`bridge.py run`、`aggregate.py CPU`。全 870 檔均有正窗額；盲幾何另測零額，沿用父版的期望計算器只適用正窗額。
2. 歷史 H 信任端先登錄 `history.py`，圖面 `views_h.py`、`processor_h.py`，封存 `ask_h.py prepare`。本批 `serve_h.sh` 已結束，不得再次發送。本機模型只接收圖和固定提示。抽樣、方向與來源表留信任端。processor 實收指同一映像、同一版處理器對送出 PNG 的離線逐像素核對；沒有從推論引擎另行擷取中間張量。
3. `seal_h.py` 封答及重播，`check_h.py sealed` 驗拒收條件，核對公告後 `evaluate_h.py notice`，再執行 `evaluate_h.py` 與 `aggregate.py H`。分析端額外查核上輪曝光及格式失敗，沒有改盲程式。舊原始答卷、新模型答卷及歷史標記均不出原機。
4. 兩包分別以 `verify_public.py --export` 產表，再用 `release.sh` 組裝、掃描、試封、複驗及打包。公開驗收無法重演實圖推論、逐檔真值、求解見證或私有收據；這些由原機核對後僅匯出摘要與總計。
