# 重算與驗收

## 公開包

已驗版本為 Python 3.12.3、NumPy 1.26.4。先比對發布摘要。Linux 上從兩個下載檔的目錄執行下列命令，解壓時使用全新位置。保留斷言，使用 `-IB` 以免把快取寫入驗收目錄。

```bash
name=rel4_autonomous_history_replay_v1_1
sha256sum -c "$name.zip.sha256"
unzip -tq "$name.zip"
unzip -q "$name.zip"
cd "$name"
sha256sum -c SHA256SUMS
python3 -IB verify_public.py "../$name.zip"
python3 -IB code/rel4_h_review/gate.py . | cmp - joint_gate.json
python3 -IB code/check_archive.py "../$name.zip"
```

最後一行在暫存副本檢查路徑、成員重複、連結、CRC、內外摘要、解壓內容、重算及五項拒收。`verify.log` 記錄加入該檔前的試封驗收，最終摘要多一項。`manifest.json` 中時間為 UTC Unix 秒，公告編號指 PR #129。`seal` 以 JSON 鍵排序、無額外空白序列化，摘要應等於 `locked`。舊、新決策摘要均對整份私有索引計算。

驗收器以 `source.csv` 和 `null_input.csv` 重建衍生統計，檢查 122,265 列來源、900 列配對與 8,550 列敏感度，並與固定跨面板判定逐項比對。兩個精確上尾另用整數多項式重算，置換上尾由分數直方圖重算。從頭重排五窗、核私有收據、逐檔接標、重做求解或檢查見證均需原機資料。公開包沒有原文、原圖、個別座標、可還原題號、真值或個別決策。

## 表格

- `format`、`responses_summary`、`calibration` 各有 `_v1` 原檔。原文外層圍欄與內文解碼分開計；`responses_summary` 中延遲與 tokens 均屬歷史請求。`rates` 補列端點、中心及其他內格，零分母為 NA。`views` 沿用已核摘要的原圖面統計。`cost` 記錄兩次盲重播、計分、彙總及首次匯表的 CPU 和牆鐘秒數，磁碟用量只計兩批盲端和逐檔計分輸出。測試、傳輸、打包與既有資料未計。`historical_` 類別單列舊用量。
- `sample`、`sampling`、`fixed` 核對曝光、抽樣和原正式結果。每面板內同來源的檔數只計一次。`paired` 是同檔相減，`stress` 去個別來源、最大正貢獻、前三正貢獻或三集中來源。`duplicate_sensitivity` 依正反兩圖的雜湊組合，`all` 全收、`distinct` 每組留第一窗、`weighted` 組內平分一窗。主判定全收。
- `consensus`、`mk`、`ranks` 以每窗 M 個數 m 與交集點數 k 彙整。`both_M` 為精確交集，`common_both_first` 為兩向首點均命中同一 M。`rescue` 為首點未中、第二點中；`double_M` 為兩點都中。`supply` 的 `near` 計目標到最近提案的格距。`empty` 分無事件、僅已覆蓋、含新件。`same_` 依當窗 k 取各臂前 k 點。
- `opportunity`：Z 為 U 外真單點，F 加遠距限制，Fs 加全窗安全可行限制，M 再排除七臂前二。`S` 為安全新單點上限，`min_M`、`max_M` 固定 S 再求兩端，`possible` 逐一強制，`required` 逐一排除。`solver` 彙整求解與查核次數。`null_input` 中 `uniform` 順序為 k_m，`shift` 為 61 種位移各中 0／1／2 個的次數，`count` 為萬次置換直方圖。
- `adoption` 的 `rejected` 是未付提案，`rejected_products` 是同窗交換的反事實組合中間距不合法者。`donor` 固定實際換入點，`reselect` 允許在相同交換窗重選，兩者是使用真值的診斷。`paid` 中 `far_` 限遠點，`any_` 允許近移，`expect_` 為同實付窗均勻合法組合的精確期望。新事件先排除已覆蓋整件。`guard` 和 `dense` 另查原事件、逐窗長邊、聯集及完整群。`gate` 的 B39 `gain` 不適用；聯合判決以 `joint_gate.json` 為準。

## 原機執行順序

原機 CPU 使用 nice 19、閒置 I/O、單執行緒數值庫、獨立快取及全新工作目錄。父版保持唯讀。以下為程序紀錄，公開包不含執行私有步驟所需的資料和環境。

1. 核 E0 及 H 原包、舊驗收器、`audit.py`、`gate.py` 及契約。以固定審查提交的 `replay.py` 讀取 H 私有目錄和三個父專案，各以全新目錄執行一次。每次先重現原版所有拒收及原決策，兩份新輸出整目錄比對。
2. `lock_replay.py` 凍結腳本與相依摘要。2026-12-28 UTC 16:35:02 封存，16:35:49 公告，16:35:59 核對公告並開標。獨立執行 `score_replay.py`，16:36:10 完成。保留原字串，只給計分程序衍生副本。`aggregate.py H` 僅向新位置寫出來源及機會表。
3. `verify_public.py --export` 在已放妥來源、機會、舊格式與固定程式的新目錄建表一次。`release.sh` 組裝、掃描、試封與複驗。`code/v1` 收錄核定的父版計分模組與原驗收器，`history.py`、`join.py` 沿用父包匿名副本，兩份摘要見 `anonymous_checks`。原機依 `manifest.json` 的父提交與原目錄載入相依程式。公開重算只使用原驗收器的加總部分和本版獨立驗收入口。
