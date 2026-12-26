# MIX10 真實資料交接清單與 CPU 重播規格

**給原機的任務只有匯出、驗包與私下傳回。** 最少收原 MIX10 十檔的完整逐點視覺分數、母框、舊點及分開的評分標記。有現成 NIGHT01 封存時，建議一次打成含三組的 30 檔包。兩種包擇一即可。無須跑 GPU、重建模型、重選樣本或先跑任何新方法。

這是 PR #131 的開發資料交接，沿用[原機 MIX10][mix]、[後續回覆][reply]及 [NIGHT01 的來源勘誤][night]。本頁列出的數字是**原機驗收基準**。新 CPU 實驗從收件重播開始，主稿與確認組維持原狀。

## 1　可以直接轉交原機

1. 取本頁同一版的 [pack_real.py](pack_real.py)。這支程式可獨立執行，只需 Python 3.10+ 和 NumPy。請使用能以 `python3 -IB -c 'import numpy'` 載入 NumPy 的環境。毋須把私有目錄搬進 Git。
2. `LAB` 指向**含有私有工作檔**的 `autofocus_v1`，其下有 `mix10/in/`、`vit_parallel4/`、`vec870/` 等目錄。`PACK` 填這支程式的實際位置。`OUT` 請用工作樹及 Git 以外、未存在的私人目錄。
3. 依手邊資料選一種模式。程式預設只取原 MIX10。若 `night01/` 的整組工作檔也在，把 `EXTRA=()` **改成** `EXTRA=(--include-night)` 即可。只缺選配時先交十檔。
4. 以 Bash 執行下列指令。打包會先自驗，接著從磁碟獨立重讀。看到兩次 `PASS mix10-real-cpu/v1` 與校驗通過後再傳。

```bash
set -euo pipefail
umask 077
LAB=/absolute/path/to/private/autofocus_v1
PACK=/absolute/path/to/pack_real.py
OUT="$HOME/private-exports/mix10-cpu-01"
EXTRA=()
python3 -IB "$PACK" create --root "$LAB" --out "$OUT" "${EXTRA[@]}"
python3 -IB "$PACK" verify "$OUT"
(cd "$OUT" && sha256sum -c mix10_real_cpu_v1.zip.sha256)
```

5. **私下回傳下列兩個檔案**，可直接附在原對話。若介面無法附 `.sha256`，把該檔的一行文字貼在同一則私訊。保留原檔名、不要二次壓縮。可另附 `PASS` 合計與 Python、NumPy 版本。沒有 `sha256sum` 時，`verify` 已獨立檢查外部摘要及包內成員。
   - `mix10_real_cpu_v1.zip`
   - `mix10_real_cpu_v1.zip.sha256`，格式為 64 位小寫十六進位、兩個空白、ZIP 檔名、LF。

**請勿上傳公開 Release、PR 附件、Issue、Git 或公開分享連結。** 逐點分數、長度和標記仍可能被比對識別，代號僅降低直接辨識風險。ZIP 本身未加密。只透過有權限的私有通道傳送。公開 PR 可回報模式、檔數與是否通過。若有資料使用限制，保留受限檔案於原機，先說明缺哪一組。

## 2　選哪些真實檔案

|優先度|既有面板|用途|交付方式|
|---|---|---|---|
|必要|MIX10 全十檔|重播原 D、GAIN、TWO，核對哪些點能移走、哪些新點只用來補洞|預設模式即可開始|
|建議一起給|SINGLE10 全十檔|原 MIX10 沒有單點。用這組檢查移走唯一命中、單點與密集短段退步|`--include-night` 同時含兩個 NIGHT01 面板|
|建議一起給|MIX10-B 全十檔|在另一組長短共存資料重看移出風險、長保護及跨來源穩定性|同上，與前兩組無重複檔|

三組均來自已曝光 U350，保留原封存成員與分母。選配組也已看過結果，僅供反證與開發。三組分開計分，不能合併成未見測試。**不需要整套 U350、未開標資料、VLM 確認組、原始時序值、圖像、模型權重或任何帳號資訊。**

## 3　原機只讀來源

以下路徑相對 `LAB`。程式只取封存索引列出的檔案，沒有目錄遞迴打包。所有 `<key>`、`<b>`、`<v>` 與來源原名都只在原機使用。

|原機檔案|要讀的內容及核對方式|寫入交付包|
|---|---|---|
|`mix10/inputs.json`、`mix10/private.json`|由[原封存][freeze]固定輸入索引，核對 roster 及每個輸入 SHA-256。鍵集合須一一對應|無|
|`mix10/in/<key>.npz`|讀[原機匯出][prep]保留的同軸向量與座標|僅 §4 六個欄位|
|選配 `night01/freeze.json`、`inputs.json`、`groups.json`、`private.json` 及 `in/<key>.npz`|依 [rectify.py][fix] 指定的 freeze 追索分組、索引及 roster。兩組各十檔，跨三組檢查原案例與標記鍵都不重複|同一規格六欄及評分側面板名|
|`vit_parallel4/out/REAL_opened.json`、`vit_parallel4/private/REAL/labels/<b>.npz`|依[原評分入口][score]核對 `truth[b]` 摘要，讀取同一條序列的 `y`|只匯出二元 `y`|
|`vec870/private/list.csv`|以 UTF-8 BOM 相容方式讀取 `scope=old` 列，依 `key=v` 查 `source`。依勘誤回到原表，避免沿用 NIGHT01 早期錯誤來源計數|只留跨面板一致的來源代號|

**接合細節。** 兩套 `private.json` 都以各自的 `key` 查得 `[k,b,u,v]`。第二項 `b` 查真值，第四項 `v` 查來源。不可用檔案列舉順序、排序名次、相同長度或前綴猜配。打包前以原機封存的 SHA-256 逐項驗證。程式隨機打散整批後給新代號，用同一張記憶體內的來源表跨組編碼。包內沒有原鍵、真名、原檔雜湊或可逆對照。重打包會產生新代號及摘要，請成對保留同一次的兩份輸出。

## 4　ZIP 內容與型別

```text
mix10_real_cpu_v1.zip
├── manifest.json
├── inputs/
│   ├── C001.npz
│   └── … C010.npz 或 C030.npz
└── scoring/
    ├── cohorts.csv
    ├── C001.npz
    └── … C010.npz 或 C030.npz
```

共 22 或 62 個檔案成員。`Cnnn` 是僅供接合的新代號，序號不表達原順序、來源或面板。兩邊檔名集合完全相同。NPZ 僅有純數值陣列，使用 `allow_pickle=False`。分數與標記都是完整單檔時間軸，`T≥240`，不切窗、不補點、不截尾、不移相。

|位置|欄名|形狀與型別|定義|
|---|---|---|---|
|`inputs`|`d`|`(T,)`，原數值型別|M2 原逐點讀出，來自 `x['d']`。小寫 `d` 是分數，舊定位集合 D 另存於 `pts`|
|`inputs`|`fine`|`(T,)`，原數值型別|W60 逐點讀出，來自 `x['f']`|
|`inputs`|`local`|`(T,)`，原數值型別|CLIP 第四層逐點讀出，來自 `x['l4']`|
|`inputs`|`boxes`|`(B,2)`，整數|原 M2 Bi α=0.1 母框，按時間排列、不重疊，零起算半開區間 `[lo,hi)`，`0≤lo<hi≤T`|
|`inputs`|`p0`|`(B,)`，整數|每框一個鎖定主峰，`lo≤p0[i]<hi`，與框逐列對應|
|`inputs`|`pts`|`(K,)`，整數|原 D＝E6 L4_LOCK2 的 `slots[:,3]`。每框 1–4 點，首個為 P0，全檔無重複。保持原框與槽位順序，不另行排序|
|`scoring`|`y`|`(T,)`，`uint8`|只允許 0、1，先驗原值再轉型。標記與輸入共用相同整點座標|

三路分數均須有限。原樣保留並列分、精度及時間順序，禁止先改成名次、做二次平滑或只輸出高峰。空框時 `boxes.shape=(0,2)`，兩個點向量皆為長度零的整數陣列。候選峰池、格子、五點窗、事件清單和 61 點窗可由雲端重建。

- `scoring/cohorts.csv` 只有 `case,panel,group` 三欄，ASCII、LF。例如 `C001,MIX10,G01`。同來源共用同一 `Gnn`，僅供來源分層及逐一移除分析。不能拿來做選點特徵。
- `manifest.json` 的 `format` 為 `mix10-real-cpu/v1`。`files` 以相對路徑列出除自身外每一檔的 `bytes` 與 `sha256`。摘要針對重新封裝的成員位元組，外部摘要涵蓋整包。
- 排除 `dual`、`starts`、token、逐案命中、方法輸出、私有收據與日誌。這份資料足以重播三路盲選和幾何保護。需要欄內墨跡的 INK、重新畫圖、frozen token 分析及新前向另有資料需求，本次不收。

## 5　驗收數字與失敗處理

以每檔最大連續正段為事件。短件為 1–60 點，單點包含在短件內，長件為至少 61 點。至少一個 D 中心落在事件內才算精確命中，同一事件只計一次。每檔都有 `K = 命中短 + 命中長 + 正常中心 + 重複中心`。這裡的正常中心數與正式警報誤報率分開看。

|面板|檔 / 來源|總 T|總 K|短 / 單 / 長事件|D 命中短 / 單 / 長|正常 / 重複中心|
|---|---:|---:|---:|---:|---:|---:|
|[MIX10][base]|10 / 8|378,222|184|138 / 0 / 41|37 / 0 / 28|63 / 56|
|[SINGLE10][corrected]|10 / 6|62,364|149|4,089 / 3,628 / 1|51 / 27 / 1|97 / 0|
|[MIX10-B][corrected]|10 / 5|338,924|222|317 / 195 / 17|40 / 2 / 13|137 / 32|

程式還核對原 MIX10 共 64 個 P0。打包端核對原封存與對照鍵，收件端能重驗封裝、座標和合計。匿名包不含私有對照，僅憑彙總一致無法獨立證明每條原始身分。SHA-256 可偵測傳輸改動，請保留原機封存以便追查。

|遇到的情況|處理方式|
|---|---|
|`STOP` 顯示來源檔缺失、權限不足或 SHA-256 不合|檢查 `LAB` 及是否取到同一輪未改寫的快取。不要重存 JSON、修改封存摘要或拿另一輪替代。缺 NIGHT01 可移除選配參數重試|
|框、P0、D、標記或分母失配|停止該包。先查半開端點、`slots[:,3]` 與第二個標記鍵。不要排序修補、插值、換檔或手工改標|
|目錄已存在或位於 Git 內|改用新的私人輸出路徑。打包失敗不交付半成品|
|收件校驗失敗|用同一次成功輸出的 ZIP 和摘要重傳。若重打，兩份都更新|
|原機時間久了只剩其他層快取|私下只回報缺哪類檔、可用陣列名與形狀、錯誤類別。先評估可否從既有封存重建，不必先重跑推論|

## 6　交付後由雲端完成

1. **收件。** 在私人工作區先驗外部摘要、白名單、每個成員及 §5 的 D 基準，不執行包內程式。包內目錄提供邏輯分隔，無法自行保證盲測。核對程式可以讀標記，後續選點程序只讀抽出的 `inputs/`，不給原 ZIP、來源、面板或 `scoring/`。每例只將 `(d,fine,local,pts,p0,boxes)` 依序送入 [propose](transfer.py)。封存規則、種子、每檔候選與摘要後再交評分。看過逐件結果後設計的變體另列為探索。
2. **先重播，差異未解前不調參。** 核對[原機回覆][reply]的原十檔 43,902 個合法峰、90 個強峰、每檔至多四換時全峰池只靠舊錨 10、允許新點補洞 15、扣除保護占用後餘額 10，強峰池 4 → 4。15 包含用於補洞的點，不能推成 15 個自由遠移名額。另對[原機第二輪][second]核 GAIN 命中 39 短 / 28 長、TWO 命中 40 短 / 29 長及各 63 個正常中心。原機已回覆容量，這次要補的是完整盲選及逐件失得。
3. **比較與反證。** 固定每檔 K、P0、母框、同一合法峰池與每格至多一個新中心。先驗全部 61 點窗及原已命中長件身分，再比較 GAIN、TWO、ONE、UNION2、ALIGN2。固定移出點，比 RAW 與 200 次同預算隨機。固定移入點，再比可讓出哪些舊點。把補洞位置與可自由調配位置拆開，另查單點唯一命中、同格多短、長段多峰與逐一移除來源。額外加點的結果分表。
4. **決策。** 任何舊長件損失直接否決。舊短件有損失、任一檔正常中心增加，或增益只來自少數來源，均列風險。報告新增與失去的相異事件、正常與重複中心、空五點窗及窗內正常點。逐件呈現舊件損失，另報淨增。這條線保持原 M2 排名與 Bi 警報，候選定位改善不能據此宣稱正式 VUS-PR 或框 F1 改善。
5. **公開邊界。** PR 僅交方法、可重現的小型人工測試、彙總結果與限制。逐檔分數、位置、真值、面板對照及可追溯的原機資訊留在私人工作區。現階段維持 Frozen CLIP、不訓練、不新增原始時序偵測分支。

### 維護者測試

於本目錄執行 `python3 -B -m unittest -v test_pack_real`。[測試](test_pack_real.py)在暫存目錄建立人工來源，覆蓋兩種大小、混合精度、非時間排序槽位、序列兩端、長度 1 / 60 / 61、摘要和成員異常、錯誤座標、標記與封存分母，也把解包輸入交給既有選點介面。測試中的人工摘要只在單元測試程序內生效，正式指令沒有略過封存核對的選項。

[mix]: https://github.com/kuo1234/time-series-research-discovery/blob/9347106c2a43f920619a716b0598f762bfb3f703/research/core_synthesis_2026_12_02/stage12/autofocus_v1/mix10/README.md
[freeze]: https://github.com/kuo1234/time-series-research-discovery/blob/9347106c2a43f920619a716b0598f762bfb3f703/research/core_synthesis_2026_12_02/stage12/autofocus_v1/mix10/freeze.json
[prep]: https://github.com/kuo1234/time-series-research-discovery/blob/9347106c2a43f920619a716b0598f762bfb3f703/research/core_synthesis_2026_12_02/stage12/autofocus_v1/mix10/prep.py
[score]: https://github.com/kuo1234/time-series-research-discovery/blob/9347106c2a43f920619a716b0598f762bfb3f703/research/core_synthesis_2026_12_02/stage12/autofocus_v1/mix10/evaluate2.py
[base]: https://github.com/kuo1234/time-series-research-discovery/blob/9347106c2a43f920619a716b0598f762bfb3f703/research/core_synthesis_2026_12_02/stage12/autofocus_v1/mix10/summary.json
[second]: https://github.com/kuo1234/time-series-research-discovery/blob/9347106c2a43f920619a716b0598f762bfb3f703/research/core_synthesis_2026_12_02/stage12/autofocus_v1/mix10/summary2.json
[night]: https://github.com/kuo1234/time-series-research-discovery/blob/3200f5f84f248ddc543f623b4de397218b4f3d48/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night01/README.md
[fix]: https://github.com/kuo1234/time-series-research-discovery/blob/3200f5f84f248ddc543f623b4de397218b4f3d48/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night01/rectify.py
[corrected]: https://github.com/kuo1234/time-series-research-discovery/blob/3200f5f84f248ddc543f623b4de397218b4f3d48/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night01/corrected/summary2.json
[reply]: https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8099469800
