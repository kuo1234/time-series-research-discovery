# 原機 CPU 工作單

[總覽](README.md) · [演算法](METHOD.md) · [驗收](EVALUATION.md) · [交付](RETURN.md) · [設定](protocol.json)

本頁是原機需要實作的步驟。計畫本身不含可直接啟動的新驅動。新建獨立工作目錄，保留 `code/、logs/、private/、out/` 和未修改的 `protocol.json`。不要將本輪結果寫回 CPU v1。以下所有執行與計算由原機負責。

## 1. 先確認現有檔案

|需要的內容|優先讀取位置|用途與替代|
|---|---|---|
|CPU v1 的規格、雜湊與參考表|[m2_n0_cpu_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-m2-n0-cpu-v1/m2_n0_cpu_v1.zip)，及同名 `.sha256`|核對 ZIP 摘要及 `SHA256SUMS`。程式和舊成績供對照，裡面沒有逐點 d、H 或完整標籤|
|逐點 d、H 與母段|CPU v1 原機工作目錄 `private/<key>.npz`，例如 `private/u0001.npz`|逐檔核對公開包 `pred_seal.json.files[key]`。主路徑直接取 `N0_NONE、M2_NONE`，並對照 `N0_Bi、N0_CAP240、M2_Bi、M2_CAP240`|
|無 CPU v1 的私有 NPZ 時|[Eva350](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-eva350-c309fbe4) 的 `curves/<file>.npz:AF` 及 [Dev V1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev-v1-b5736f43) 的 `autofocus_dev_v1_curves/b0_rescore_v1/<key>.npz:H__N0__none`|沿用[舊工作單](../m2_n0_cpu/RUN.md)的 M、V、P 路徑和原始封存清單。以 Eva `roster.csv` 接 file ↔ key，核對 `curves.sha256` 和 T01 `SEAL_pred.json`，只重建 CPU 分數讀出。無法用平滑曲線反推 d|
|真值與清理索引|[前輪 U 工作區](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea)的原機 `private/bundles/U350/<key>.npz:y`、`private/roster_private.csv`|或原版 U-Eva CSV 用前輪 `pd.read_csv(...).dropna()`。核對檔名、清理前後 T、保留列、輸入、檔案和清理後 int8 標籤摘要。公開的 U 包不含私有標籤|
|歷史計分與對照|CPU v1 的 `code/base.py、events.py、aggregate.py、paired.py`，U 的 `code/u_aggregate.py`，前輪 `nf.py、evaluate.py` 及作者 `evaluation_utils.py`|按 v1 `freeze.json.dependencies` 對照。先看既有模組的環境與外部依賴，避免直接執行會覆寫歷史輸出的入口|

如果只有 d，仍可完成 A、B 的預測部分。只有公開 CPU ZIP 時，可先驗規格和歷史表，無法從事件摘要重建峰形。不要從舊峰座標推算 d。若缺輸入請在 `errors.csv` 記下來源、鍵名、所缺欄位與可完成的部分，不補零、換資料或重跑模型。

## 2. 原機實作順序

### A　輸入與程式封存

1. 準備上表輸入，CPU only，設 `CUDA_VISIBLE_DEVICES=""`，OMP、MKL、OPENBLAS 每工作程序 1 執行緒。可依記憶體調整平行數，先處理長檔。按檔原子寫入，快取有效性以輸入、規格與程式摘要共同判斷。
2. 讀 CPU v1 `roster.csv`。驗證 u0001 至 u0350 唯一、23 來源、335 原訊號群。U279 固定排除 YAHOO 30、NAB 18、SMAP 16、MSL 7。保留同訊號異標籤的不同鍵。推論函式不接收這些分組欄位。
3. 實作 B 至 E 的程式及第 4 節人工測例。對計畫提交、`protocol.json`、完整程式、依賴、輸入與預定輸出鍵清單做 SHA-256，記 UTC 時間、套件版本、實際命令與種子。測例通過才開始正式流程。禁止依 U350 結果調突出程度、名額、弱段規則或切口。

### B　只用封存點分產生所有預測

- 每檔載入 d，依 [METHOD](METHOD.md) 重建兩種 H 和 P0。固定計算順序為同方向 N0 先取得 K，接著 M2。原始陣列摘要按 CPU v1 的小端 float64，mask 用 int8，段與峰用小端 int64。舊 NPZ 鍵規則為 `f"{method}_{smooth}_{alpha}0"`，末尾 0 表示未合併。例如 `M2_Bi_0.10`、`N0_CAP240_K0`，不可把 α 改成浮點再任意格式化。
- 完成 P0、P1、P2、G、GT、P3、S_ONLY、MID。固定 .1 和 K 另做 G_COUNT、TIME、同額候選、PROBE2 與容量所需的圖輸入。隨機期望在接回標籤後才求，此階段只封存候選池及每段名額。每個格保存 d、H、母段遮罩、最終遮罩、不同峰、母子關係、候選與全部切口的摘要及計數。
- 全部 key 完成後寫 `pred_seal.json`。私有快取建議每檔用數值陣列、偏移表及索引保存所有候選和每段的多個峰，避免 pickle 及逐點逐列迴圈。此階段不得讀 y、舊命中 ID 或有標籤結果表。封存完成才開 C。若有程式錯誤，保留失敗版和修正摘要，重封受影響範圍。

### C　先重播 P0 再做本輪比較

- 所有方向、固定三 α 及 K 用 v1 `receipts.csv` 的 `merged=0` 逐鍵檢查 `raw_sha,H_sha,mask_sha,bounds_sha,peak_sha`，固定門檻與 K。用 `alarms.csv.gz、transition.csv.gz` 核對每檔計數，`f1_by_source.csv、risk.csv、event_summary.csv` 核對各來源及 ALL。`direct_per_file.csv` 的 VUS-PR 只保留原值與對應雜湊。整數和座標要求完全相同，浮點分數與區間容差 1e−9，勿以表內顯示位數當判據。
- 對 Bi 固定及 K 核對上輪 `events.csv.gz` 事件序號、C、P、間距組、峰距與交集，及 `dense.csv` 的容量和雙中。CAP240 上輪無同樣完整的逐件表，須以本輪原曲線重建，能核對的逐檔與彙總項仍要核對。兩方向跨度相等的檔案，全部預測應完全一致。
- 先按正式格對照舊基準。任何不一致先定位版本、鍵、dtype、半開邊界和峰來源。相關比較列 `INCOMPLETE`，不納入穩定宣稱。保留未受影響格及全部錯誤。

|上輪 P0 固定 .1，N0 → M2|完全落空段|誤標正常點|短事件峰命中|單點峰命中|
|---|---:|---:|---:|---:|
|Bi U350|1,551 → 960|1,394,394 → 1,488,905|135 → 265|11 → 17|
|Bi U279|1,339 → 844|1,376,000 → 1,472,665|124 → 242|10 → 6|
|CAP240 U350|5,382 → 2,484|1,200,709 → 1,297,345|174 → 352|11 → 17|
|CAP240 U279|5,170 → 2,368|1,182,315 → 1,281,105|163 → 329|10 → 6|

另核對舊作者 F1-max 的 M2−N0 已報增幅，Bi +6.979／+6.891 pp，CAP240 +9.531／+9.686 pp。這些增幅在本輪多峰前就存在。

### D　多峰評分轉接與查因

舊版 `u_aggregate.measure(y,segments,truth)` 接受每段一個 `(a,b,p)`，`events.py` 有單峰上限斷言。分兩條路處理。

1. **段計數。** 每個最終段只生成一筆三元組，以該段已報峰中原始 d 最高、同高較早者作相容欄位。沿用作者、`nf.count` 與一對一交叉核對，確認峰變更不影響段計數。
2. **定位。** 從獨立的 `segment_id → peaks[]` 和 y 重建逐件命中、峰距、落空、重複及相鄰真對。不沿用舊三元組回傳的單峰旗標。多峰可能超過單峰上限，須用對應峰數的容量驗證。P0 的新舊兩條定位路徑必須完全一致。
3. 以同一批事件 ID 對齊每一步。執行[逐件失因、容量、同額與位移對照](EVALUATION.md)，保存母段交集與子段交集、實際切口及損失。先逐檔寫出結果，再跨來源彙總。

### E　統計、驗收與上傳

依[統計規則](EVALUATION.md)交主對照、額外效益、方向差、誤報與保護條件。完整重抽與刪一表由原機計算。比對每個摘要與逐檔合計、程式版本、失敗紀錄與輸出覆蓋，再按[回傳工作單](RETURN.md)將公開檔案打包並上傳。請在 PR 同時列未過與不可判定項目。

## 3. 進度與資源

先完成輸入與 P0 重播所需的預測封存，接著依 C、D、E 出表。原機沒有 GPU 需求。若記憶體有限，每檔按方向順序計算，利用相同 d 的平台及排序快取。全檔自然峰用單次掃描，區間交集用排序雙指標，圖只保留有邊的節點。來源重抽只對已彙總的分子、分母做矩陣運算。請保存每階段 wall time、CPU 併行、峰值 RSS、快取命中及續跑鍵。

## 4. 最少測例與守恆檢查

- 空警報、T＝1、常數、全段平台、跨母段邊界平台、首尾自然峰、長平台、同高峰、無自然附加峰但原段有高肩部。平手順序、純單側峰、K＝0／T、嚴格大於與剛好等於門檻都要有測例。
- 一段碰兩件、兩峰各命中一件。作者 TP＝2、一對一 TP＝1、P＝2。把兩峰都移進同一真事件仍保持段 TP，P 變 1 且多一個重複。再測兩段碰同一件的作者重複 TP。
- 兩峰間一點谷底可移除、相鄰點無谷不可切、等深谷取早、切口深度等於門檻、三峰連切、切入真事件、MID 和 P3 同刪點數。每個切口均有陰性點、保留全峰、切完段數等於 GT 段數加有效切口數。
- 一次拒絕真段、一次拒絕假段、縮邊失去邊緣事件、純切產生新 FP。逐件失因守恆。P1、P2 的錨點和段計數恆等，P3 與 G 峰集合相同。K 對 N0 的遮罩與固定 .1 完全一致。
- 小圖窮舉驗容量，含跨段同一真事件、固定錨點重複命中。小候選池枚舉驗隨機期望，含 m＝0、m＝n、同段兩件、跨段同一件。來源整群抽樣檢查左右同索引與零分母。故意漏一鍵、重複一鍵、交換同訊號不同標籤的兩檔，驗證會擋下。
