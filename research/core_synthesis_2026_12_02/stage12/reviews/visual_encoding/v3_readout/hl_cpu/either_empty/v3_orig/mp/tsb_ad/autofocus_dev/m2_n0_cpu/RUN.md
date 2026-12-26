# 原機 CPU 工作單

[總計畫](README.md) · [指標與判定](METRICS.md) · [交付](RETURN.md) · [固定設定](protocol.json)

## 0　準備輸入

先找原機現成檔案。以下是根目錄代號，請在實驗紀錄寫下實際版本。可直接從 ZIP 讀取，不必複製整批分數圖。

|代號|來源與精確位置|用途|
|---|---|---|
|M|[M2 Evaluation](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-eva350-c309fbe4) 的 `run350/` 工作目錄或解壓根目錄。已發布的 `eva350_c309fbe4_01.zip` 含名冊、計分表與曲線|`roster.csv`、`windows.csv`、`scores_official.csv`、`scores.csv`、`result.json`、`SEAL.sha256`、`curves.sha256`、`curves/<file>.npz`。file 包含 .csv，保留 `.csv.npz`|
|V|[Dev V1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev-v1-b5736f43) 的 `autofocus_dev_v1.zip` 內 `autofocus_dev_v1/b0_rescore_v1/`|T01 的 `tables/vus_per_file.csv.gz`、`scores/<key>__N0__none.csv.gz`、`scores/<key>__B0__none.csv.gz`、`tables/means.csv`、`tables/risk.csv`、`s4.csv`、`SEAL_pred.json`、`RULES_SEALED.txt` 及 `code/`|
|P|T01 原機 `pred/<key>.npz` 或同一 release 的 `autofocus_dev_v1_curves.zip` 內 `autofocus_dev_v1_curves/b0_rescore_v1/<key>.npz`|N0、舊 B0 的原始未平滑分數。用 V 的 `SEAL_pred.json.files[key]` 逐檔驗證。T02 的 `smooth_cap_v1` 目錄另供 CAP240 重播|
|U|[U350 前輪](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea) 的原機 `private/roster_private.csv`、`private/bundles/U350/<key>.npz`，或同版官方 U-Eva CSV 與資料|y、w、原檔與清理後訊號摘要。前輪公開包含 `code/u_aggregate.py`、`risk.csv`、`roster.csv`、`receipts.csv`。公開包不含原始真值|

**無須另跑的部分。** 只補 NONE 排名區間用 M 的表格和 V 即可。F1、誤報與定位需要 M、P 和真值。若只剩 U 的 `private/encode/local/<key>.npz`，N0 用其 `A`，先比對 T01 NONE 與舊 Bi 封存。不能從平滑分數反推 N0。若缺舊 B0，先完成 N0 對 M2，在消融表列 `NOT_RUN`。缺 M2 或 N0 的原始曲線時仍先交排名區間，列出欠缺鍵，不重新推論。

### 環境與腳本

- 新建 `m2_n0_cpu_v1/` 工作區，分 `private/`、`out/`、`logs/`。原封存只讀。`CUDA_VISIBLE_DEVICES=""`，每個 CPU worker 將 OMP、MKL、OpenBLAS 執行緒設為 1，依可用記憶體決定工作數，長檔先排。單檔原子寫入，續跑前比對輸入與程式摘要。
- 重用 V 的 `code/prep.py`、`score.py`、`analyze.py` 和 T02 `code/prep2.py`、`analyze2.py` 的對應函式。請原機實作讀 M2、統一命名、跨輪配對、同額峰值與交付轉接。既有腳本寫死部分方法名與路徑，直接執行整套舊流程會混入其他實驗。
- 沿用 T01 的 `nf.py`、`u_aggregate.py`、`tri_v2/driver/evaluate.py` 和作者 `evaluation_utils.py`。依 `RULES_SEALED.txt` 核實原始依賴，作者模組由 `evaluate.author()` 核驗。可參照 [T01 依賴核對](../review/AUDIT.md)、[U 原機流程](../../u_final/RUN.md)、[TSB 計分器](../../tsb_score.py)與[上游版本清單](../../upstream.sha256)。只記錄有用的套件版本和實際程式摘要，公開時移除私人路徑。
- 分兩步封存。先凍結本計畫版本、原機轉接程式、依賴、輸入清單、種子和例外。再由只讀取曲線、T 和匿名鍵的流程完成 H、門檻、區間與峰，寫預測摘要。計分流程驗證摘要後才讀標籤與歷史結果。既有分數已曝光，隔離的用途是防止讀出依標籤變動。

## 1　先完成表格配對與身分檢查

1. 由 M 的 `roster.csv` 建立唯一 `file ↔ key` 對照。`scores_official.csv` 首欄無標頭，按檔名連接，不能按列號。U 官方順序鍵為 `u0001` 至 `u0350`。檢查 350 個唯一檔與鍵、23 個來源、舊旗標 71 檔。U279 排除原 30 YAHOO、18 NAB、16 SMAP、7 MSL。保留原始來源名稱，勿換用 U281。
2. M2、新 B0 取 M 的 `AF`、`B0`。不用 `B0_sealed` 當新 B0。N0、舊 B0 取 V 的 `direction=none, metric=VUS-PR, status=OK`。按檔核 ⟨來源、T、w、overlap⟩，比對 V 的兩張逐檔 gzip 和歷史總表、舊 B0 與 `B0_sealed`，數值容差 1e−9。不可從 [前次展示表](../eva350_review/evidence/keys.csv) 捨入值重抽。
3. 用 [統計規格](METRICS.md) 補全 NONE 區間，先以 M2 對新 B0 的原機區間驗證流程。此階段不依賴後續門檻或選峰。
4. 曲線重播前核對 M 的 16 個封存項、350 份曲線和 P 的 NPZ 摘要。主封存清單 SHA-256 為 `c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e`，`curves.sha256` 摘要為 `9780d10fe3cadb30081bacf3fbd79158e1b17209e9e48f3a7803dd315f90229d`。M2 的 maps 清單為事後驗收，本輪不重新建立 maps。
5. 核對程式、計分窗與版本後再接回新結果。只需讀 V 的表格時可以不開啟 P。若使用已保存的 U bundle，取其中 `y,w`，核對對應 `private/roster_private.csv` 的輸入、檔名及保留列摘要。原始標註相異的同訊號檔不能共用 y。

## 2　準備四路原始點分與四種公平讀出

|方法代碼|逐點原始向量 d|角色|
|---|---|---|
|`N0`|P 的 `H__N0__none`|ViT4TS 釋版索引與 P/M/L、中位數參考，唯一原始基準。不要改為 FIXED|
|`M2`|M 的 `AF`|一次封存的多倍率 F³ 曲線。不得再標準化各倍率、平滑後重算權重或加入 W30|
|`B0_new`|M 的 `B0`|同引擎單倍率基準|
|`B0_old`|P 的 `H__B0__none`|歷史單倍率，核對尾窗及讀出差異|

將各向量讀成一維 float64，長度與 T 相同，無 NaN、Inf。分數和門檻均不事先捨入。每一種平滑都從 d 獨立開始。定義 `s=max(1,T//100)`，`E(x,s)=pd.Series(x,dtype=float).ewm(span=s,adjust=True).mean().to_numpy()`。

|代碼|警報與排名用的 H|用途|
|---|---|---|
|NONE|`d.copy()`|已知排名主比較。程式必須顯式分支，舊 `nf.smooth` 會把非 F 方向送入 Bi|
|F|`E(d,s)`|原釋版前向對前向|
|Bi|`(E(d,s)+E(d[::-1],s)[::-1])/2`|作者 F1、誤報、短事件主比較。兩路各從原始分數出發|
|CAP240|同 Bi，改用 `min(s,240)`|預設敏感度。s ≤ 240 的檔案須與 Bi 完全一致|

不得用 M2 的最佳平滑對 N0 的其他平滑。Bi 會利用未來點，屬離線比較。全檔評分，不切訓練前綴、不另做平移、裁頭尾或索引修復。`w` 是官方評分窗，與平滑跨度、ViT 視窗和事件長度分開。

### 警報輸出

- 固定字串順序 `0.1, 0.01, 0.001`。對各檔各 H 用 `q=mean(H)+ndtri(1−α)×std(H,ddof=0)`，嚴格 `H>q`。這是常態分位門檻，α 不保證實際報出同一比例。常數檔保留，按相同程式處理並標記。
- `nf.runs` 產生零起算半開區間 [a,b)。每段交出一個峰 `a+argmax(d[a:b])`，平手取最早。固定主流程為 `nf.alarms_from(H,d)`。H 用於偵測，各方法自己的未平滑 d 用於定位。
- 所有固定 α 均保留原段及合併副本。副本依 T02，下一段起點減上段終點 **<240** 時遞迴合併並填滿中間空隙，等於 240 不合併。新段在整段 d 上重選一峰。兩邊都做相同處理。VUS-PR 不跟著合併重算，作者 F1-max 在各版本內分別選 α。
- 同點數副本以同檔、同方向、未合併 N0 的 α＝0.1 警報遮罩得到 K。雙方各自對 H 使用 `argsort(-H,kind="stable")[:K]`，取原時間順序組段、用 d 選峰。K＝0 回空，K＝T 回整段。所有方法恰好 K 點，不再填縫。N0 自身須重現固定 0.1 的遮罩、段和峰。舊 T01 的 matched 分支曾改用 H 選峰，另存 `legacy_H_peak` 供重播，不准混入主表。

## 3　計分與原機自查

**官方分數。** TSB-AD 固定 `2d7471eb05d94061bdb5ffbbc38741201124e9e9`，清理後第一欄 x 算 `find_length_rank(x.reshape(-1,1),rank=1)`。核對 M 的 windows、歷史 w 與實際輸入。若由 CSV 重建，沿用前輪 `pd.read_csv(...).dropna()`，保留原長、kept 索引摘要、連續小端 float64 訊號摘要、int8 標籤摘要。確認標籤為 0/1。按檔名、鍵、來源、摘要對齊，絕不能只按訊號雜湊配標籤。

以官方 `generate_curve(y,z,w,"opt",250)[-1]` 計 VUS-PR，z 是 H 在該檔做 min–max 後的分數，極差為 0 時 z 全零。這項正規化只在評排名時使用。可沿用已核實的官方逐檔快取，記錄命中來源。新結果須走官方程式。若先用 fast 版，主表仍以官方值為準，逐格差 ≤1e−9。若沿用 `tsb_score.score_series`，它有方法白名單，請另寫只作 API 轉接的包裝並保存實際臂名，勿修改歷史封存。

**優先完成 N0 和 M2。** 至少將這兩臂的 NONE 在相同環境全 350 檔官方重播，逐檔與兩輪舊值核對。F、Bi、CAP240 四路已存者逐檔驗證來源，缺項才新算。若跨輪不一致，保留歷史配對與同環境重播兩表，查出標籤、w、清理、版本或精度原因前，禁止混用兩表判定。

|封存檢查|應見結果及處理|
|---|---|
|原 N0 Bi|若 U 的 `H__N0__0__Bi`、`S__N0__0__Bi__<α>` 仍在，逐檔比對曲線、三組段與峰。若只剩公開包，核對 T01 逐檔 VUS 和下列歷史總表，標示未驗證逐位重播|
|N0 Bi、0.1、未合併，U350|FP 段 1,551、誤標正常點 1,394,394、FN 13,620。短事件 13,640，覆蓋 1,609，峰命中 135，其中單點 11、2–60 點 124|
|同口徑 U279|FP 段 1,339、誤標正常點 1,376,000、FN 13,605。短事件 13,582，覆蓋 1,565，峰命中 124，其中單點 10、2–60 點 114|
|原機測例|空警報、常數分數、K＝0／T、並列峰、尾點真事件、首尾預測、合併間距 239／240、一警報碰兩事件、兩警報碰一事件、相同輸入不同標註、重複鍵或缺檔必須攔下|
|跨臂一致性|預測鍵唯一，端點不越界，峰在段內。固定段換峰不能改變 H、遮罩、TP／FP／FN、VUS 或 F1。已報數字對齊後才做新判讀|

缺件或不一致不得刪列、用 0 補成完整或悄悄換快取。保留錯誤與診斷，繼續能獨立完成的部分。只有程式錯誤可以原規格重跑，列前後摘要、影響鍵和原因。
