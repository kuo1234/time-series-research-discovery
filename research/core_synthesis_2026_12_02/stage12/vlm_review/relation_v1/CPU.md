# 原機 CPU 工作表｜V1 候選供給、V3 舊答卷與 V4 免提問對照

## T0　環境與稽核

使用獨立的新目錄，原始封存唯讀。建議 Python 3.10+、NumPy，H1 另需舊 MULTI1 的依賴（含 SciPy），製圖需 Matplotlib。記錄實際版本與 Git SHA。停用 Python 的 `-O`，舊程式使用 assert。下列命令由原機執行，工作目錄為本計畫，環境變數指原機實存路徑。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK/private" "$WORK/public"
python -B -m unittest discover -s code -p 'test_rel.py' -v
```

1. H 沿用 [f187c8f0 的 vlm_outside1](https://github.com/kuo1234/time-series-research-discovery/tree/f187c8f0/research/core_synthesis_2026_12_02/stage12/vlm_outside1) 與 [原版 core.py](https://github.com/kuo1234/time-series-research-discovery/blob/f187c8f0/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/core.py)。使用原機原有的同版工作樹或唯讀匯出。此 PR 不複製舊模型執行環境。
2. `LOCAL2` 含 real3-v1/selection.json、public/pred_seal.json 和 private/<key>.json.gz。 `BASE` 含 out/pred_seal.json、out/roster.csv 與 private/<key>.npz 的 M2_NONE。 `HISTORY` 含 q1、retry、center、first、micro 的 queue.jsonl 及 answers.jsonl。 `TRUTH` 含 <key>.npy，只在評分端掛載。 `STAGE12` 指上述研究快照的 stage12。
3. 原 MULTI1 的 import 鏈需要同目錄 pair1、inner1、overview_d_score 等舊檔。若路徑或資料版本不同，記錄缺項，先處理其他任務。不得略過摘要斷言後仍稱同一批。歷史包只有部分公開彙總，單靠下載的 ZIP 無法重建每一格。

## H1～H3　實際可重播的 REAL3

```bash
export PYTHONPATH="$STAGE12/vlm_outside1:$STAGE12/vlm_parallel1${PYTHONPATH:+:$PYTHONPATH}"
nice -n 19 python -B code/historical.py prepare "$LOCAL2" "$BASE" "$HISTORY" "$WORK/private/h.json"
# 將終端印出的摘要、程式版本、時間先寫入封存日誌，評分程序由封存日誌讀取 H_PIN
nice -n 19 python -B code/historical.py score "$WORK/private/h.json" "$H_PIN" "$BASE" "$TRUTH" "$WORK/private/h_audit.json"
```

**第一道回歸檢查。** 53 檔、279 母框、41 檔有名額、73 個追加點、179 組舊 MICRO。含 P0 的第一格最高分、中心、MICRO 及最遠格 MICRO 分別命中 144、146、150、151 件。母框有第二件的 59 框在已問、正判、送 FIRST、合法、排程第一格、精確點的框數應為 30、26、22、13、8、6。程式檢查主要計數；檔數、框數、各類事件與其餘欄位也須用原 MULTI1 獨立核對。原始彙總摘要 `e541da2d421c8ec89393aa53e93bc787db5915661c858210fe94f7dd5330db93`，新表多欄位，不要求整檔同雜湊。

**先分三個問題。**

- 原峰已中，母框有第二件但固定第一格看不見的 51 框，分別在已問前少 29、正判前少 4、FIRST 前少 4、合法格前少 9、選格少 5。最後 8 框仍有 2 框未點準。按最深到達階段互斥歸類。逐格另留多重原因，不把每個原因加總成框數。
- 原峰落在正常位置但母框內有異常，另追蹤「補第一件」是否因過度避開原峰而受害。保留母框全空、只有原事件、其他主峰已命中同事件、完全框外等組。任何分組僅供開標後分析。
- 舊格第一與最遠都採同一 73 個框。逐格比較最高、中央、MICRO 同意或回退，另依雙答一致、兩答不同、不確定、MULTIPLE、落在格外分層。只有實際詢問且座標與題目相符的答案能重播。未問過的窗不得視為答錯或拒答。

**追因需再接原收據。** 原型輸出每框有機會的 W60 格、未送標記與各階段相異事件 ID。原機再以檔、W、j、request hash 連回佇列。分未排程、僅粗格已問、無上下文、尾段、缺參考、預算、壞圖、初判不一致、指向參考、中心否決、無 FIRST 額度、FIRST 分歧、無 MICRO 額度、五點格越界或包含主峰、格有真件但坐標錯誤。保留 unknown。若舊排程沒紀錄預算原因，必須用封存的先後順序還原成功才歸因；不能看到沒有收據就歸咎模型。

## H4　U350 舊資料的獨立核對

先對 [local2 交付包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-local2-cpu-c67e8370) 核對 ZIP SHA-256 `aefc71a83d0b13dde6cb6db4af2bc42b1a78c909673813a44b1e6ab44cdd8307`、內部 SHA256SUMS 和 reproduce.sh。在原機既有環境以完整檔集合重播。不得改寫 H1 的 REAL3 指紋來假裝 U350 是同一批。

|項目|應對上|延伸核對|
|---|---|---|
|Bi α=.1 基準|1,902 框，16,308 事件，框碰 3,008，原峰短 265、長 455|逐檔核對 d、平滑、遮罩、母框、P0 與各事件 ID|
|ADD1 vs HEIGHT|各 463 點，短 328/287、長 466/467、正常追加 160/232|算 HEIGHT 獨有長件毛失與共同事件，不能用淨差一件代替|
|同格 EXTRA_MICRO vs EXTRA_SEC_MAX|各 368 點，短 310/287，正常 143/164|逐一去來源，分掉 Stock、YAHOO、TODS 的影響，另與中心、鏡像比較|
|密集事件|13,026 相鄰短對，1,458 有共同母框，舊候選可同框雙中 75|先看兩端可達，再看實際雙中。相鄰可共用中間事件，不加成新增件數|
|CAP240 α=.1|各 498 點，短 418/374|依各自母框與 P0 重算，需共用收據時按完整輸入摘要核對|

補查讀取 `parents.csv.gz`、`transitions.csv.gz`、`extras.csv.gz`、`dense_pairs.csv.gz`、`source.csv`。公開包無法回答的逐格問題由原機補接私有封存。正規化後 roster 的 U279=1 才是保留組，U279 和 REAL3 為子樣本，不另作獨立資料。原始五點格選到的名額受前段 VLM 篩選，應另以 N1 免提問池評估選擇偏差。

## H5　哪個環節值得投入新圖？

同檔同框、同格數、同一點預算做兩輪。歷史舊第一格及所有舊格的配對上限、新固定前 K 框與新全候選池的上限由原型各自輸出。不同池的名額可能不同，禁止直接相減當收益。以下補查需原機實作。

1. **固定母框。** 只用雙方都有合法候選的母框，依序比較舊排程首格、舊最遠格、M2 最高格、主峰旁近格、主峰所在 W60 以外的最高格、粗格內未問的子格。先比一格，再比兩格取一點；各臂取相同數的合法格、相同 13 點視野，缺格時共同回退，另報全體與共同可比較分母。固定 B 是 PAIR1 的第二個合法排程段，與本次新 B 不同。
2. **釋放框名額。** 各檔 K 固定，供比較的候選框數也固定。池大小取各臂可用數的最小值，上限 8，按預封存順序截斷，K 取該數與 4 的最小值。保留 K=0、無餘額檔。各池列最高分盲選、均勻不放回期望、全知上限。再固定同一池只換排序。對照只換前 K 中一個名額的保守方案。
3. **單因子消融。** 取消全檔高分優先、給長框保留一個 W60 子窗、每個主峰區最多一格、候選分數改用已封存 L4 或 W60 與 L4 最小秩，各自單改。改參考、換圖、增加候選都有成本，獨立記帳。舊圖未覆蓋時只報供給與上限。
4. **嚴格上限。** 事件按全檔所有 P0 去重，左側為母框，右側為尚未命中的事件，任一可選位置落在事件內即連邊。每框一點、每事件一分，最大配對截到 K；單點、2–60、全部短、長、全部各自求解，不能相加。另算固定對照長件的上限，用二元變數選合法坐標，每框 ≤1、全檔恰 K，對每個需保住的母框與長件相交邊要求至少一點命中，再最大化全檔相異未中短件。保住 P0 的常數命中預先扣除。記錄求解狀態和最優界，無可行解不得記作零。小例逐一枚舉驗證。
5. **反證結論。** 若同額且保護長件後上限仍無短件空間，該候選池停用。若上限變好、免問法已接近上限，下一步投資候選生成。若上限變好但盲選仍重複，才有理由擴大 V2。U350 只做診斷，不用其標記篩選新送題的檔案。

[metrics.py](code/metrics.py) 另提供上述逐母框保護條件的直接解 `protected_short`。在母框不交疊、每框最多一個追加點、任意合法位置可選、沒有其他聯立限制時，參考組逐框長件若未由該框 P0 命中，就必須占用那一框的一個位置。若無對應位置則不可行。扣掉這些必占名額後，剩餘框對未中短件做最大配對，再由其他可用框補足 K，輸出一組可行座標作見證。這組座標含真值，只能留在評分機。原機以小例窮舉或獨立整數規劃核對；若加入每框兩點、跨框距離限制或只要求全檔保長，須另外求解。
