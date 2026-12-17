# S12-PREFIX｜線上前綴代價後續探索計畫

日期：2026-12-17；在任何新 GPU 執行或新帶標籤指標之前寫定。這是探索計畫，不修改任何 `PREREG_*`，也不改 Part V 離線主比較。

## 1. 證據與問題

`REPORT.md` 的共同名單為 489 條／166 組；該結果是回溯評分，尚不是逐窗按實際可發布時間輸出的線上驗證。主要結果：

- 前綴相對全段的主效應：N（正規化）−0.1587、C（PCW）−0.0679、R（參考庫）+0.0087 VUS-PR；C×R 交互作用 +0.2868。不得把三個平均主效應相加，或把 R 的平均接近零解讀成 R 不重要。
- F1（每窗各自 detrend＋min-max，C/R 使用前綴）相對 ppp 為 +0.1134；dev +0.0946、validation +0.1322，符合原先「整體至少 +0.10 且兩半同向」門檻。它仍比離線 fff 低 0.0936。F1+L、L、F2、F2-PREF 均未達門檻。
- 70 條因最早查詢時合法前綴參考不足 3 個而未進共同名單。冷啟動覆蓋與實際告警延遲仍是未解問題。

**問題**：F1 的優勢在只用當下已取得的查詢窗、前綴建立的 PCW／參考庫及前綴校準時，是否仍能形成可發布的告警？若分別改變 C 與 R 的前綴資料來源，是否能解釋或利用已觀察到的 C×R 交互作用，而不借用測試段資訊？

## 2. 資料與界線

- 新探索的帶標籤分析只用 `S12_FUSE/L/series.csv` 去重後 `E == 1` 的 109 條、9 個來源組，以及合成 fixture。按來源組留一組交叉擬合；列出每折樣本數，不把同源序列當獨立組。
- 選樣索引 `S12_FUSE/L/series.csv` SHA-256：`d9a89ae686390b92609c0146dd11989e7ace57e0effa8a22be7f73eddc4091af`。該 CSV 每條序列重複列出多個系統；先按 `id` 去重並斷言其 `E` 與 `group` 唯一一致，再固定 109 個 E==1 ID／9 組。
- `E == 0` 不讀取標籤、不計算新帶標籤指標。若要驗證線上告警，須另在 `S12_FUSE/V/ONLINE_ADDENDUM.md` 先凍結條款、提交並確認後，才可依 Part V 規則使用 E==0。EDB、CONFIRM、封存資料維持不碰。
- 建置、選擇及校準每個臂只可使用目標序列的 `[0, train_end)`，或事先定義的其他來源序列前綴；一律不讀測試段標籤。資料與模型版本、序列 ID／來源組、切點及 SHA-256 寫入 manifest。
- E==1 已曝光且只作機制探索；不得把本計畫的勝出視為獨立確認，也不得改寫 Part V 的固定離線主要比較。

## 3. 固定線上時間語意

- 共用 W=240、S=60 的視窗起點與候選定義；查詢窗必須完整可得。視窗起點為 `s` 時，分數最早只能在 `s+239` 發布。不得把分數回填到窗起點或窗內較早時間。
- F1 的每窗正規化可使用該完整查詢窗，因為該分數只在窗結束時發布；禁止使用其後的值。PCW、參考窗、校準分布均在 `train_end` 凍結，後續不以未標記測試流偷偷更新。
- 主要告警線採每臂各自只由前綴估計的校準量與固定門檻，測試期間不重估門檻、不用標籤挑告警。報告事件召回、正常告警數／段數、延遲、無法評分比例及冷啟動時間。
- 另列每序列測試段 top-1% 等額度結果，僅作與既有 PREFIX 表格的回溯診斷；明確標為非部署政策，不以此單獨選臂。

## 4. 臂與交互作用設計

先固定 N=F1，避免重新搜尋已由 PREFIX 結果支持的 N 修正。以同一批 W240/S60 token、同一批查詢窗、相同合法性規則，做 C×R 的 2×2 因子：

| 因子 | self-prefix | cross-source-prefix |
|---|---|---|
| **C：PCW 擬合資料** | 目標序列自身前綴窗 | 其他來源組前綴窗估計的 PCW |
| **R：參考庫** | 目標序列自身前綴窗 | 其他來源組前綴窗 |

四格均保留，不預設交互作用方向；主要估計 F1 條件下的 C、R 主效應及 C×R 差中差。cross-source donor 以 leave-one-source-group-out 建立，整個目標來源組都不得進 donor pool；只使用 donor 的前綴，且不讀 donor 標籤。這是一個「已有其他來源的無標記前綴檔案庫」情境，不宣稱是冷啟動免費可得的資料。

為隔離資料量與來源效應，各格在前綴視窗數預算 **K=3、16、64、256、1,500 上限**下比較；全量格為每目標 `min(自身合法前綴窗數, 1,500)`，不再把「all」誤寫成所有交叉來源格皆可行。每格的 C 與 R 使用同一 K；cross-source C/R 共用同一 donor selection manifest。self-prefix 不足 K 或 cross-source donor 配額不可行時，標該格 unavailable，不縮 K、不改用測試資料、不靜默換來源。PCW 收縮、kNN/x30、tie-break、距離排除、校準公式均沿用現有程式並在執行設定檔鎖定。另報不設 K=1,500 上限的完整可用 self-prefix 格作描述，不與預算配平格混為一談。

ppp（前綴 N/C/R）是既有因果基線；F1＋self-prefix C/R 是既有候選。離線 fff 只保留作報告背景，不進線上選臂，也不是線上缺分時的回退。常數窗、空參考、PCW 不可估、合法參考少於 3 或任一分數缺值皆標記 unavailable／not scoreable，報覆蓋分母與冷啟動；不得填零、用未來資料補參考，或回退至全段 B0。只有事前凍結且已可得的前綴分支能作獨立 cell 評估，不作靜默 fallback。

## 5. 先做的檢查、成本與停止條件

1. CPU 單測：窗結束時間映射、`start+W<=train_end` 的參考遮罩、donor 來源組排除、每格 K 數相等、無未來資料依賴、常數／空前綴、不可用及回退。對既有 F1/ppp 在相同輸入做固定批次 parity。
2. **主機分工**：線上 PREFIX 探索／成本試跑以 lab A6000 為目標機，與既有 PREFIX 同機以保持比較一致；啟動時只取得本工作 `resource.lock` 防止重複執行，不等待 GPU 程序清空或 RAM 門檻。共用機上的其他工作不予干預；此設定不適用於 Part V。
3. 無標籤成本試跑：依自身 `resource.lock` 直接啟動，不等待 lab 上其他 GPU 程序或 RAM 空閒；單一程序、GPU memory fraction ≤0.25。先量 N/F1 編碼、C 擬合、R 建庫、查詢讀出、校準與端到端每千點秒數、峰值 GPU／主機記憶體。記錄實際成本，不縮窗、不刪長序列後外推。
4. CPU 單測及無標籤成本檢查皆通過後，才在 E==1／fixture 執行凍結設定。主要報告逐來源組呈現效應、得失、覆蓋與延遲；9 組只作探索描述，不做確認性宣稱。不得依 E==1 結果追加或刪除臂。
5. 若要進 E==0 線上驗證，須先另交 `S12_FUSE/V/ONLINE_ADDENDUM.md`，寫明單一主要臂、線上分數發布時間、校準與告警門檻、冷啟動／回退、指標及重建方法；在提交前不讀 E==0 標籤、不計新指標。

Part V 離線全量固定在 kuo 執行：`PREREG_S12_FUSE_V.md` §2 要求新編碼 L12 逐點重現 Stage 7 release FIX240；既有 PREFIX 核對顯示 lab A6000 與 kuo 跨硬體有 110/489 條超過 1e−9（最大差約 1e−4），故不得把 Part V 全量搬到 lab。Part V 的候選方法／資源條款仍以其預登記為準。

## 6. 重現交付

新工作放在 `S12_PREFIX/online/`，保留本報告與既有產物不覆寫。至少交付 `ARMS.md`、凍結的 `config.json`、CPU 測試、執行／重建腳本、輸入與 donor manifest、逐序列可發布分數／告警與 latency、資源計時、SHA-256 及 `REPORT.md`。重建後核對同一個設定與輸入得到相同分數、告警起點／發布時間及成本表。

本文件在事前凍結時尚未啟動新 GPU 作業或產生新指標。後續執行狀態見
[`OVERNIGHT_REPORT_20261217.md`](../OVERNIGHT_REPORT_20261217.md)：已完成單一最長 E1
序列的 K=16 無標籤成本 preflight；正式 109 條五 K 分析與 synthetic 評分尚未啟動，
也未讀取 E0 標籤或產生新的帶標籤指標。

## 7. Review 4 執行前修訂（2026-12-17；只限後續 E1／synthetic）

本節在 K=16 單序列無標籤 preflight 後、任何後續 GPU 執行前補入；不改既有 `PREREG_*` 或 Part V。資源不足時只縮小探索範圍並明列不可行格，不以回退或改來源補值。

### Donor 可行性、配額與抽樣

固定 E1 cohort SHA `814c21a00f2e4629532e3645ca527ee09e9bd34c6428a441f83ddacd6cd4e047`；最長目標 `UCR2021::186_UCR_Anomaly_resperation1_100000_110260_110412`，來源組 `G6d6389bc3b33`。以每組中單一 donor series 可供應的最大完整 `[0, train_end)` W240/S60 視窗數計，排除目標來源組後八組容量為：

| donor 組 | G01575ecc7273 | G224b0aa2bc68 | G53177fc76136 | G5fbce1e339da | G79bab158ebeb | G7f61bb3c10e6 | G8453500139c8 | Gc69199e74fe7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 可用窗數 | 5 | 352 | 5 | 580 | 55 | 63 | 5 | 80 |

配額函式找**最多個可行 donor 組的均衡子集**；在該子集中每組拿 `floor(K/G)`，餘額依排序後可供應額外一窗的組別字典序分配。固定容量與目前規則產生：

| K | 配額 | 狀態 |
|---:|---|---|
| 3 | G01575ecc7273=1、G224b0aa2bc68=1、G53177fc76136=1 | 3/8 組；餘額外資料需求由三個字典序最前且容量足夠的組供應 |
| 16 | 八組各 2 | 可行 |
| 64 | G224b0aa2bc68=13、G5fbce1e339da=13、G79bab158ebeb=13、G7f61bb3c10e6=13、Gc69199e74fe7=12 | 5/8 組；其餘三組容量不足 12 |
| 256 | G224b0aa2bc68=52、G5fbce1e339da=51、G79bab158ebeb=51、G7f61bb3c10e6=51、Gc69199e74fe7=51 | 5/8 組；其餘三組容量不足 51 |
| 1,500 | 無可行均衡配置 | cross-source C/R unavailable；self-prefix 格仍可獨立評估 |

每個 donor 組只選一條字典序最前、且前綴窗足夠的序列；同組沒有可行序列即整個 cross cell unavailable。窗在該序列合法前綴索引上以固定 RNG seed `20271217` 均勻抽樣、**不放回**；self bank 同 seed、不放回。不同 K 以固定 seed、固定排序各自生成，並將實際 donor ID／window starts 寫入 manifest；重疊的時間窗仍視為不同起點，不宣稱是獨立樣本。每個目標來源組完全排除於 donor pool。上述 K=3/16/64/256 配額是最長目標的容量報告，不預設其他 target 有相同 donor availability；逐目標重新從凍結 metadata 算表。

### 因果 fallback、發布、拼接與 NMS

- 主要政策只發布 window-level F1 分數及固定前綴 p99 門檻；window 起點 `s` 的分數最早於 `s+239` 可用。校準只用合法前綴 query 的有限分數，測試流不更新。冷啟動不足 3 個合法參考、PCW／校準不可估、空值或非有限值均標為不可計分，不能補零、挪用未來窗或切到全段 B0/fff。
- 主分析不把 window 分數拼成 point score，也不使用全測試段 top-K/NMS 發報。連續超門檻 window 可按其**實際 release timestamps**歸為同一告警段；不回填到窗起點或異常開始時間。告警延遲從事件起點算到第一個已發布的告警時間；門檻後的第一個正常窗才能確認該段已結束。
- 若另作 point-stitch 敏感度，點 `t` 的拼接分數只能在所有參與平均的窗均已發布後輸出，ready time 為這些窗 `s+239` 的最大值；後續窗不得回寫先前時刻。
- NMS120 只作既有回溯同額度比較，不是主要線上政策。若報告任何線上 NMS 變體，start-distance 嚴格 `<120` 且 stride=60 時，候選 `s` 必須等到未來競爭窗 `s+60` 在 `s+299` 發布後才定案；分開記錄 score availability `s+239` 與 suppression decision time，不將延遲隱去。
- 未來資料替換測試在固定 `as_of=t` 後任意改寫 `x[t+1:]`，要求所有 `release_time<=t` 的窗口輸入／分數、已凍結前綴 calibration、donor/reference bank 不變。CPU 測試先覆蓋實際 `cells.window_normalize` 的 window slicing 與 NMS release clock；它是因果合約，不冒稱 GPU end-to-end benchmark。

### 執行順序修訂

再跑任何 GPU 前，先通過 donor 配額、未來資料替換、window release／NMS decision 時刻、單窗／整批 parity 測試。成本試跑與全量均只用本工作 `resource.lock` 防止同一輸出重複執行，不等待 GPU process list、可用 GPU 記憶體或 `MemAvailable`；共用機上的其他工作不予干預。於最長 E1 目標先以 self-only `K=1,500` 測最大自有前綴成本，並以最大可行 cross-source `K=256` 測 donor-bank 成本；完整記錄 RAM/GPU 峰值、時間、選樣及 SHA。兩個 cost gate 都驗收後啟動 109 條 E1＋synthetic 全量；若試跑本身失敗，保留 exit status／log 與部分產物再判定，不靜默縮 K 或改來源。E0 標籤仍封存。

**K=16 舊 pilot 的解讀更正（Review 4 後續程式稽核）**：其 `Cself/Rcross` reference IDs 誤指到 self bank，該臂 score SHA 與 `Cself/Rself` 相同；舊報告只保留 encoder／self-fit 的成本參考，不作 C×R factorial、R-cross 或 donor-readout 證據。後續 K=256 gate 使用修正後的獨立 self/cross bank 索引。
