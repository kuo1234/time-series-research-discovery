# tri-v2 偵測、評分及舊批 CPU 補查

依 `75571b782863501b2086c51d63b6a76417d7c054` 的 METHOD、EVALUATION、RUN、RETURN
和 protocol.json 實作。舊批均為 **DEV / exposed**。這份實作不執行正式登記或發布。

## 入口與目錄

從 `tri_v2/driver` 執行。`PY` 為原機釘選環境的 Python，`DEV` 為全新工作目錄，
`TRI_ARCHIVE` 是含 `S12_TRI_V1` 和 `S12_AD_V12` 的舊資料根目錄。保留舊 ZIP、
展開後的 work、上輪私有表及程式樹。`AD_EVALUATOR` 指向釘選的作者函式，
`AD_PAPER11`、`AD_EXT6` 分別是首輪原分表與外部原始紀錄的目錄。預設值同前版。

```sh
umask 077
export CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -B -m unittest discover -p 'test_w2*.py' -v
"$PY" -B audit.py "$DEV/audit" --workers 7
"$PY" -B calibrate.py "$DEV/calibration.csv" --workers 7
```

`audit.py` 排他建立輸出，先用獨立 CPU 程序 `regress_old.py` 載入舊版，依序核對
3 個結果包、7 個點分包、各檔及各陣列、舊預測與評估表，再跑新版和逐條比較。
`audit/public` 供 `export.py --cpu`；傳 `--calibration` 指定由負責凍結者建立的檔案。
`audit/private` 含真實明細、完整群組表和排除清單，**不可打包**。CPU 補查不編碼圖像。
校準只開啟 S4–S6 的正常 NPZ，每格清單摘要為排序後的
`[批名,key,輸入 SHA,NPZ SHA]` 清單之緊湊 JSON 的 SHA-256。無警報留在分母，
缺格不借用相鄰格。`calibrate.PATH` 是正式預設位置；開發時一律明示其他輸出。

```sh
"$PY" -B evaluate.py "$ROOT" "$BATCH" "$ALL_PASS_SHA" --workers 6
"$PY" -B stats.py "$ROOT"
```

每批各開新程序。`gate.check` 先驗完整登記集合、收據和公告摘要，再核本批，
排他建立 `reveal/<批>.json` 後才呼叫 `cohorts.truth`。評分由已驗 NPZ 重播同一
偵測器，核對 seal 設定及各條段數，只寫 `tables/`、`checks.json` 和開標紀錄。
新 S 預設讀 `ROOT/calibration.csv`，亦可 `--calibration PATH`，須與封存摘要相同。
全部評完再跑 stats，預設新建 `ROOT/summary`，可用第二位置引數指定新目錄。
SMOKE2 使用單獨根目錄。測例中的 stub 僅供人工點分，不供正式開標。

## 表格與解讀

- `detect.predict(points,T,calibration)` 回傳依 `PRED_FILES` 命名的六張列字典表，
  欄序為 `COLUMNS`；`SETTINGS` 是 `(method,direction,alpha)`，22 法 × 2 × 3
  加 `QUIET95_ORIG/X/FULL` 各兩向 0.1。校準物件索引 `(T,母法,方向)`。
  `unavailable` 的設定不參與評分。只在舊 CLOSE 以私有入口加 `MIDPOINT`。
- 同條、方向、檔位內，相同區間和合格提案 ID 清單共用 `pool_id`。候選和切谷表
  的 `method` 記第一個建池的方法，其他方法從決策或警報連回。`mask_id` 只表示
  同遮罩，各定位器輸出分列。`NA` 表不適用，`-` 表空清單，`inf` 表無主段。
  `UNION` 取三臂遮罩聯集的連通段及各段最早 U 峰。A_MAIN 改用 A 母段及其刪段名額。
  弱候選在候選表列 E、strong 和排名；切谷表只列實際進入相鄰對檢查的嘗試。
- `events` 每事件、方向、檔位一列，方法作欄後綴。`related` 是該方法的時間順序段號，
  `points` 和 `U_points` 分別是正式峰及 U 峰落在事件內的座標。`segments` 為
  `起:迄:峰` 分號串列。位元格以左端為最高位，讀 summary 請把 `bits` 當字串。
  `same` 指至少一個原命中座標仍命中；`changed` 指仍標中但已無共同座標。
  X 漏標分類中的候選和排序以後續 ADD 遮罩為條件，因果比較用 NO_A / NO_Y 消融。
- 數個補段碰同件時，依時間順序只把首次新增的覆蓋／標中計一次。正常點八格、
  FP 段交疊和逐件得失各有不同分母。區間兩側時間有序且內部互斥，重配取最早可用邊；
  候選過濾後仍無交叉。每一寬度重新建子圖，候選成本只列在 `all`，不可累加寬度上限。
  A1 寬度反例專用舊 A+D111、LGM_0 重建，舊無效容量僅留作對照。
- 有效分離逐對相鄰事件計數；`cut_truth.separated_pairs` 可重複出現同一對，
  不可加總各切點的旗標。CLOSE 每個間隔和近距離組補回一次正常側；投影分母為
  事件機會，風險分母為條數。`split_quality.partition=block` 依背景、向量、重複號與
  間隔辨識區塊。強度與首件符號依 r 解讀。Q 的 `platform_v` 為配方中的 v。
- S 每個種子、背景、T 依序各抽一個 `10000 × 對數` 索引矩陣。跨方法共用，
  合併先加計數再重選最高檔；`*_at_author_max` 取平手中的第一檔。
  `contrasts` 的原分為比例，差與區間為百分點；`stage_cost` 同檔差保持原單位。
  `numeric_status` 保留已知 FAIL，`eligible_independent` 和 `claim_status` 分列。
  無獲准 R 的跨域結論為 `INSUFFICIENT`。CLOSE 的獨有格為空時單項仍列不足，
  聯合推薦只要求非空格未失。壓力表只作描述。
- 真實資料的確切 T、逐件與細部寬度、少於五條的來源分項、可能倒推出該來源的
  分群向量及 P11 排除後分來源結果留私有。公開等權平均和區間仍包含完整來源集合。
  少於五條的來源採互補抑制（`stats.suppressed`）：若隱藏者合計仍少於五條，再由小到大
  隱藏可見來源，使「總計減可見分項」至少涵蓋五條。DEV 核對：EXT6 由隱藏 3 群 3 條改為
  4 群 9 條，P11 無小群，非 R 表逐列不變。
  `resources` 的評分 CPU 含子程序，`peak_process_KiB` 為迄該批的單程序最高 RSS；
  多程序記憶體用量不能用這個值相加推算。測試逐位元比較排除含執行時間和 seal
  摘要的 `resources`、`coverage`，保留六份預測、各評分表和其他摘要表。
