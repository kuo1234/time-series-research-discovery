# 驗收、表格及原機重播

## 公開驗收

Python 3.12.3、NumPy 1.26.4。從放有兩份下載資產的目錄執行：

```bash
sha256sum -c rel4_position_next_cpu_v1.zip.sha256
unzip -tq rel4_position_next_cpu_v1.zip
unzip -q rel4_position_next_cpu_v1.zip
cd rel4_position_next_cpu_v1
sha256sum -c SHA256SUMS
python3 -IB verify_public.py ../rel4_position_next_cpu_v1.zip
```

驗收器不連網。可省略外部 ZIP 路徑，只核對解壓檔。逐位元比對 `source.csv` 重建的各表，核對時間、封存碼、付款與機會條件。私有逐檔最佳解、真值與影像不在公開包；公開驗收可到匿名來源層級。`verify.log` 是加進日誌本身之前的試封驗收，正式內部清單多含該日誌一項。

## 欄位

- `source.csv` 的鍵為面板、匿名來源、表、臂、統計量，`n` 是該面板來源檔數。完整來源網格補零，不能將不同面板相加。各表使用共用欄位，某臂未定義的欄位以零占位；條件比率遇零分母用 `NA`。`fixed` 的作者分和 VUS 是檔級總和，平均需除以檔數。
- `flanks`：`A3` 為兩換入點相隔三格，`width4` 為 A4 多出的四格案例。`x` 是夾在中間的原點，`q` 是另一個被換出的原點；`x1_q0` 表示前者命中、後者正常。`/lost` 再限 x 為被移走的新單點。`normal/mixed/same/distinct` 為兩換入點都正常、恰一命中、同一事件、兩件不同事件。子列與總列重疊。
- `dense`：相對 V，`saved` 救回 O 命中，`forgone` 放棄 V 新增。相對 O，`still_lost` 為毛失，`retained` 為留下的 V 新增；`paid` 含已覆蓋件。`pair` 限兩換入點各中不同真件，依標點距離分桶。`matched` 列舉同量子集的逐檔期望，`sample` 為種子抽一次。`donor` 的 `blocked` 表示距原位兩格內有 V 點，`exclusive` 依連鎖、排擠其他件、只排擠重複、正常分組；另列可重疊計數。分數單位為百萬分之一。`whole_window` 逐窗保護所有原命中，限 O/V 枚舉最少回退數，另在父版 V 窗外原點禁區內求最小分損。
- `capacity`：`O/` 保全部 O 實付與逐窗長件邊，`OV/` 另保 V；均限每檔正常與重複不超過 O。`base` 僅計該列可行檔；`gain` 相對此基準。`remaining` 與 `remaining_files` 只適用 O，為距全窗的上限差和有差檔數。`near` 限同窗 O 鄰域加 U，`global_near` 用全檔最近 O。`no_far` 只刪 U 外遠單點，`only_far` 在全檔近鄰加 U 外只開放遠單點。`one_out` 每窗至多一個 U 外點，`one_edit` 每窗至多換一枚。`O_`、`U_` 分別將提案加進對應位置池。`out_` 系列先結算 U 內命中，再按時間分類 U 外點。
- `far`：新目標每次獨立固定主目標重解，另用順序動態規劃驗證 `26S±Z`、`26S±F`、`26F+S`，每檔 25 點保證主目標優先。子集為空時沿用已驗全窗最佳解；強制入選與排除另解。`parent` 讀上次原見證，不以新解取代。`conflicts` 的 `free/safe` 為無／有兩項成本，`proposed` 限 V 前二指出。`relax_` 依序為解除換入數、窗額、逐窗長件邊、成本，1 表解除；總額與原實付事件始終保留。`unresolved` 計四項都鬆仍無解，`verification` 另核最小衝突。`witness_checks` 區分不同問題、實際整數規劃呼叫、動態規劃、固定次目標和無解數。每檔狀態、界、見證留原機。
- `supply`、`empty`、`normalized`：尾碼 `1` 首選、`second` 僅次選、`2` 兩者；`gap` 是兩提案距離。`valid` 是能單獨放入某個合法配置的提案數，`together` 是可共存窗數。`empty/covered/fresh` 分別為正常窗、只有已覆蓋件、含新件。`overlap` 比較各臂與 V 提出的 U 外單點；`verification` 的 `all_Z/all_F` 是全部七臂去重聯集。
- `paid`、`guards`：`single/short2/long` 分別為長度 1、2–60、至少 61。新件先扣除與母框或首窗相交的整件，`repeat` 為付點數減正常與相異新件。`miss1/2` 為可見新單點距最近標點的一格／兩格漏件。`guards` 含全部實付、D0 聯集、逐窗長件配對及完整密集群。`unsafe` 指任一毛失或成本增加的檔數。`O_` 和 `U_` 使用 V 總分；`far_` 和 `any_` 使用遠點及允許近移的單換。`expect_` 是固定實際交換窗後從相同候選池選擇合法組合的精確期望，先按等價結果分組加權，再直接窮舉驗算。
- `adoption` 分開提案、合法提案、回退前嘗試及實付。`donor` 固定實換窗和換入點，`reselect` 固定實換窗，允許從同池重挑提案。`unprotected` 只求最大單點，仍保幾何與 61 點區間；其他真值解另保 O、逐窗長件及兩項成本。`fallback` 在無解檔退 O。`safety` 逐臂列與原組、同額 V 及資源對手差距，自比差為零；只作門檻檢視。
- `paired`、`stress`：Full822 的 23 來源成對有放回重抽 10,000 次，按檔與來源等權分列，線性百分位 95% 區間。成本沿原方向相減。逐一去來源，另去最大正貢獻、前三正貢獻及 S17–S19。`gate` 僅 `primary=1` 的三列作決策。`cost` 記主要成功階段各自 CPU 與牆鐘秒數，未含準備、單元測試、匯入衝突的失敗嘗試、傳輸及發布。

## 私有重播順序

使用獨立目錄與既有父版環境，依 `manifest.json` 固定版本，SciPy 1.16.3。`POS` 指唯讀父版工作目錄，繼承其輸入環境與收據。將本輪程式與文件置於新工作根，`plan` 放複審版 `controls.py`、`test_controls.py`、`NEXT.md`。GPU 停用，數值庫各用單執行緒，由 nice 19 與閒置 I/O 啟動。計時用 GNU time 各階段存為 `private/階段名.time`。下列為順序示例：

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export PYTHONPATH=$PWD:$PWD/plan:$POS:$PYTHONPATH
export OUT=rel4_position_next_cpu_v1
mkdir -p private/{blind,capacity,score} "$OUT/code"
"$OFFLINE" -IB plan/test_controls.py -v
"$PY" -B test_next.py
F=$("$PY" -B blind_next.py freeze)
"$PY" -B blind_next.py predict "$F"
B=$(sha256sum private/blind.json | cut -d' ' -f1)
"$PY" -B blind_next.py check "$F" "$B"
# 公告後核對時間及兩個摘要，讀入該公告的 JSON
export OPEN_NEXT=$("$PY" -B open_next.py "$B" < "$POST")
"$PY" -B open_next.py
export REG_NEXT=$(sha256sum private/regression.json | cut -d' ' -f1)
seq 0 1 | xargs -P2 -I% "$PY" -B far_next.py % 2
seq 0 1 | xargs -P2 -I% "$PY" -B score_next.py % 2
"$PY" -B audit_next.py
cp verify_public.py "$OUT/"
"$OFFLINE" -IB "$OUT/verify_public.py" --export
"$PY" -B package_next.py "$COMMIT"
```

本輪開標後發現父環境另有同名 `controls` 模組。新程式保留封存函式參照，載入父環境時隔離名稱，未變更盲算、父檔或公告。第一次統計匯出後補充比率和採納檢查，在獨立目錄重建，先前表格逐位元相同。正式封裝固定本輪 `analysis.json`，重跑須另存新收據與計時，不可覆蓋本輪封存。按相對路徑排序產生 `SHA256SUMS`，排除清單自身；根目錄整體採 ZIP 去除額外屬性，外附 SHA-256。
