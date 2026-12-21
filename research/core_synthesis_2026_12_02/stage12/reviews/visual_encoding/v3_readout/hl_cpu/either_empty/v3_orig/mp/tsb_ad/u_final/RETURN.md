# 回傳清單　偵測與定位上限合成一包

[總計畫](README.md) · [原機工作單](RUN.md) · [CPU 補查](CEILING.md)

**原機完成後請打包 `tsb_u_detector_v1.zip` 與 `tsb_u_detector_v1.zip.sha256`，上傳到本 repo 的新 pre-release，在 PR #123 貼下載連結與摘要。** 本輪不建立 VLM 結果包，不向 TSB-AD 上游投稿。未通過照樣交，不能只上傳較好的結果。

## 1　公開 ZIP 中應有哪些檔案

CSV 用 UTF-8、含標頭。分數保留原始 0–1，差值用 `_pp` 百分點，計數為整數。空值要有原因。檔名可沿用既有流程，在 README 提供對應表即可。`scope` 固定 `U350,U279`，全體合計或宏平均的 `dataset` 寫 `ALL`。逐資料集另列。模型鍵為 `method,seed,direction`，α 使用固定字串。所有主表含兩個範圍。

|檔案|必要內容|
|---|---|
|`README.md`、`protocol.json`、`freeze.json`|總結、是否事前鎖定、實際命令與版本、開標與封存時間、附加臂、p7、呼叫上限、偏離事項。使用本目錄的 protocol|
|`checks.json`、`errors.csv`|程式與模型摘要、依賴、硬體、名冊／輸入／預測／候選／真值整檔摘要、權重與快取核對、測例、重播差異、跨機一致性、空或重複鍵、非有限、尾端差異、例外與修正。無錯誤也留表頭|
|`roster.csv`、`overlap.csv`|U 官方順序、匿名鍵、資料集、是否重疊、T、dropna 筆數、w、狀態。重疊表列 71 個 U 鍵及整條／子段分類與核對規則。PAPER11 對應名稱、私有座標對照留原機|
|`receipts.csv`|每 key 與模型鍵的輸入、H、各檔 mask、區間與峰、候選資料摘要或摘要索引，封存版本、快取來源。可用分檔收據的總摘要加逐鍵驗證狀態，保留原機明細|
|`official/Uni_<method>_<seed>_<direction>.csv`|每個連續臂、方向一份官方 350 列、Time 與九項。保留原名版在原機，公開版可用匿名鍵替換 file，附順序規則及原檔摘要。V2 不建假排名表|
|`metrics.csv`|主鍵 `scope,dataset,method,seed,direction,mode,alpha,metric,weight`，列值、總檔數、雙類數、有效數、缺值與錯誤數。涵蓋官方九項、三檔實際警報八項、作者固定與 F1-max、一對一與各組選檔|
|`time.csv`|各方法、環境、共享編碼、CPU 推論、計分、實際耗時與快取旗標，避免重複計入共享成本|
|`risk.csv`|每群及 ALL、模型鍵、三檔。TP、相異命中、重複 TP、FP、FN、一對一 TP、總事件、警報、誤標正常點／正常點、空警報、全漏、純正常條數與觸發|
|`events.csv`|同上另分 one、two60、long、short，列母數、覆蓋、峰標中，各自對同向同檔 N0 的皆中／新得／失去／皆未中，舊峰失去拆為未覆蓋與仍覆蓋。公開表只交彙總|
|`paired.csv`、`drop_one.csv`|各對照方向、種子、共同分母、尺度、配對差、上下界、有效抽數、勝平負、最差群、刪群最低差、逐一刪除的來源和差、是否可稱穩定|
|`ceiling.csv`、`short_room.csv`|原機 [ceiling.py](ceiling.py) 的兩份表。未改動輸出，含預算、分寬、可達上限、各對照、逐件標中得失及長事件保護警告所需欄位|
|`decision.csv`、`decision.json`|下節四列判斷、總決定、限制、未執行項目和兩表各自的長事件衝突警告|
|`code/`、`SHA256SUMS`|實際 U 轉接、彙總、定位及打包程式，既有公開依賴可記 commit 與路徑。刪除機器識別與私人路徑並保留原始程式摘要。校驗檔涵蓋全部其餘成員|

**只留原機。** 原始序列、清理前後索引、真值與逐事件資料、逐點 H／d／p、token、模型權重、三檔逐段警報和候選、`selection.json`、`truth.jsonl`、原圖、私人對照、主機名稱與憑證。保留這些原機檔案到本次核對完成，若進入下一階段，須用同一份預測與選取清單。若某逐檔結果不可公開，改交其摘要、欄位、鍵完整性和聚合表，標明原機保留。

## 2　判斷表

`decision.csv` 建議用下列標頭。每個範圍各寫 D、C 一列，非該列欄位留空。兩份表的 D 都取 Bi，覆蓋固定 0.1。C 的原值直接接 `short_room.csv`，不要按顯示精度重判。

~~~csv
scope,gate,vus_n0,vus_n2,one_n,one_c_n0,one_c_n2,two60_n,two60_c_n0,two60_c_n2,N,K_any,K_pool,K_cand,P_best,ties,gap,needed,gap_pp,K_long_guard_bound,long_conflict,status,reason
~~~

- `decision.json` 必含 `complete,exposure,D_U350,D_U279,C_U350,C_U279,decision,warnings,vlm_calls,vlm_status`。判準見[總決定表](README.md)。兩份 C 通過不能替代 D。本輪 `vlm_calls=0`、`vlm_status=NOT_RUN`。
- `K_long_guard_bound` 扣除長事件保護後若無法達到將來的採用要求，列 `LONG_CONFLICT` 與實際差距。保留原門檻結果並明列不建議執行。其他風險包括七十一條重疊主導、單一資料集主導、誤報方向不一、已曝光、p7 未測。清楚區分有數值的失敗、未執行、缺證據與程式錯誤。

## 3　只從公開 staging 打包

沿用[原機工作單](RUN.md)的環境變數。以下的 `P11_WORK` 是已解出釘選驅動的目錄。若原機使用等價的打包器，也需逐一核對 ZIP 內外摘要與隱私。先產生並逐檔檢閱公開表，不把整個 `U_WORK` 打進去。

~~~bash
set -euo pipefail
NAME=tsb_u_detector_v1
PUB="$U_WORK/public/$NAME"
OUT="$U_WORK/out"
NF_DRIVER="$P11_WORK/nf/$MP/neural_fusion/driver"
mkdir -p "$PUB/code" "$OUT"
cp "$PLAN/protocol.json" "$PUB/"
cp "$PLAN/ceiling.py" "$PLAN/test_ceiling.py" "$PUB/code/"
cp "$U_WORK/room/ceiling.csv" "$U_WORK/room/short_room.csv" "$PUB/"
# 由 U runner 匯出上表其餘公開檔至 PUB，附實際程式，再檢閱內容
test -s "$PUB/decision.json"
test -s "$PUB/README.md"
test -s "$PUB/checks.json"
test -z "$(find "$PUB" -type l -print -quit)"
find "$PUB" -type f -print
test ! -e "$OUT/$NAME.zip"
test ! -e "$OUT/$NAME.zip.sha256"
"$PY" -B "$NF_DRIVER/nf_export.py" scan "$PUB"
"$PY" -B "$NF_DRIVER/nf_export.py" pack "$NAME" "$PUB" "$OUT"
(cd "$OUT" && sha256sum -c "$NAME.zip.sha256" && unzip -tq "$NAME.zip")
"$PY" -B "$NF_DRIVER/nf_export.py" verify "$OUT/$NAME.zip"
~~~

若技術缺件導致無法生成兩張 CPU 表，略過對應複製命令，回傳 `INCOMPLETE` 及缺件清單，勿以空的成功表替代。上傳後以 GitHub asset digest 或重新下載核對 SHA-256 與 bytes。改版另用新檔名、版本與摘要。

### PR #123 回報格式

~~~text
TSB-AD-U 最後一輪與 CPU 定位上限
總決定 ……　事前／事後 ……　警告 ……
U350　N0／N2 Bi VUS-PR ……　作者 F1-max ……　FP／FN／誤標正常點 ……
U279　同上 ……
D　兩表單點與 2–60 點覆蓋分子／分母、N2 相對 N0 的逐件新得／失去 ……
C　各自 N、C、K_any、K_pool、K_cand、P_best 及方法、差幾件、差幾個百分點 ……
長事件保護上限 ……　預計可送段數 ……　是否有 p7 ……　本次未呼叫 VLM
穩定性、例外、尚缺項目 ……
ZIP 連結 ……　bytes ……　SHA-256 ……　校驗檔連結 ……
~~~
