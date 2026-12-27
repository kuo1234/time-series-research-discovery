# 原機操作手冊

由原機執行所有 smoke、測例、CPU/GPU、統計、結果驗證與上傳。原型供整合，雲端只做靜態文件、語法和封包核對。先確認現場套件及收據，保留所有失敗紀錄。逐項清單見 [jobs.csv](jobs.csv)。

## 1　先盤點，缺一條不阻塞其他線

|項目|原機必要內容|現成與待補|
|---|---|---|
|版本|Python 3.11+、NumPy、SciPy（含 milp/HiGHS）、pandas，沿用 NIGHT15 環境|計畫 ZIP 含原型與 12 份只讀上游 Python 檔，依 parents.sha256 校驗。保留同層目錄，不覆蓋原工作目錄|
|CPU 盲端共用|night11/manifest.json 及 blind/ 下 396 個匿名 NPZ|[base16.py](base16.py) 與 seal15 核摘要、等長有限 d、w2、c、c2、deep、fine、local、ink、R6、R7 及整數 boxes。只掛載這些，不交付 links、標記、來源、評估 w 或身份|
|R 額外|night14/cpu/sealed.json、pred/ 下相同鍵 NPZ|抽 M2、W2、LOCAL、P1_CORE、P1_TAPER、J_STRONG、J14、CAP240。不須重跑 ViT 或開 VP2 向量庫|
|開標端|原夜間工作樹 night09、night10 及 night10u 至 night15、各 plan、scorecache02、vit_parallel2、vit_parallel4、原生套件、w、labels、d0 與窗收據|從原機 night14 啟動，必須能載入 opening14、score14、alarm13、rank14、rankwork、judge13、cache。公開 ZIP 無法還原整套私有計分環境|
|GPU|原機 torch、OpenCLIP、CUDA、eng.py、frame.npy、權重|只跑 [G16](GPU.md) 新合成。REL1 用 #129 原工作樹及原題收據，沒有相同新檔不做聯集|
|統計與發行|影子預測、原機評分資料夾及獨立公開目錄|提供逐檔評分、配對統計、上限函式及打包器。核帳、補臂、聯集、完整細分表、報告與科學驗證需原機補齊|

[freeze.template.json](freeze.template.json) 釘住兩個輸入摘要。開標 book.json 為 `5f5f11b6b09dc9761b63291a77340d0fb81f0b495bb1dc0bd441abd2a1d89537`。缺檔先核原封存版本；重建輸入另列新摘要與逐欄差異，不繞過 pin。盲端與開標端用同一版 plan 原始碼，避免重複匯入不同副本。GPU 與 CPU 只共享已定版程式，不共享真值或輸出目錄。

## 2　完整性與測例

如用 ZIP，在空白目錄驗外部 sha256 後解壓，從解壓根執行 `sha256sum -c SHA256SUMS`，PLAN 指向解壓的 night16_plan。以下以整合目錄 autofocus_v1 為起點。WORK 為新私有目錄，不與公開包混放。設定只需在父終端執行一次。

```bash
set -euo pipefail
umask 077
export ROOT="$PWD" PLAN="$PWD/night16_plan" WORK="$HOME/night16_private_v1"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir "$WORK"
cd "$PLAN"
(cd .. && sha256sum -c night16_plan/parents.sha256)
python3 -B -m unittest -v test16 > "$WORK/test.log" 2>&1
python3 -B seal16.py rank "$ROOT/night11" "$WORK/smoke_r" --cpu "$ROOT/night14/cpu" --smoke
python3 -B seal16.py outside "$ROOT/night11" "$WORK/smoke_b" --smoke
```

禁止 -O。首四鍵 smoke 只測介面，不能當正式封存。[test16.py](test16.py) 含整帶和邊界、平手、無框、等額、長區間、MILP、欄回投、來源重抽邊例。原機另造錯一位雜湊、重複/漏鍵、左右各缺一點、帶間一點斷裂、全零、無新窗、極近雙點、跨窗間距、連續長件和小池暴力枚舉的反例。先比歷史 smoke 預測，核插槽與相交。錯誤先修再重封，不能看標籤修預測。

## 3　先鎖定，平行跑盲端

複製模板至 WORK，填實作 commit、程式/環境摘要、輸入、主比較、消融、選配及缺件原因，先公告規約。保留該版，不直接編輯 PLAN 內模板。兩個終端各跑一條，或依原機 CPU 配額排程。

```bash
cd "$PLAN"
python3 -B seal16.py rank "$ROOT/night11" "$WORK/rank" --cpu "$ROOT/night14/cpu" | tee "$WORK/rank.log"
python3 -B seal16.py outside "$ROOT/night11" "$WORK/outside" | tee "$WORK/outside.log"
```

[seal16.py](seal16.py) 先出 FREEZE，逐檔核數值、型別、排序與決策，再反檔序重播，最後出 SEALED。反檔序不翻轉時間。B 和 C 一起封存，不以開標後更好的 B 給 C。先估空間，排名需每鍵 17 條 float64 長曲線，另留開標、輸入、快取與日誌空間。額外反證 X0 可另庫輸出，但需要在開標前同樣凍結、重播、核 30 別名。臨時追加只算開標後探索。

### GPU 可另排

GPU 另開程序，ENGINE 和 WEIGHTS 為本機已核定路徑。先驗 smoke 和 DEV。確認門檻、額外控制、輸入與程式鎖定後，才執行 holdout。每個 panel 各跑一次正反檔序，下面以相同程序示範。執行結果留在私有目錄。

```bash
cd "$PLAN"
run_night16_panel() {
    local panel="$1"
    python3 -B gpu16.py "${ENGINE:?eng.py}" "${WEIGHTS:?weights}" "$WORK/g_$panel" "$panel"
    python3 -B gpu16.py "$ENGINE" "$WEIGHTS" "$WORK/g_${panel}_rev" "$panel" --reverse
    cmp "$WORK/g_$panel/pred.json" "$WORK/g_${panel}_rev/pred.json"
    sha256sum "$WORK/g_$panel/pred.json"
}
run_night16_panel smoke
run_night16_panel dev
# 另行封存 DEV 規則，之後才單獨執行下一行
# run_night16_panel holdout
```

比對失敗停報該組，另查 GPU 確定性及座標。主原型輸出各法一窗一點及 strength。兩枚、拒答門檻、等成本重畫、合成評分與 REL1 可信接頭由原機按 [GPU.md](GPU.md) 補作；在啟動相關組別前鎖定。合成與 REL1 不阻塞 CPU 的開標，尚未完成的組別列狀態並各自封存。

## 4　開標、分片與統計

原機先將兩個 **SEALED** 與規約及補臂摘要、時間、缺件狀態公告於 PR #128。記錄公告網址及後續開標 UTC，將已公告摘要從獨立紀錄帶入 R_PIN、B_PIN。腳本驗指定摘要，無法自行查公告時間，需原機控制權限及時序。開標端沿用舊版 night10/run.sh 固定環境，核工作目錄、原生快取寫入範圍與執行緒配額。不要覆寫舊收據。

```bash
cd "$ROOT/night14"
R_PIN=${R_PIN:?published rank sha256}
B_PIN=${B_PIN:?published outside sha256}
run_night16_lab() { bash "$ROOT/night10/run.sh" "$PLAN/$1" "${@:2}"; }
run_night16_lab score16.py native  "$WORK/rank"    "$R_PIN" "$WORK/native0" --parts 1 --shard 0
run_night16_lab score16.py alarm   "$WORK/rank"    "$R_PIN" "$WORK/alarm0"
run_night16_lab score16.py outside "$WORK/outside" "$B_PIN" "$WORK/outside0"
run_night16_lab summary16.py native  "$R_PIN" "$WORK/rank_ci.csv" "$WORK/native0"
run_night16_lab summary16.py alarm   "$R_PIN" "$WORK/alarm_ci.csv" "$WORK/alarm0"
run_night16_lab summary16.py outside "$B_PIN" "$WORK/outside_ci.csv" "$WORK/outside0"
```

- [score16.py](score16.py) 是完整執行範例。預設即使正式分數命中快取，每個相異檔案與曲線組合仍另跑一次 opt-250。原機可自行採用已有的正式評分和獨立核對紀錄，只補必要項目，按[全量要求](PLAN.md#本輪全量範圍與紀錄沿用)核帳。若使用原機整合器，保留歷史依據與本輪對應關係，依本輪欄位輸出後再彙總。
- 三個 job 可各自並行。多工時改成 --parts 4 與 --shard 0 至 3，各用新目錄，最後將四個分片路徑一次交給同一個 summary16。每工驗證整體摘要與別名。慢檔與中斷分片須補齊，每個組合只計一次。
- [summary16.py](summary16.py) 只先出 U350 主要配對表。逐檔先驗 350/366、重複、分片、pin 與時序，另存評分結果摘要供核閱。用 [stats16.py](stats16.py) 做主要校正。原機補來源、子群、最差、固定預算事件流動、CLEAN16、交互、必保與缺件表。新未見資料另建輸入規約及預測入口，不能借用 396 鍵。
- B2 在可信端對 CTX、B16 逐檔依 k=1,3,5 呼叫 `capacity16.upper(y, x["boxes"], plan["first"], plan["pools"][arm], plan["output"][f"CTX/{k}"], keep)`，keep 依序 none、long、all。plan 為該檔封存的 outside JSON。無窗列無服務；原池長不足 K 用實際名額。核固定 ink 所有組合及先前可達限制，無解與未證最優不填零。逐件損失用私有 event_ids、visible_ids 和原標記重建。需要 B16_C16 與 CTX 比較時不可把相對 B16 的 mark_loss 直接代入。
- 開標後呼叫 `evidence16.oracle(native_data, alarm_data, {"old": LIBRARY, "new": EXTENDED, "union": tuple(dict.fromkeys(LIBRARY+EXTENDED))})`，兩個資料參數為相同檔的 data 欄，兩庫常數來自 rank16。用 `evidence16.union_audit(y, locked, inside, outside, old_inside, old_outside)` 比相同檔、同實付、同 P0∪D0 的兩套座標列表。避免在送入前把追加點去重，否則會低估成本。
- 若環境需調整路徑或驅動，保存差異、舊新版本及生效時間。最後依 [RETURN.md](RETURN.md) 核對公開內容和發版。任何尚未補齊的科學驗證不得用打包通過代替。
