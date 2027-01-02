# PERIOD12｜lab 執行與交件

[先讀實驗計畫](PLAN.md) · [名冊](design12.py) · [讀出](reader12.py) · [重播](summary12.py)

**你只需準備一次、跑一份 GPU 批次、上傳三個檔案。** 會有兩筆 PR 留言，第一筆固定抽樣，第二筆固定預測。請先貼第一筆再啟動 GPU。無須登入資料庫、下載新權重、重跑 PERIOD11 或逐層人工計分。

|時間點|你要做的事|留下的證據|
|---|---|---|
|GPU 前|在新目錄執行 prepare，核對 PIN|貼 `PERIOD12 LOCK …` 原行到 PR #123|
|正式工作|執行 run 一次，完成後檢查 SHA|先貼 `PERIOD12 RESULT …` 原行到同一 PR，說明是否續跑|
|交件|傳回三個檔案，可沿用 pre-release|`period12.npz`、`period12.sha256`、`period12.lock` 和下載連結|

## 0　環境和預算

- 使用 PERIOD11 成功的 lab 環境，在 `~/explore_2612/` 下新增全新工作目錄。相鄰的 `S12_PERIOD` 提供 model.pt、src、pinned、deps、visual.py，`S7_SRC_RERUN` 提供 venv、code。沿用原有的 bash、flock、sha256sum、CUDA、PyTorch、OpenCLIP、NumPy 1.26.4 等，不修改共用依賴。
- 單 GPU，3,840 條 × 77 張為 **295,680 張**正式視圖。另在 smoke 和正式啟動各核對兩組 77 張，首次完整執行合計 295,988 張。同次前向留 16 種表示。GPU 時間依上輪 A6000 封包的 2,706 秒 × 3840/2112 粗估約 82 分鐘，另留 CPU 讀出及封裝時間。建議安排約 2 小時空檔，至少留 2 GiB 磁碟空間。這是排程估計，尚未實測正式耗時。
- 下列命令在 **Owner 本機 repo 根目錄的 Bash** 執行，沿用同一個 shell。使用既有 `ssh lab` 別名。請勿在主機忙碌時搶占 GPU。

## 1　固定版本，準備名冊

從 PR 分支讀取新增 PLAN.md 的完整提交，核對外審留言的 PIN。若 PR 後續明訂修正版，改用該完整 PIN 並重開工作目錄。不要把變動中的分支名稱當成固定版本。

```bash
set -euo pipefail
umask 077
P=research/core_synthesis_2026_12_02/stage12/reviews/period12
git fetch --no-tags origin review/stage12-temporal-structure
PIN=$(git log -1 --diff-filter=A --format=%H FETCH_HEAD -- "$P/PLAN.md")
[[ $PIN =~ ^[0-9a-f]{40}$ ]]
W=$(mktemp -d "$HOME/p12.XXXXXXXX")
REMOTE="explore_2612/S12_PERIOD12_$(basename "$W")"
printf 'PIN=%s\nW=%s\nREMOTE=%s\n' "$PIN" "$W" "$REMOTE"
git show "$PIN:$P/stage12.sh" > "$W/stage12.sh"
bash "$W/stage12.sh" "$PIN" "$W/src"
```

保存輸出的 PIN、W、REMOTE。核對版本後再執行下面這段。`prepare` 先驗原始檔及五項離線測試，成功才產生新種子。它不跑正式 ViT，不接觸任何臨床資料。

```bash
ssh lab "test -x explore_2612/S7_SRC_RERUN/venv/bin/python && test -f explore_2612/S12_PERIOD/model.pt && mkdir -m 700 '$REMOTE'"
scp "$W/src/"* "lab:$REMOTE/"
ssh lab "cd '$REMOTE' && bash job12.sh prepare"
scp "lab:$REMOTE/period12.lock" "$W/"
LOCK=$(awk '{print $7}' "$W/period12.lock")
[[ $LOCK =~ ^[0-9a-f]{64}$ ]]
grep -Fx "PERIOD12 LOCK $PIN N 3840 SHA256 $LOCK" "$W/period12.lock"
```

**現在請把最後一行 `PERIOD12 LOCK …` 原文貼到 [PR #123](https://github.com/kuo1234/time-series-research-discovery/pull/123)。** 這是整份抽樣與版本的 SHA。此時只公布這行。保留 draw.json 在 lab，勿先挑選樣本、重抽或更換讀法。若 scp 中斷，重取已存在的 period12.lock 即可。

## 2　提交承諾後啟動單次批次

```bash
ssh lab "cd '$REMOTE' && bash -s -- '$LOCK'" <<'SH'
set -e
test ! -e job.log
nohup setsid bash job12.sh run "$1" >job.log 2>&1 </dev/null &
echo "PID=$!"
SH
ssh lab "cd '$REMOTE' && tail -15 job.log"
```

可重複最後一行查進度。應先看到兩次 `SENTINEL OK`，之後每 32 條有一次 `DONE`。到 3840 之後還會在 CPU 跑 51 欄預測。看到 `PERIOD12 RESULT` 及 SHA 檔才算完成。

## 3　核對及交回

```bash
LOG=job.log
ssh lab "cd '$REMOTE' && sha256sum -c period12.sha256 && grep '^PERIOD12 RESULT ' '$LOG'" | tee "$W/result.log"
scp "lab:$REMOTE/period12.npz" "lab:$REMOTE/period12.sha256" "$W/"
(cd "$W" && if command -v sha256sum >/dev/null; then sha256sum -c period12.sha256; else shasum -a 256 -c period12.sha256; fi)
SHA=$(awk '{print $1}' "$W/period12.sha256")
[[ $SHA =~ ^[0-9a-f]{64}$ ]]
grep -Fx "PERIOD12 RESULT $PIN LOCK $LOCK N 3840 VIEWS 295680 SHA256 $SHA" "$W/result.log"
```

**請先貼最後一行 `PERIOD12 RESULT …` 和「首次完成」或續跑說明，再交件。** 不要在兩筆承諾完成前用真值計分。三個檔案均在本機 W，保留原名及原始 bytes。

|回傳檔案|內容和核對方式|
|---|---|
|`period12.npz`|唯一資料包，約 100 MiB 級。`curves` 是 float32 [3840,16,3,144]，`pred` 是 float32 [3840,51]。`draw` 與 `meta` 是 JSON 原始位元組組成的 uint8 一維陣列，無需解壓重存|
|`period12.lock`|第一筆承諾。`draw` 內含 PIN、程式摘要、種子、完整名冊及起點表，其 SHA 必須一致|
|`period12.sha256`|完整 NPZ 的 SHA-256，須和第二筆承諾一致。`meta` 另載軸序、原始輸入摘要、模型、環境、曲線及預測指紋、秒數、顯存與快取重用數|

`meta.names` 是欄位順序。`meta.reps` 為 X1…X12、N3、N6、N9、N12。`meta.parts` 為 full、left、right，`meta.lags` 為 28 到 600，間距 4。共 195,840 個預測，0 表示拒答。合成名冊已內含於資料包。不要上傳模型、快取、原始訊號、token、draw.json、整個工作目錄或含私人路徑的主機日誌。

## 4　失敗與續跑

- 若 prepare 測試失敗，先回傳失敗項目和去識別化的錯誤末段。若已有 draw.json 不要再執行 prepare。遇到鎖定摘要不合、環境改變、smoke 或快取核對失敗，先保留原檔停查。
- 單純中斷時確認舊程序已退出，沒有完成的 period12.npz，並沿用同一 PIN、REMOTE 和已貼出的 LOCK。若 shell 已關，從原先紀錄還原變數。下列命令另建日誌，完成後用印出的檔名作為第 3 步的 LOG。原快取會核對版本、列號、輸入及曲線 SHA。

```bash
ssh lab "cd '$REMOTE' && bash -s -- '$LOCK'" <<'SH'
set -e
test ! -e period12.npz
log=$(mktemp resume.XXXXXXXX)
nohup setsid bash job12.sh resume "$1" >"$log" 2>&1 </dev/null &
echo "PID=$! LOG=$log"
SH
```

- 若已產生 period12.npz，但 SHA 寫入或日誌傳輸中斷，不覆寫封包。以 `sha256sum period12.npz` 取得原包 SHA，說明中斷點並交回已有檔案。缺少承諾時要清楚標記，不能當成正常的前瞻驗證。
- 請保留完整工作目錄至外審重播完成。若發生異機函數庫差異，可能需用原主機比對輸入位元組。

## 5　兩筆承諾後的覆核，審查端負責

從 PR 兩則留言取得 PIN、LOCK、SHA。重新用第 1 步的 stage12.sh 抽出同一提交的檔案。下例沿用 W，結果只寫本機。原始檔用 NumPy 即可重播，勿在 lab 模型環境另外安裝套件。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B "$W/src/summary12.py" "$W/period12.npz" "$PIN" "$LOCK" "$SHA" > "$W/summary12.json"
```

在 lab 原環境如需嚴格核對每條合成輸入，可在兩筆承諾後另跑以下命令。異機 sin、FFT 可能有末位差異，嚴格核對以原環境為準。任何曲線或預測重播差異均須先停查。

```bash
ssh lab "cd '$REMOTE' && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../S7_SRC_RERUN/venv/bin/python -B summary12.py period12.npz '$PIN' '$LOCK' '$SHA' --verify-inputs > summary12.json"
```

輸出 JSON 的 `primary` 和 `secondary` 是預定判定，`systems` 為逐方法各組統計，`coverage` 是兩套讀法的配對與獨中，`comparisons` 列相對 N6 的配對變化及指定消融，`interaction` 為層與讀法的交互作用。若只要在本機檢查上次公開結果，可於 repo 的 period12 目錄執行 `python3 -B prior12.py /path/to/period11.npz`。這個橋接程式不在 lab 的正式工作內。
