# PERIOD10｜Owner 操作與回傳清單

請先讀[判定規則與資料界線](PLAN.md)。**只跑一次 200 人 LUDB 波形編碼，兩次小檔交接。** 本文假設 Owner 有本機 repo、Python 3.12、SSH 主機 `lab`，lab 已能跑 PERIOD8/9，且可在該處處理匿名 ECG。所有工作目錄放在 Git 之外。CPU 端指令用 Bash，建議在同一個終端或 tmux 中依序執行。

## 0　固定提交與環境，先做離線測試

從 repo 根目錄開始。以下用本 PR 最初新增本計畫的提交，印出的 PIN 應與 PR 留言一致。如果後續有明示的修正版，另開工作目錄並記錄實際 PIN。不要從兩個分支零散拼檔。

```bash
set -euo pipefail
umask 077
D=research/core_synthesis_2026_12_02/stage12
git fetch origin review/stage12-temporal-structure
PIN=$(git log -1 --diff-filter=A --format=%H FETCH_HEAD -- "$D/reviews/period10/PLAN.md")
test -n "$PIN"
echo "$PIN"
W=$(mktemp -d "$HOME/period10.XXXXXXXX")
echo "$W"
git worktree add --detach "$W/src" "$PIN"
S="$W/src/$D"
P="$S/reviews/period10"
OUT="$W/out"
mkdir "$OUT"
python3.12 -m venv "$W/cpu"
PY="$W/cpu/bin/python"
"$PY" -m pip install -r "$P/requirements.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$P"
"$PY" -B -m unittest -v test_protocol
```

預期 5 項通過。離線測試的 ZIP 和 SHA 是臨時模擬資料，**不回傳**。版本見 [requirements.txt](requirements.txt)，特別固定 pandas 2.3.3，因 WFDB 4.3.0 在本次 pandas 3.1.2 環境匯入失敗。無須改動 lab 原本的 GPU 環境。

確認本方法未曾用 LUDB 或衍生資料開發後再開始。目錄頁、授權與來源文件見 [PLAN `三](PLAN.md)。若其實用過，先報資料版本、用過哪個部分和用途，暫停獨立驗證。

## 1　只取訊號並匿名化

```bash
"$PY" -B protocol.py prepare "$OUT"
```

程式先驗公開目錄雜湊，再從 PhysioNet 逐一下載 200 對 .hea 和 .dat，核對原檔 SHA、長度、頻率、導程，做裁段、去重和歷史雜湊檢查。`private/secret` 是本次本機產生的隨機 32 bytes 金鑰，每條以 HMAC-SHA256 產生匿名 key。`inputs.npz` 每個 key 對一個 4,800 點的 float64 向量，無標記。不要預先下載整個 LUDB。此處尚未取得 .ii。

## 2　lab 只跑這一個 GPU 工作

保留原 `~/explore_2612/S12_PERIOD` 及 `~/explore_2612/S7_SRC_RERUN` 的布局。下列操作只建立全新的相鄰目錄。先確認排程與 GPU 有空間，避免搶占既有工作。

```bash
REMOTE="explore_2612/S12_PERIOD10_$(basename "$W")"
echo "$REMOTE"
ssh lab "test -x explore_2612/S7_SRC_RERUN/venv/bin/python && test -f explore_2612/S12_PERIOD/model.pt && mkdir -m 700 '$REMOTE'"
scp "$S/S12_X/P1B_P2A/"{run.sh,encode.py,score.py,validate7.py} \
    "$S/S12_R/PERIOD8/run8.py" "$S/reviews/review9/harmonic.py" \
    "$P/lab.py" "$OUT/inputs.npz" "lab:$REMOTE/"
ssh lab "cd '$REMOTE' && umask 077 && bash run.sh lab.py >job.log 2>&1" || {
    echo "lab 工作未正常結束，先確認程序與 job.log，勿直接重啟"
    false
}
scp "lab:$REMOTE/curves.npz" "lab:$REMOTE/lab.json" "$OUT/"
```

GPU 執行器先查七個相依檔、凍結權重和 harmonic SHA。沿用舊起點表重跑合成 #36，確認原法 80、harmonic 40。再用新表逐人編碼，每 10 人在 job.log 報進度。`lab.json` 最後寫入，成功應有 views=15400，另有核對圖 77 張。seconds 為合成核對後的真實批次迴圈時間，峰值記憶體涵蓋載入和核對。完成後保留本機與 lab 的私有檔案至審查結束。

## 3　第一包先鎖定，尚不開標

```bash
"$PY" -B protocol.py lock "$OUT"
H=$("$PY" -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$OUT/period10-blind.zip")
"$PY" -B protocol.py replay "$OUT" --blind-sha "$H"
printf 'PERIOD10 blind  PIN=%s  SHA256=%s  n=200  views=15400\n' "$PIN" "$H"
```

**先留下時間戳。** 把最後一行與第一包私下傳回目前的對話，或先在 PR #123 只貼該行，再私下回傳兩包。時間戳成立即可開標，無須等待外審另行批准。請勿把 ZIP 放到公開 release。提交雜湊可證明該版本已存在，不能單獨證明操作者從未看過標記。

第一包 `period10-blind.zip` 的檔案如下。

|檔案|核對內容|
|---|---|
|manifest.json|資料來源、目錄、預定標記清單、PLAN、讀出和程式雜湊、CPU NumPy/WFDB 版本|
|lab.json|七份編碼端檔案 SHA、GPU 型號和軟體版本、實際起點及 lag、輸入／曲線 SHA、時間與記憶體|
|curves.npz|200 個匿名 key，值為全段、左半、右半 × 144 lag 的 float32 矩陣|
|predictions.csv|每個 key 一列，harmonic、first.dip、left28 的估計值，0 為拒答|
|SHA256SUMS|上述檔案各自的 SHA-256|

## 4　第二包才取標記、重算與回傳

從已送出且帶時間戳的訊息複製完整 64 字元 SHA，貼在 read 提示上。不可事後改用新算的 ZIP SHA。

```bash
read -r -p '先前已送出的 blind SHA-256  ' LOCKED
"$PY" -B protocol.py reveal "$OUT" --blind-sha "$LOCKED"
"$PY" -B protocol.py check "$OUT" --blind-sha "$LOCKED"
```

reveal 先查原盲包、預測、全部私有 key 對應與輸入雜湊。全過才逐筆取得同版 .ii，核原清單雜湊，用同一裁段評估。回傳 **`period10-result.zip` 與命令印出的結果包 SHA-256**，另附盲包鎖定時間或留言連結，以及是否有偏離。若第一包先前只交雜湊，現在請把兩包都私下附上。

|第二包檔案|核對內容|
|---|---|
|blind.sha256|必須等於第一包的外部鎖定值|
|rr.json|匿名 key 對應裁段內相鄰 QRS 峰間距串列，原始樣本點為單位，無絕對日期與原始編號|
|summary.json|四組人數、主結果、全部 200 人中的穩定命中占比、拒答、誤差、配對與置換檢驗|
|SHA256SUMS|結果包內各檔雜湊|

**交接範本**

```text
PERIOD10 / LUDB 1.0.1
PIN =
blind SHA256 =                         鎖定時間或留言連結 =
result SHA256 =
預先接觸、失敗、重試或其他偏離 = 無／詳述
附件 period10-blind.zip、period10-result.zip
```

外審將兩包放在同一空目錄，使用第 0 步同版 CPU 環境和程式，執行 `protocol.py check <兩包目錄> --blind-sha <原鎖定值>` 即可核全套讀出與統計，不需要金鑰、lab 或網路。這能重算曲線之後的每一步。原始 ECG 到曲線、原始醫師標記到 RR 的對應仍由 Owner 在本機驗證，兩包本身無法查回身分。

## 5　中斷或異常

- **下載中斷**時可在同目錄重跑未完成的 prepare。只重用雜湊正確的已下載檔，保留 secret。若在 reveal 下載時中斷且尚無結果包，保留原盲包及已下載 .ii，以同一 LOCKED 重試 reveal，並記錄中斷。
- **SSH 中斷**時先確認 lab 是否仍在跑。若 lab.json 完整，僅重新複製兩檔。若程序已退出且尚未寫 lab.json，該 GPU 步驟沒有逐條續跑，保留原日誌，以相同輸入和版本重啟完整工作，記錄重試。不可同時啟兩個程序寫同一資料夾。
- **雜湊、幾何、波形或標記檢查失敗**時先停，回傳失敗階段、版本、去識別的例外與檔名種類。不要以改門檻、猜符號、剔除受試者或更換導程補救。打包使用禁止覆蓋模式，若已有 ZIP，保留舊包查明狀態。
- 不回傳 `private/`、`inputs.npz`、原始 .dat/.hea/.ii、個人編號或可識別日誌。匿名的曲線和 RR 仍應私下傳遞。
