# PERIOD11 操作與回傳

[計畫與判定](PLAN.md) · [已做的分析](EXISTING.md)

**Owner 只需跑一份合成工作。** 不必下載新資料、不用重跑 LUDB 或異常偵測庫，也不必自己逐層評分。請回傳 `period11.npz`、`period11.sha256` 以及最後一行 PERIOD11 紀錄。研究端可從同一包重算四項實驗。這是純合成資料，若選擇用 pre-release 交付，只上傳這兩個檔案就夠。

### 0　資源與版本

- 複用 lab 已跑通 PERIOD10 的 `~/explore_2612/S12_PERIOD`（含 model.pt、src、pinned、deps、visual.py）和 `S7_SRC_RERUN`（含 venv、code）兩個相鄰目錄。新工作需在同一個 `~/explore_2612` 下。主機需有 bash、flock、sha256sum，沿用既有 CUDA、PyTorch、OpenCLIP、NumPy 等套件。不要改共用權重或安裝到共用環境。
- 單 GPU、單程序。正式 162,624 張，另有 smoke 與正式啟動各 2×77 張核對，首次完整執行合計 162,932 張。16 種曲線合計 58,392,576 bytes 未壓縮，預留至少 1 GiB 工作空間供快取、封裝及日誌。CPU 每組做 16 套曲線，GPU 峰值、牆鐘尚未實測。可在 64 組後用 `elapsed/64 × 2112` 粗估產生曲線時間，另加最終批次讀出、封裝與傳輸。勿中斷其他 GPU 工作。
- 只用研究計畫所在提交。若有後續修正，採 PR 留言明確指定的修正版 PIN 並另開目錄。以下在 Owner 本機 repo 執行，後續幾段沿用同一個 Bash shell 的變數。

### 1　取檔與啟動

```bash
set -euo pipefail
umask 077
D=research/core_synthesis_2026_12_02/stage12
P="$D/reviews/period11"
git fetch --no-tags origin review/stage12-temporal-structure
PIN=$(git log -1 --diff-filter=A --format=%H FETCH_HEAD -- "$P/PLAN.md")
test -n "$PIN"
W=$(mktemp -d "$HOME/p11.XXXXXXXX")
REMOTE="explore_2612/S12_PERIOD11_$(basename "$W")"
printf 'PIN=%s\nW=%s\nREMOTE=%s\n' "$PIN" "$W" "$REMOTE"
git show "$PIN:$P/stage11.sh" > "$W/stage11.sh"
bash "$W/stage11.sh" "$PIN" "$W/src"
ssh lab "test -x explore_2612/S7_SRC_RERUN/venv/bin/python && test -f explore_2612/S12_PERIOD/model.pt && mkdir -m 700 '$REMOTE'"
scp "$W/src/"* "lab:$REMOTE/"
```

確認 PIN 與 PR 留言一致，保留本機印出的 W 和 REMOTE。待 GPU 可用時啟動。這段使用遠端背景程序，斷線後可再查進度。

```bash
ssh lab "cd '$REMOTE' && bash -s" <<'SH'
set -e
umask 077
test ! -e job.log
nohup setsid bash job11.sh start >job.log 2>&1 </dev/null &
echo "PID=$!"
SH
ssh lab "cd '$REMOTE' && tail -12 job.log"
```

[stage11.sh](stage11.sh) 只取固定提交的必要檔案。[job11.sh](job11.sh) 先驗傳輸 SHA，再跑六項離線測試和 GPU 核對。合成 PERIOD8 #36 的舊讀法應為 80、H 為 40。N12 與原生曲線最大差 ≤2×10⁻⁶，每批 ln_post(X12) 和原生 patch 須逐元素相同。正式工作再核對同一個 smoke 指紋。每 16 組寫進度，完成最後一張圖後尚有 CPU 讀出。成功時同時有 PERIOD11 行和 `period11.sha256`。

### 2　取得並鎖定輸出

```bash
ssh lab "cd '$REMOTE' && sha256sum -c period11.sha256 && grep '^PERIOD11 ' job.log"
scp "lab:$REMOTE/period11.npz" "lab:$REMOTE/period11.sha256" "$W/"
(cd "$W" && if command -v sha256sum >/dev/null; then sha256sum -c period11.sha256; else shasum -a 256 -c period11.sha256; fi)
```

請先把該行在 PR #123 或目前對話留下時間戳，再交兩個檔案。尚未取得結果前不需要挑層、出圖或依中途結果重跑。標記是公開生成規則，可完整再建。這項時間戳用於版本及預測承諾。

|回傳項目|用途|
|---|---|
|`period11.npz`|唯一資料包。curves 為 float32 [2112,16,3,144]，pred 為 float32 [2112,90]，meta 為 UTF-8 JSON 的 uint8 陣列。零預測代表拒答|
|`period11.sha256`|封裝 SHA-256。應與先前留下的 PERIOD11 紀錄一致|
|PERIOD11 行、異常或續跑說明|PIN、組數、視圖數及 SHA。若發生重試，加註原因與哪些步驟重做|

第 i 列對應 `design11.roster()[i]`。meta.reps、parts、lags、names 明列軸序，另有所有起點表、逐條輸入 SHA、腳本與模型指紋、裝置和環境、秒數、峰值顯存、重用數及曲線與預測摘要。**不用回傳**快取、token、模型、任何真實資料或完整主機日誌。先保留工作目錄至回讀完成。

### 3　失敗與續跑

先確認上一程序已退出。若為中斷且 `smoke.json` 已存在、還沒有 `period11.npz`，在相同目錄用原環境續算。每列依輸入、參數、程式、環境及曲線雜湊核對，過期快取會停下。勿刪除或覆寫初次結果。

```bash
ssh lab "cd '$REMOTE' && bash -s" <<'SH'
set -e
umask 077
log=$(mktemp ./resume.XXXXXXXX)
nohup setsid bash job11.sh resume >"$log" 2>&1 </dev/null &
echo "PID=$! LOG=$log"
SH
```

續跑時在第 2 步把 job.log 改成上面印出的檔名。若核對、版本、曲線或預測不符，先停並回傳 PIN、失敗步驟、最後完成的組數與去掉路徑的錯誤摘要。若已產生 NPZ 但缺 SHA，保留原包，另記 SHA 產生中斷情形，勿重新計分。

### 4　開標後的核對，審查端會做

若 Owner 想在原主機自行重播，可在留下承諾後於 lab 的工作目錄執行。SHA 必須從已發布的紀錄取得。原主機加 `--verify-inputs` 可核每條合成序列的原始 bytes。跨平台的三角函數與 FFT 可能有末位差異，異機預測重播以包內曲線為準，輸入位元組另在原主機查證。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
read -r -p 'Published SHA-256: ' SHA
../S7_SRC_RERUN/venv/bin/python -B summary11.py period11.npz "$SHA" "$(cat PIN)" --verify-inputs > summary11.json
```

本機覆核只需 NumPy。以下在本機原 shell，從同一承諾複製 SHA。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
read -r -p 'Published SHA-256: ' SHA
python3 -B "$W/src/summary11.py" "$W/period11.npz" "$SHA" "$PIN" > "$W/summary11.json"
```

[summary11.py](summary11.py) 驗方案與程式版本、輸出雜湊、表格完整性和每個預測，輸出 primary、systems、pairs_QD、raw_unique_QD、X/N_oracle 及 replace_vote_with_N12。審查端另從曲線核配對機制。CPU 測試與完整模擬封裝已做，正式 GPU、真模型 hook 相容性與耗時須由上述 smoke 和實跑核實。
