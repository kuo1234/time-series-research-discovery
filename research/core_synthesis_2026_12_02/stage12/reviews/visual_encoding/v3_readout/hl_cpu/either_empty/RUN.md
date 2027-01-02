# 原 PAPER11 主機執行與回傳

[計畫、門檻與限制](README.md) · [執行入口](run.sh) · [資料](cohort.py) · [GPU](gpu.py) · [封存](protocol.py) · [計數](method.py) · [判定](report.py)

本輪要在原主機跑 **三條舊資料相容性試跑、618 條新輸入編碼、封存、CPU 評分**。不重跑 492 條，不做新層搜尋或 VLM。只需先貼一個預測摘要，最後回傳一包結果和校驗檔。所有指令由操作者在原機執行，程式不會自動發文或上傳。

## 1　準備機器與固定版本

|項目|需求|
|---|---|
|舊實驗|預設 `PAPER=$HOME/explore_2612/S12_PAPER11`，只讀。保留 `inventory.py`、`inventory.csv`、`series.csv`、`pin/`、`upstream.sha256`、`upstream/` 含 `model.pt`，以及試跑三條的 `points/*.npz`。|
|原版資料與環境|保留 `~/vlm4ts_phase_r` 下的原版 `e_confirm_scripts/`、`e_expand_scripts/`、評估模組、試跑原檔、`anomalies.csv`、原版 ORIG 快取。預設 `PYTHON_BIN=$HOME/vlm4ts_phase_r/venv/bin/python`。沿用原本 GPU venv、架構與 CUDA，毋須安裝新權重。只下載公開 release 缺少這些依賴。|
|全新輸出目錄|預設 `WORK=$HOME/explore_2612/S12_EITHER_EMPTY_1220`，不可與 PAPER 包含彼此。需要 Linux、Bash、curl、flock、sha256sum。只在 prepare 下載公開資料。|
|資源|一個 CUDA 程序，沿用 0.25 顯存比例、TF32 關閉、種子 123。建議主記憶體可用 32 GiB、快速本機磁碟可用 30 GiB 以上，編碼前檢查剩餘 >20 GiB。最長單條 4,743 窗，ORIG 會暫存影像、三尺度 token 和雙精度圖，逐條清理。V3 和 B0 沿用原機記憶體檢查。|

先確認使用資料的條款及本機空間。取出**本次留言所列提交**的整個 `v3_readout/`，因為程式還會匯入上一層 `rules.py` 與上兩層 `experiment.py`、`lab_run.py`。在本 repo 任一工作樹執行，不切換分支。

```bash
set -euo pipefail
umask 077
git fetch --no-tags https://github.com/kuo1234/time-series-research-discovery.git refs/pull/123/head
rev=$(git rev-parse FETCH_HEAD)
# 若 PR 已前進，將 rev 改成這份計畫留言的完整提交 SHA
sub=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout
dst=$(mktemp -d "$HOME/ee-code.XXXXXXXX")
git -C "$(git rev-parse --show-toplevel)" archive "$rev" "$sub" | tar -xf - -C "$dst"
echo "$rev" > "$dst/COMMIT"
cd "$dst/$sub/hl_cpu/either_empty"
export WORK="$HOME/explore_2612/S12_EITHER_EMPTY_1220"
export PAPER="$HOME/explore_2612/S12_PAPER11"
export PYTHON_BIN="$HOME/vlm4ts_phase_r/venv/bin/python"
printf 'commit=%s\ncode=%s\nwork=%s\n' "$rev" "$PWD" "$WORK"
```

記下輸出的 commit 和目錄。若 GPU 需排程，可在不同 shell 分階段執行，每次回到同一個程式目錄、使用相同環境和 WORK。勿在封存中途拉新版。

## 2　揭曉前執行

```bash
bash run.sh prepare
bash run.sh pilot
bash run.sh encode
bash run.sh seal
date -u
cat "$WORK/blind.json.sha256"
```

|階段|成功訊息|做了什麼、何時停止|
|---|---|---|
|prepare，CPU|`PREPARED 618 51215`|檢查來源、權重、評估器、舊名冊、程式、公開包與 42 條外部值欄雜湊。建立 576 條可重現合成資料的名冊，排除完整輸入重複。新資料不評分。|
|pilot，GPU|`PILOT 27`|固定舊名冊 A1、Art、SMAP 各第一條，分別 20、64、186 窗。以舊點分重核 V3 的 L、B0，以及對齊後 ORIG。每路最大絕對誤差 ≤1e−4，三檔 TP/FP/FN 逐項相等，另記邊界是否完全相同。任何硬檢查失敗停在這裡。|
|encode，GPU|`ENCODED 618`|每條執行一次 V3、一次 B0、一次 ORIG。外部 20,687 窗加合成 30,528 窗，合計 153,645 張輸入，另加 pilot 810 張。23 種評分共用五路分數，不需跑 23 次 ViT。尚無原機耗時實測。|
|seal，CPU|`BLIND` 加 64 位摘要|逐條重算全部 23 臂、三檔預測雜湊，核對計分檔和收據，封存程式及環境、輸入名冊、試跑、點分與預測的摘要。|

**此時請先在 PR #123 留言**，附 commit、UTC 時間及 `blind.json.sha256` 這一行，寫明有沒有先看過新標籤或改過任何設定。只需貼摘要，`blind.json` 本身會進最終 ZIP。保留原始留言，無須等回覆。

### 相容性檢查的原因

- [V3 既有管線](../../lab_run.py)沿用 PAPER11 釘選的 `pin/lab.py`，本輪只替換輸入讀取。V3 的 L 必須逐點等於舊算子的原生輸出，起點必須相同且各窗有合法參考。B0 另畫整圖。
- 原版對照依 [E-EXPAND 原程式](https://github.com/kuo1234/time-series-research-discovery/blob/0325b294549064098881617dba198b43267c84dd/research/vlm4ts_o1_temporal_scale/e_expand/ex_score.py) 的 ORIG，使用 `0be0fc5`、240×240、marker 0.1、步長 60、batch 25、多尺度 token、逐位置 lower median、作者 `few_shot` 及原 harmonic、三路平均、雙線性上採樣、作者 `stitch_anomaly_maps(…,4,0.25)` 和 `align_anomaly_vector`。保留 `idx+1`。未套用 FIXED 或 B0 的修正。
- 歷史原版快取使用 `open_clip_model.safetensors`（SHA 前綴 `f65b63da`），本輪統一以 PAPER11 離線 `model.pt`（`8fb26589`）載入，沿用 S4 的 Agg 畫布及記憶體映射。封裝不同，三條舊資料只驗相容性。若試跑有邊界差異但計數一致，一併註記，不得宣稱逐位重現。試跑若不過，保留差異查渲染、權重、聚合和對齊，不放寬門檻或替換基準。

## 3　揭曉、檢查與回傳

將已發表的 64 位雜湊貼到 `seal` 變數，使用同一工作目錄。此處不需要 GPU。

```bash
seal='把剛才在 PR 留下的 64 位 SHA256 貼在這裡'
bash run.sh finish "$seal"
(cd "$WORK" && sha256sum -c blind.json.sha256 && sha256sum -c either_empty.zip.sha256)
```

先重新驗證所有收據、輸入雜湊與預測，再轉換外部標籤欄，以作者函式逐行驗對計數，最後生成並回讀壓縮檔。`COMPLETE` 表示封裝成功，科學驗收見 `gates.csv`，失敗與證據不足都必須原樣回傳。

**要回傳的只有 `$WORK/either_empty.zip` 和 `$WORK/either_empty.zip.sha256`。** 可沿用 pre-release，於同一 PR 附下載連結、提交、封存摘要、完成時間和異常情況。請先確認來源許可允許分享衍生統計，若不方便公開，直接在對話附兩檔。保留 `local/` 供補查，不上傳原始資料、權重、完整標籤、點分、token、主機目錄或整份日誌。

|ZIP 內檔案|核對方式|
|---|---|
|`config.json`、`runtime.json`、`pilot.json`、`roster.json`、`blind.json`、`SHA256SUMS`|固定腳本及權重、環境、27 格試跑、618 條名冊、封存收據及包內校驗。核對 `blind.json` SHA 是否與先前留言完全相同。|
|`series.csv`|618 × 23 × 3 = 42,642 列。每條計數、事件與警報數、H 是否觸發主候選回退，及三個寬度範圍的覆蓋、理想標中上限與實際標中。`fallback` 在各對照列也指主候選的觸發，方便同群配對。|
|`events.csv`、`alarms.csv`|逐條、逐 α、逐事件各臂 hit 與 peak。每個 H 警報附相對峰位、三種門檻差、各臂保留與否、配對數、短配對數、首個重疊事件及各標點的事件序號，無對應為 −1。可用 `key + alpha + event` 追蹤新增漏失。|
|`per_alpha.csv`、`overall.csv`|外部六來源、合成四家族各臂各檔共 690 列，含最佳檔。摘要 46 列，其中 F1、precision、recall、FP、FN 為固定 0.1，F1_max 另列。|
|`paired.csv`、`breakdown.csv`|逐寬度和對照的保留、失去、新增與皆未，及正常與否、回退與否的 FP、FN、發報條數和點數分母。|
|`probe.csv`|288 對 × 23 臂 = 6,624 列。固定 α=0.1，比較相同注入位置在乾淨與注入後的 hit、peak，含背景、長度、寬度與正負幅度。|
|`stability.csv`、`gates.csv`|外部資料相對 12 個基準的配對均差、勝平負、符號檢定、整組重抽區間與逐一刪組。主比較看 `ref=ORIG, omitted=none`。25 項判定各列 `pass / fail / insufficient`。|

## 4　遇到中斷或下載失敗

- 網路只在 `prepare` 抓 [v1 ZIP](https://www.thedatum.org/datasets/TSB-UAD-Public.zip) 與 [v2 ZIP](https://www.thedatum.org/datasets/TSB-UAD-Public-v2.zip) 的兩段指定 bytes。若主機不支援 Range，可在別台機器取得完整原檔，依次存成 `$WORK/data/public.zip`、`$WORK/data/public2.zip`，再跑 `prepare`。v2 也可只放 [程式列出的兩個原始成員](cohort.py) 至 `data/CreditCard.csv` 和 `data/GECCO.csv`。保留位元組與換行。來源改版或 SHA 不同時先停，勿替換成新版。
- 單純中斷可重跑相同階段。`encode` 對每條已完成的 `local/<key>.npz` 與 `.json` 重算核對後跳過。封存後只重跑 `seal` 核對或用相同摘要 `finish`。不要刪收據規避失敗。若程式或輸入須改，先記錄原因、是否揭曉與失敗版本，再另開新 WORK。
- 回報問題請附階段、首個失敗 key、最後約 40 行去識別錯誤、已完成收據數、是否已封存或讀取標籤。GPU 記憶體不足再附可用主記憶體、顯存與磁碟摘要。若缺原版快取，給檔名和雜湊即可。

## 5　可選的本地 CPU 回歸檢查

不用新資料或模型。可用原機評估模組，另加上次的 [hl_cpu.zip](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-explore-20261219-af5fbf82/hl_cpu.zip) 重播舊結果。

```bash
"$PYTHON_BIN" -B test_cpu.py "$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py" --hl /path/to/hl_cpu.zip
```

沒有舊 ZIP 可省略 `--hl` 和路徑。檢查無候選、全清空、嚴格大於、同峰平手、多事件同段、配對生成、錯誤摘要和點分遭改動時阻擋揭曉，以及暫存測試包校驗。這不能驗證 CUDA、原機權重或外部成效。
