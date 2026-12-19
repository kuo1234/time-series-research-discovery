# 原 PAPER11 主機執行與回傳清單

[實驗計畫](README.md) · [先前證據](AUDIT.md) · [執行入口](run.sh) · [原機程式](lab_run.py) · [讀出與統計](experiment.py)

## 1. 執行前

在原本跑 PAPER11 的 **kuo** 主機執行，保留同一批輸入、原 venv 和 GPU。預設位置如下。

|位置|用途|
|---|---|
|`~/explore_2612/S12_PAPER11`|只讀舊目錄。需要 `inventory.py`、`inventory.csv`、`series.csv`、`pin/` 和來源清單、`upstream.sha256`、`upstream/` 及其 `model.pt`、492 份 `points/*.npz`。|
|`~/vlm4ts_phase_r`|沿用 `venv/bin/python`、當時的評估與標註模組、盤點表引用的時間序列及 `anomalies.csv`。|
|`~/explore_2612/S12_PAPER11/paper_refine.csv`|核對已回傳的 B0 與 L 標記結果。若舊主機未留檔，從[同一 release](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-explore-20261219-af5fbf82/paper_refine.csv)下載至其他位置，使用 `REFINE` 指定。|
|`~/explore_2612/S12_V3_READOUT_1219`|本輪獨立輸出。首次用新目錄，續跑沿用原位置。不要指定舊 PAPER11 目錄。|

公開包本身缺少私有點分、權重與來源資料，不能只下載公開包就執行 GPU 流程。沿用原主機單一 GPU 程序、TF32 關閉、原 `lab.runtime` 的 0.25 顯存比例與離線權重設定。預留約 2 GiB 可用磁碟及至少 7 GiB 可用主記憶體供原計分器檢查，快取陣列本身約 44 MiB，另有暫存、日誌及環境快取。舊主機兩份 GPU 日誌中 V3 的 492 條計時加總約 703 秒，僅供排程參考，並非本輪實測時間。

## 2. 取出本次程式

在任意這個 repo 的 Git 工作樹執行以下區塊。取出 PR 的單一版本，保留 `rev` 紀錄，無須切換分支。若 PR 已再更新，可將 `rev` 設為本次審查留言所列的提交。若已取得完整的 `v3_readout/` 目錄，也可直接進入該目錄進行下一節。

```bash
set -euo pipefail
umask 077
git fetch --no-tags https://github.com/kuo1234/time-series-research-discovery.git refs/pull/123/head
rev=$(git rev-parse FETCH_HEAD)
sub=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout
dst=$(mktemp -d "$HOME/v3-readout-code.XXXXXXXX")
git -C "$(git rev-parse --show-toplevel)" archive "$rev" "$sub" | tar -xf - -C "$dst"
printf '%s\n' "$rev" > "$dst/COMMIT"
cd "$dst/$sub"
printf 'commit=%s\ncode=%s\n' "$rev" "$PWD"
```

## 3. 需要跑的四步

從本次程式目錄執行。下列區塊以同一個 shell 依序進行，可在 tmux 內執行。`set -e` 會在第一個失敗階段停止。四步都會自行寫日誌。若原機已經設定可見 GPU，沿用該設定。

```bash
set -euo pipefail
export PAPER="$HOME/explore_2612/S12_PAPER11"
export WORK="$HOME/explore_2612/S12_V3_READOUT_1219"
export REFINE="${REFINE:-$PAPER/paper_refine.csv}"
export PYTHON_BIN="$HOME/vlm4ts_phase_r/venv/bin/python"
bash run.sh check
bash run.sh pilot
bash run.sh encode
bash run.sh finish
(cd "$WORK" && sha256sum -c v3_readout.zip.sha256)
```

|階段|預期完成訊息|工作及通過條件|
|---|---|---|
|`check`　CPU|`CHECKED 492 pilot 12`|先核對釘選來源、模型、盤點、舊計數、回傳 CSV 雜湊。重讀 492 份輸入和標註，逐條核對舊 V3 與 B0 點分雜湊、V3 三個 α 的 TP/FP/FN，以及兩個短寬度的 B0 和 V3 標記件數。|
|`pilot`　GPU|`PILOT 12`|依盤點順序，每組第一條、最長一條及第一條無事件序列，去重後 12 條。重新產生 V3 網格。L 的每窗向量及整條點分必須等於舊讀出，點分 SHA 必須等於舊紀錄。四臂都核對事件計數。此步只驗工程相容性，不用成績挑參數。|
|`encode`　GPU|`ENCODED 492`|按窗數由多至少，驗證並跳過試跑快取，正常剩 480 條。每條只做 V3 編碼，原機保留網格與四臂點分。無須重跑 ORIG、B0、V4、其他層或 VLM。|
|`finish`　CPU|`COMPLETE`、ZIP SHA-256|核對快取、逐序列事件標記與 FN、兩種定位情境、作者計分器，以及 L 對兩個舊基線的差。完成 10,000 次配對抽樣，寫入並驗證 ZIP。|

**中斷處理。** 同一個 `WORK` 只能有一個工作。若程序中斷，進入相同程式目錄、匯出相同環境變數，從未完成的一步重跑即可。只有具備收據且雜湊符合的快取會略過。若檔案損壞、分數漂移、舊資料不符或環境改變，保留現場與錯誤，不要跳過序列、放寬比對、改權重或補零。若 ZIP 已成功產生，直接核對現有 ZIP；若只有外部校驗檔未寫完，於 `WORK` 執行 `sha256sum v3_readout.zip > v3_readout.zip.sha256`。變更程式或輸入後另用新目錄。

## 4. 請回傳的兩個檔案

1. `$WORK/v3_readout.zip`
2. `$WORK/v3_readout.zip.sha256`

可附回同一 pre-release 或直接上傳，並註明執行的 Git 提交。ZIP 含下列九個檔案。所有序列鍵與上次一樣是序列名稱 SHA-256 前 24 個十六進位字元，能與已公開盤點表對應。事件序號按時間由 0 起算。若不希望揭露逐事件命中資訊，請直接私下回傳。

|ZIP 內容|列數（不含表頭）|核對重點|
|---|---:|---|
|`series.csv`|8,856|492 × 6 臂 × 3 α 的 TP、FP、FN。L/G/H/S 附原 FP 去向、未相交新 FP 及一對多命中數。B0、ORIG 僅複用舊計數，額外欄留空。這份表與上一次同為 8,856 列的補查檔用途不同。|
|`events.csv`|7,047|2,349 × 3 α。每件的寬度類別、四臂獨立預測的區間和峰命中旗標。|
|`anchors.csv`|2,177|每件短事件一列，固定舊 B0 選窗後原標記和四臂修正結果。|
|`hashes.csv`|492|本機快取、網格、影像、L12 及四份點分雜湊。|
|`per_alpha.csv`|198|11 × 6 × 3，逐組精確率、召回率、F1、計數與最佳 α 旗標。|
|`contrasts.csv`|45|5 個資料範圍 × 9 個配對，F1-max、差值及區間。|
|`transitions.csv`|視有事件的分層而定|各資料集、寬度、α、比較臂和命中類別的保留、失去、新增、皆漏。缺乏事件的格不列。|
|`manifest.json`、`SHA256SUMS`|各一份|程式與輸入版本、環境、試跑鍵、列數、完成狀態及檔案雜湊。|

`local/`、原始 CSV、實際標註區間、點分、網格、圖片、模型權重與完整主機日誌都只留在原機。**失敗時**只需提供階段名稱、執行提交、首個失敗鍵或檔名、該階段日誌末 60 行，先遮蔽私人路徑。無須上傳不完整的分數包。

## 5. 審查端已跑的 CPU 核對

這部分無須在 lab 重跑。使用 Python 3.12、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、PyTorch 2.8 CPU，`pack` 指向已解壓探索包內的 `paper11`，`refine` 指向前輪回傳 CSV。兩個輸入可從[公開 release](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-explore-20261219-af5fbf82)取得。

```bash
tmp=$(mktemp -d)
curl -fsSL https://raw.githubusercontent.com/ZLHe0/VLM4TS/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py -o "$tmp/eu.py"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B test_cpu.py "$pack" "$refine" "$tmp/eu.py"
```

[test_cpu.py](test_cpu.py) 檢查全景／局部隔離、指定 patch 的時間位置、粗化、重疊回填與尾端、±16 邊界、峰值平手、交集重複配對、無事件與無預測、舊 FP 的三種去向、作者程式計數、12 條試跑名冊及原 V3 對照區間。它暫時以舊計數複製出測試欄位檢查打包和校驗，結束即刪除模擬包。這些測試無法替代原機 GPU、權重與 492 條真實點分的驗收。
