# H 區間、L 定位　原機 CPU 補查單

[完整實驗設計與判定](README.md) · [執行入口](run.sh) · [計算](run.py) · [規則](rules.py) · [統計](statistics_hl.py)

請在上次跑完 V3 的主機執行一次。**回傳 `hl_cpu.zip` 和 `hl_cpu.zip.sha256` 兩檔即可。** 這次已涵蓋先前 `v3_position.tar.gz` 所需資料。無需重跑編碼、開 GPU、下載模型、傳逐點分數或再跑舊的 `peak_probe.py --lab`。

## 1　需要保留的舊資料

|環境變數與預設位置|用途|
|---|---|
|`PAPER=$HOME/explore_2612/S12_PAPER11`|上次的 `inventory.py`、`inventory.csv`、`series.csv`、`pin/SOURCES.sha256` 和 `upstream.sha256`。保留原本的目錄結構。|
|`WORK=$HOME/explore_2612/S12_V3_READOUT_1219`|原始 `v3_readout.zip`，以及 `local/` 中每個雜湊鍵的 `.npz` 和 `.json` 各 492 個。ZIP 只有彙總、旗標和雜湊，不能代替本機快取。|
|`PYTHON_BIN=$HOME/vlm4ts_phase_r/venv/bin/python`|沿用同一個 Python 環境。上次紀錄為 Python 3.12.3、NumPy 1.26.4、pandas 2.3.3、SciPy 1.16.3。`inventory.py` 從 `$HOME/vlm4ts_phase_r` 匯入原評估與標註模組，需保留 `e_confirm_scripts`、`e_expand_scripts`、`VLM4TS/src/evaluation` 和原資料目錄的標註及標註程式所讀檔案。|
|`OUT=$HOME/explore_2612/S12_HL_CPU_1219`|新的輸出目錄，執行前必須不存在且位於兩個輸入目錄之外。若已存在，改設不同的 OUT，保留原結果。|

快取與發布包的 SHA 必須一致。若只有 ZIP 遺失，可取回[同一個 release](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-explore-20261219-af5fbf82)的原檔，SHA-256 應為 `86bdfbf352e21662bdefcd898c94bc5d4a8ec0654e01d2220150289864f50ac5`。請勿重壓縮。若缺少 `local/`，先回報缺幾個與錯誤訊息，這份 CPU 計畫無法從 ZIP 還原點分。

## 2　執行一次

從已包含本次提交的 repo 根目錄執行以下區塊。請帶著整個 `v3_readout/` 目錄，程式會匯入上一層的舊讀出和檢查器。此處用的是 `hl_cpu/run.sh`。

```bash
set -euo pipefail
cd research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu
bash run.sh
```

若原機只有較早的 repo，可改從舊 repo 的任意子目錄執行下列區塊，直接取出 PR 最新版本到臨時目錄。此法保留現有工作區。若 PR 已有後續更新，將 `rev` 設為本次 PR 留言的完整提交雜湊以固定版本。兩種方式擇一。

```bash
set -euo pipefail
umask 077
repo=$(git rev-parse --show-toplevel)
git -C "$repo" fetch --no-tags https://github.com/kuo1234/time-series-research-discovery.git refs/pull/123/head
rev=$(git -C "$repo" rev-parse FETCH_HEAD)
sub=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout
dst=$(mktemp -d "$HOME/hl-cpu-code.XXXXXXXX")
git -C "$repo" archive "$rev" "$sub" | tar -xf - -C "$dst"
cd "$dst/$sub/hl_cpu"
printf 'source %s\n' "$rev"
bash run.sh
```

非預設路徑請在 `bash run.sh` 前 `export PAPER=... WORK=... OUT=... PYTHON_BIN=...`，沿用原始主機帳號與 `$HOME`。入口關閉可見 GPU，限制 BLAS 至單執行緒。運算期間無需網路。請勿使用 `python -O` 或設定 `PYTHONOPTIMIZE`。測試後每 50 條印出進度，492 條跑完還要等配對重抽及 ZIP 寫入。

**成功標誌**依序為 4 項測試通過、`scored 492`、`PARITY OK 22140 rows`、`COMPLETE <sha> hl_cpu.zip`、`hl_cpu.zip: OK` 與兩個檔案路徑。程式不自動上傳。若中斷，待排除錯誤後指定新的 OUT 重跑這次 CPU 即可。失敗只需回傳最後一段錯誤、出錯的雜湊鍵及缺檔數，可遮去本機路徑，請勿跳過檢查或補零。

## 3　回傳內容與完整性

將 `hl_cpu.zip`、`hl_cpu.zip.sha256` 一起交回，可以沿用先前的 release 或附檔。附上所使用的 Git 提交版本。只需這兩個檔案。ZIP 包含下列 10 張 CSV、`manifest.json` 和 `SHA256SUMS`。識別鍵沿用舊包的雜湊，保留資料組、真值與警報的序號、長度類別、各臂旗標和計數。沒有序列名稱、原始時間座標、原始數值、逐點分數、網格、權重或本機路徑。雜湊鍵可以和前次回傳做連結。

|CSV|預期資料列|要用來查什麼|
|---|---:|---|
|`series.csv`|22,140|492 條 × 三檔 × 15 方法的 TP/FP/FN。7 個讀出、6 個新臂，加舊包 ORIG 與 B0。|
|`per_alpha.csv`|495|11 組各方法各檔的合計、precision、recall、F1 與 `best`。|
|`contrasts.csv`|126|6 種資料子集 × 21 對 F1-max 配對差與區間。主列取 `ALL,HL,H`，數值為比例。|
|`diagnostics.csv`|39|α=0.1，首三列為 HL−H 合計 TP、FP、FN 差，其餘為三種事件長度、hit 和 peak 的配對件數差與區間。|
|`events.csv`|7,047|`key + alpha + event` 對齊同一真值。one 為單點，two60 為 2–60 點，long 為超過 60 點。還原 40 件標偏事件及保留、新增、失去。|
|`alarms.csv`|依 H 實際預測而定|`key + alpha + alert` 對齊原 H 區間。`span` 指警報寬度，`pairs` 指相交真值個數，0 即 FP。`H_exact/L_exact` 是原 H 峰及區間內原始 L 峰是否落入任一真值。各臂的 1 代表保留。|
|`ceilings.csv`|11,808|492 條 × 三檔 × P、HL × 四個範圍。`short` 合併兩短層，`lost_short` 限原 L 標中、H 標偏的短事件。依序看事件數、覆蓋、單標點配對上限、實際標中。|
|`transitions.csv`|720|各組、檔、真值寬度與新臂相對 H，分覆蓋和標點計保留、失去、新增、皆漏。|
|`paired_marks.csv`|78,939|各序列有事件的寬度層 × 檔 × 七讀出 × 七種標點。`gained/lost` 的參考固定為該讀出自己的 EWMA。|
|`peaks.csv`|2,940|將上一張按資料集彙總。優先比較 H 的 `local`、`ewma`、`raw`。|

`manifest.json` 記錄來源 ZIP、原輸入與程式雜湊、環境、實際列數和 `COMPLETE`。`SHA256SUMS` 校驗表格和清單。外層 `hl_cpu.zip.sha256` 校驗整包。若要自行查看結果，可在輸出目錄執行以下唯讀查詢。

```bash
cd "${OUT:-$HOME/explore_2612/S12_HL_CPU_1219}"
sha256sum -c hl_cpu.zip.sha256
unzip -p hl_cpu.zip contrasts.csv | awk -F, 'NR==1 || ($1=="ALL" && $2=="HL")'
unzip -p hl_cpu.zip diagnostics.csv | head -n 4
```

## 4　程式會如何防止錯誤結果

- [入口](run.py)核對前輪程式、ZIP、盤點、評估器和標註程式雜湊。逐條讀取快取，核對 ZIP 記錄與收據 SHA、長度、形狀、浮點有效性、L 舊分數雜湊及標註邊界。
- H 的平滑結果與區間須逐項對上作者 `compute_detection_intervals`。所有新臂的配對計數須符合作者 `window_wise_metrics`。舊 L、G、H、S 的每條計數與逐件命中、標點逐列回驗。H 在 0.1 合計 TP/FP/FN 必須是 1,470/1,701/957。
- P 的命中和計數需等於 H。兩個嚴格檔也要對齊 H 的計數。逐警報加回 TP、FP，逐真值加回 FN。每條每檔 RANK 與 HL 保留數相同，HL 標中必在 P 內。P 的標中需與前輪補查法 H + `local` 一致。原 L 標中且 H 標偏的短事件應有 40 件，H 覆蓋其中 28 件。
- 15 筆既有 F1-max 配對比較的點估和區間必須在 1e−10 內重現。成功後才在新目錄打包，重新讀回驗證所有成員，最後寫出外部校驗檔。

### 審查端可單獨重現的部分

從本目錄用 Python 3.12 與 NumPy、pandas、SciPy 執行。這部分不需要原機快取，已含在審查端驗證，不必另外回傳。

```bash
python -B test_cpu.py
tmp=$(mktemp -d)
python -B bounds.py "$tmp/check"
diff -ru bounds "$tmp/check"
```

[test_cpu.py](test_cpu.py)含空預測、空標註、同分、邊界、多對多、篩選、相同數量對照，並以 250 組隨機區間對照最大配對解。加上 `--upstream /path/to/evaluation_utils.py` 可改用與舊包雜湊相符的作者版本交叉驗證。[bounds.py](bounds.py)僅用上輪公開計數重算理想化試算。PAPER11 真正的新結果要等原機 CPU 完成。
