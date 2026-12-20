# 重現與回傳

[固定計畫](PLAN.md) · [四組程式](signals.py) · [評估](evaluate.py) · [新種子操作](lab.py)

**這四個真實來源不需要原機補檔。** 下文第 1 節說明如何複查。第 2 節是想再回答「純正常會不會發報、真實單點太少時定位是否真的靠局部 P」才需要的原機任務。不要把合成結果併入真實四來源。若目標是新領域泛化，請直接看第 3 節。

## 0　程式和環境

使用 PR 留言中**含本套程式**的完整提交，保留原始 LF。可用以下方式取完整程式，在原 repo 的工作樹執行。先比較印出的 SHA 與留言，若 PR 已前進請將 rev 指定為留言中的完整提交。

```bash
set -euo pipefail
umask 077
git fetch --no-tags https://github.com/kuo1234/time-series-research-discovery.git refs/pull/123/head
rev=$(git rev-parse FETCH_HEAD)
printf '%s\n' "$rev"
code=$(mktemp -d "$HOME/mp-code.XXXXXXXX")
git -C "$(git rev-parse --show-toplevel)" archive "$rev" research/core_synthesis_2026_12_02 | tar -xf - -C "$code"
cd "$code/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/vlm4ts_phase_r/venv/bin/python"
model="$HOME/explore_2612/S12_PAPER11/upstream/model.pt"
eu="$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py"
"$py" check.py
sha256sum "$model" "$eu"
```

CPU 複查用 Python 3.12.14、PyTorch 2.8.0+cpu、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、Matplotlib 3.10.3。原機可沿用相容環境，確保 Python ≥3.11，勿用 `-O`。如果環境不同，請先比對流程測試。權重 SHA-256 必須為 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`，評估器為 `1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`。檔案不齊可依[上輪重播文件](../RUN.md)取得。模型只讀，腳本不連網、不上傳。不要修改已封存的舊目錄。

## 1　真實資料複查，已跑過的部分可略過

如果在全新的環境，先依[前次的準備段落](../RUN.md)下載並核對資料、權重、作者評估器和原版點分包，設定 `py`、`model`、`eu`、`data`、`points` 的實際路徑。若沿用原機，`data` 為上一輪 `WORK/data`，包含 `public.zip`、`CreditCard.csv`、`GECCO.csv`。`points` 請用[已回傳的 ZIP](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7879620102)原檔，不要重打包。A 只取經核對的 `ORIG` 陣列。B、C、D 共用 V3 末層，不需再跑整圖。完整 V3 快取約 15.54 GiB，加上模型、向量及輸入建議本機空間 24 GiB 以上，記憶體 32 GiB。

```bash
data="$HOME/explore_2612/S12_EITHER_EMPTY_1220/data"
points="$HOME/explore_2612/S12_EITHER_EMPTY_1220/either_empty_points.zip"
work=$(mktemp -d "$HOME/mp-real.XXXXXXXX")
sets=(Genesis GECCO CreditCard SensorScope Occupancy Dodgers)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$py" -u ../encode.py "$data" "$model" "$work/cache" --view v3 --sets "${sets[@]}" --device cpu --batch 16
"$py" -u signals.py "$data" "$eu" "$work/cache" "$work/vectors"
"$py" evaluate.py "$data" "$eu" "$points" "$work/vectors" "$work/tables"
"$py" phase.py "$data" "$eu" "$work/vectors" "$work/tables/phase.csv"
diff -qr tables "$work/tables"
```

- `check.py` 在不讀標籤的情況下測 225 個位置、8 種索引、原程式回投及分數平移，另以 1,024 對短遮罩窮舉檢查「一段一點」配對上限。
- 既有 V3 的 `{key}_v3.npy` 及同名 `.sha256` 可在**同一設定**下續用。快取檔名只有序列代碼，若換編碼程式、裝置或權重，請另開工作目錄。`signals.py --available` 可在其他通道仍編碼時處理已完成項目。`evaluate.py` 預設要求全量，`--sets Genesis` 這類子集會標為 `partial`，不可充當完整結果。
- `evaluate.py` 核對輸入雜湊、點分包和各陣列摘要，三檔逐條交叉驗算作者程式、閉區間與半開區間。另核對先前 11 條九種讀法和其餘 31 條原版的固定檔通道計數、逐來源三檔以及 D 的標點表。CPU 同版可比對 CSV。裝置或數值庫變更可造成細小浮點差異，若區間或標點改變，請另列差異，不可直接覆蓋原結果。
- `phase.py` 是事後的時移診斷。僅將拼接後 D000 向前或向後挪 16 點，邊界以最近端值補齊，再照原單向判定。這個對照沒有改動正式四組。

## 2　原機可選驗證，獨立種子、正常對照及短事件

### 2.1 驗證設計

使用[同一個合成資料產生器](../../cohort.py)，改用獨立種子 2026122002，另設流程測試種子 2026122001。對照上輪為 61987123。每對共用同一條背景，一條不加事件，另一條注入一個事件。四種背景為正弦、方波、變頻及自迴歸。長度 1,440、2,880、5,760。每一背景和長度有 24 對，事件寬度 1、2、8、24、60、120 點各四次，分別正負 2 倍與 4 倍背景標準差。每個寬度共 48 對，總計 **288 對、576 條、兩種畫法共 61,056 個視窗**。採新的序列和配對代碼。舊快取不可混用。

每條單獨建立記憶。預測階段產生器能產生標籤，但編碼與計分函式只接收輸入值、長度和代碼。標籤不參與增益估算、權重或閾值選擇。封存時記錄所有路徑的向量摘要及程式版本，再開另一個程序核對並評分。這是流程隔離，非保密盲測。獨立種子可檢查這四種背景內的重現性，對真實新領域仍無法作結論。

### 2.2 執行

建議使用原機 CUDA 模型環境，若沒有 CUDA 改 `device=cpu`。僅編碼放到 GPU，距離與回投使用 CPU。每條序列的兩份 token 在完成計分後清理，保留全部點分約 370 MiB。除現有權重外先預留 3 GiB 工作空間。程序不更動既有排程或 CUDA 裝置選擇。先跑流程測試，輸出為一對 1,440 點資料，含 84 個視窗。CPU 曾實跑流程測試，GPU 仍需在原機核對。

```bash
device=cuda
root=$(mktemp -d "$HOME/mp-validation.XXXXXXXX")
printf '%s\n' "$root"
"$py" -u lab.py "$root/smoke" "$eu" predict "$model" --mode smoke --device "$device" --batch 16 | tee "$root/smoke.log"
smoke_sha=$(awk '/^smoke sealed 2 / {print $4}' "$root/smoke.log")
"$py" lab.py "$root/smoke" "$eu" evaluate "$smoke_sha"
(cd "$root/smoke" && sha256sum -c SHA256SUMS && sha256sum -c mp_smoke.zip.sha256)
```

測試成功後，正式跑一次。不要以流程測試的數字改參數。

```bash
"$py" -u lab.py "$root/full" "$eu" predict "$model" --mode full --device "$device" --batch 16 | tee "$root/predict.log"
full_sha=$(awk '/^full sealed 576 / {print $4}' "$root/predict.log")
printf 'prediction seal %s\n' "$full_sha"
```

記下提交 SHA、裝置及這行 64 位摘要。可以在 PR 先貼此摘要以提供外部時間紀錄，無需等待回覆。未封存前若中斷，同機同版可用相同 `root` 與設定重跑 predict，已完成的項目先核摘要。封存後 predict 會拒絕重寫。不同版本或改批次請用新工作目錄。若另開 shell，先恢復變數，包括先前記下的 `full_sha`。驗證時從已記錄的值讀取摘要。

```bash
"$py" lab.py "$root/full" "$eu" evaluate "$full_sha"
(cd "$root/full" && sha256sum -c SHA256SUMS && sha256sum -c mp_full.zip.sha256)
```

### 2.3 回傳和驗收

- 正式成功只需 **`mp_full.zip`、`mp_full.zip.sha256`**，另附提交 SHA、裝置、預測摘要及有無中斷。ZIP 包含 `config.json`、`seal.json`、`SHA256SUMS` 與 11 份 CSV。請保留 `local/`，不需上傳。封存內含版本與裝置型號，不含私人路徑、原始序列、模型、標籤或逐點分數。
- 若失敗，回傳失敗階段、最後一個代碼、去掉私人路徑的錯誤訊息及可用的摘要。檔案不完整就不作正式比較。請勿把 `mp_smoke.zip` 當正式結果。
- 驗收要點為每種背景 72 對、每種寬度 48 對、全程 D111 與 D 逐點一致、A/B/C/D 三檔都能核對。`duration.csv` 依長度、寬度和有無注入分組。固定 α=0.1 比較純正常 FP 及至少一個 FP 的序列數，另列每一寬度的相異事件覆蓋和標中。F1-max 按背景分組，含正常和注入兩側。若正常總 FP 降低，但全部正常序列仍發報，務必並列。若最佳檔 F1 提升但固定檔短覆蓋或精確標中退步，保留取捨。
- 定位驗收依[固定計畫](PLAN.md)的同段換峰。應先看每類事件被覆蓋數與可達上限，再看局部 P 和錯位 P 的差。不可用標點變好宣稱 F1 提升。

## 3　若要投稿主張跨資料泛化

另外保留未用來比較或設計的真實來源，事先列出資料版本、取得與分享許可、通道選取、標籤定義、單點／短／長事件支援情況和純正常序列。先鎖定一個主比較與同版程式，再封存預測、最後才評分。請勿把本次六組或新種子合成包改名為獨立真實測試。此步尚未指定來源或執行，不需要先傳原始資料。
