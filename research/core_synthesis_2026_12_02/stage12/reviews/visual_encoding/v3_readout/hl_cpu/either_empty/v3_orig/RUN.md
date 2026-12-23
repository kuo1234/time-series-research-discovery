# 重現 V3 接原版的 P0 試跑

[結果與解讀](README.md) · [上輪點分來源](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7879620102) · [原版介面](../gpu.py)

本輪在 Linux 跑 CPU。使用完整 repo，從本文所在目錄執行，需保留上層的 `cohort.py`、`external.csv`、`review/`、`visual_encoding/v2/` 和 `stage4/harness/`。Python 3.12.14、torch 2.8.0+cpu、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、Matplotlib 3.10.3。跑圖另需 Noto Sans CJK。使用原始 LF，不要用 `python -O` 關掉驗證。權重約 834 MiB，兩來源兩畫法共 3,512 張影像的末層快取約 2.64 GiB。另預留下載檔與暫存空間。全程不需 OpenCLIP 套件、文字塔、原機私人程式或 B0 分數。

## 1　準備

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
py=$(command -v python3)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
src=https://raw.githubusercontent.com/ZLHe0/VLM4TS/0be0fc57112debc488b646202884547465d4a0fa/src
release=https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-explore-20261219-af5fbf82
curl -fLsS --retry 3 "$src/evaluation/evaluation_utils.py" -o "$work/eu.py"
for f in model_utils clip_vision; do
    curl -fLsS --retry 3 "$src/models/$f.py" -o "$work/$f.py"
done
curl -fLsS --retry 3 "$release/either_empty_points.zip" -o "$work/points.zip"
curl -fLsS --retry 3 https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt -o "$work/model.pt"
data="$work/data"
"$py" -c 'import pathlib,sys; sys.path.insert(0,".."); import cohort; cohort.download(pathlib.Path(sys.argv[1]))' "$data"
```

可用原機 `WORK/data` 內現成的 `public.zip`、`CreditCard.csv`、`GECCO.csv`，以及 `PAPER/upstream/model.pt`，保留原始位元組。若資料伺服器不支援範圍下載，依[上輪操作](../RUN.md)放入完整 `public2.zip` 再執行下載函式。依[清單與產生器](../cohort.py)核對資料。腳本也會檢查評估程式、模型、點分包和原始函式的 SHA-256。只做原版平滑重播時，準備資料、評估程式及點分包即可，省略模型和兩個 models 檔。

## 2　兩來源配對試跑

```bash
trial=("$py" trial.py "$data" "$work/eu.py" "$work/vectors")
sets=(Occupancy Dodgers)
for view in full v3; do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$py" encode.py "$data" "$work/model.pt" "$work/cache" --view "$view" --sets "${sets[@]}"
    "${trial[@]}" extract "$work/cache" --view "$view" --sets "${sets[@]}"
done
"$py" check.py "$data" "$work/cache" "$work"
"${trial[@]}" compare "$work/points.zip" "$work/out" --full "${sets[@]}" --v3 "${sets[@]}"
diff -qr tables "$work/out"
```

- [encode.py](encode.py) 只讀值欄。依序完成整條輸入的圖像編碼後寫入 `.npy` 和 `.sha256`。第一階段以 CPU FP32 跑，每批 16 張，第二階段在 [multiscale.py](multiscale.py) 用 CPU 每批 25 個查詢。可在相同環境及同版本程式重用快取，換環境或程式請用新目錄。`--device cuda` 只切換影像編碼，這次沒有測 CUDA。
- [check.py](check.py) 將首條 Occupancy 41 張 V3 畫面逐像素比對 [v2/operators.py](../../../../v2/operators.py)。另取前 6 窗直接呼叫已校驗的作者函式，核對偶數窗下中位數、遮罩、特徵平均、距離、合成、升採樣與拼接。這是測實作的六窗子例。正式成績用整條序列的記憶。
- [trial.py](trial.py) 的 `compare` 才讀標籤。對每條每個方法將作者評估器與半開區間計數器逐一核對。原版兩種平滑的 60 個來源、方向與門檻組合須與[既存表](../review/tables/fusion_sources.csv)相同。`parity.csv` 列出新整圖多尺度與原機的逐條誤差和三檔區間一致性。重現時先看最大點分差是否小於 0.0001、三檔區間有無差異，再比對統計。同版 CPU 可直接比較 CSV，其他平台的浮點尾數可能不同。
- 只重播原版 618 條時，在上述 `trial` 陣列定義後執行 `"${trial[@]}" compare "$work/points.zip" "$work/only_orig"`。不加 `--v3`、`--full` 就不讀模型輸出。單獨重畫圖解用 `"$py" diagram.py`。

## 3　如需延伸至同批六來源

本次不需補件。要做範圍較大的開發複查，可在新工作目錄將上面 `sets` 改成 `(Occupancy Dodgers Genesis SensorScope CreditCard GECCO)`，兩種畫法都跑。兩份全量快取約 31 GiB，另留至少 10 GiB 給圖、模型與向量，建議 32 GiB 主記憶體。若要加入 576 條合成資料，另加 `stress` 並另備約 46 GiB 快取。擴充範圍後請跳過與本次表格的逐檔 `diff`，改核對共同子集。若有重跑，記下提交、裝置、版本與 `check.py` 摘要，保留 `out/*.csv` 即可。原始序列、權重、逐點標籤、token 和向量留在本機。這些資料已看過標籤，擴充後仍屬開發分析。
