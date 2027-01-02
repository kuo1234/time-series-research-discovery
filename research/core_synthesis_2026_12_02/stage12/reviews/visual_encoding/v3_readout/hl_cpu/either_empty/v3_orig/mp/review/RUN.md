# 重播獨立種子、CPU 抽樣與雙圖對照

[審查結論](README.md) · [主包](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7882823640) · [點分](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7883141794) · [預測摘要](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7882751635)

## 1　主結果及點分分析

從本目錄執行，使用本次提交的完整 repo。保留上層程式的 LF，使用 CPU Python 3.12.14、PyTorch 2.8.0+cpu、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、Matplotlib 3.10.3。勿用 `python -O`。前兩段無需 GPU、權重或真實資料。`gh` 可替換成對公開 release 同名檔的瀏覽器下載。

```bash
set -euo pipefail
umask 077
py=$(command -v python3)
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
w=$(mktemp -d)
repo=kuo1234/time-series-research-discovery
tag=s12-explore-20261219-af5fbf82
gh release download "$tag" -R "$repo" -D "$w" -p 'mp_full*.zip' -p 'mp_full*.zip.sha256'
(cd "$w" && sha256sum -c mp_full.zip.sha256 && sha256sum -c mp_full_points.zip.sha256)
src=https://raw.githubusercontent.com/ZLHe0/VLM4TS/0be0fc57112debc488b646202884547465d4a0fa/src
curl -fLsS --retry 3 "$src/evaluation/evaluation_utils.py" -o "$w/eu.py"
eu="$w/eu.py"
"$py" ../check.py
"$py" verify.py "$w/mp_full.zip" "$eu" --points "$w/mp_full_points.zip" --local "$w/local"
"$py" summarize.py "$w/mp_full.zip" "$w/tables"
diff -qr tables "$w/tables"
```

- `verify.py` 固定核對兩個 ZIP 的 SHA-256、主包 13 檔清單、封存摘要 `5a4db05f95b05b7b1213358ebc9b0028936518ef7ad651883467a5347336e50f`、程式及所有合成輸入。再逐陣列比對雜湊，按作者程式重建 11 張表。整數計數應一致，表格浮點容差 rtol＝1e−8、atol＝1e−9。只驗主包可移除 `--points` 和 `--local`，此時不會重播逐點分數。
- `tables/` 包含主包 11 表及 5 個衍生表。`common_alpha` 以每背景 F1 等權平均，`unique_f1` 每件只算一次且忽略重複警報，`one_to_one` 將重複警報算 FP，`no_clean` 排除正常側。這三欄只做診斷。`by_width` 的 120 點峰值由長事件比較還原。`overlap_bounds` 先按背景和自身峰是否正確分層再算集合界。`f1_components` 分攤計數改變對 F1 的影響。
- 程式輸出放在全新子目錄，避免和封存或先前結果混用。`local` 中的 JSON 是 CPU 依收據重建的讀取索引。

```bash
syn="$w/synthetic"
"$py" explore.py synthetic "$w/local" "$syn"
"$py" lag.py synthetic "$w" "$w/local" "$syn/lag.csv"
"$py" transfer.py synthetic "$w/local" "$syn/fusion"
diff -qr -x parity.csv -x injections.csv -x exposure.csv synthetic "$syn"
```

## 2　可選的原圖與 V3 交叉檢查

本輪已完成。若要從頭重建，依[原版準備](../../RUN.md)與[六來源操作](../RUN.md)核對模型和資料。`model` 指向權重 `8fb26589…facba`，`data` 含 `public.zip`、`CreditCard.csv`、`GECCO.csv`，`points` 指向上一輪 `either_empty_points.zip`。完整快取需另留約 30 GiB 空間。保留第一節的環境與路徑變數。CPU 批次 16，圖像編碼四執行緒，其餘為單執行緒。若已有同版快取可以沿用相同路徑並略過編碼。

```bash
: "${model:?set model}" "${data:?set data}" "${points:?set points}"
spot="$w/spot"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$py" -u spot.py "$model" "$eu" "$spot"
"$py" grid.py "$data" "$eu" "$spot" "$spot" "$w/spotgrids" --spot
"$py" explore.py spot "$spot" "$w/sample" --grids "$w/spotgrids"
"$py" lag.py spot "$data" "$spot" "$w/sample/lag.csv"
"$py" detail.py "$w/local" "$spot" "$syn"
diff -qr sample "$w/sample"
diff -qr synthetic "$syn"

sets=(Genesis GECCO CreditCard SensorScope Occupancy Dodgers)
cache="$w/cache"
vectors="$w/vectors"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$py" -u ../../encode.py "$data" "$model" "$cache" --view v3 --sets "${sets[@]}" --device cpu --batch 16
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$py" -u ../../encode.py "$data" "$model" "$cache" --view full --sets Occupancy Dodgers --device cpu --batch 16
"$py" ../signals.py "$data" "$eu" "$cache" "$vectors"
"$py" ../evaluate.py "$data" "$eu" "$points" "$vectors" "$w/official_real"
"$py" grid.py "$data" "$eu" "$cache" "$vectors" "$w/grids"
"$py" explore.py real "$vectors" "$w/real" --grids "$w/grids" --archive "$points" --data "$data"
"$py" lag.py real "$data" "$vectors" "$w/real/lag.csv"
"$py" transfer.py real "$vectors" "$w/real/fusion" --archive "$points" --data "$data"
"$py" counterpart.py "$eu" "$spot" "$w/sample" "$data" "$points" "$vectors" "$cache" "$w/counterpart.csv"
diff -qr real "$w/real"
diff counterpart.csv "$w/counterpart.csv"
"$py" check_tables.py
"$py" plot.py "$w/results.png"
```

`counterpart.py` 的倒數第二個參數是試跑原圖 token 目錄。若已有獨立於 V3 的原圖快取，單獨填入該目錄即可。`plot.py` 讀同目錄已提交的表，前述 diff 負責比對。平台不同若有末位差異，請先核查區間、峰位置、TP／FP／FN 和事件標中集合，勿覆蓋正式輸出。此處沒有上傳或刪除命令。

## 3　如何讀附表

|輸出|含義|
|---|---|
|`synthetic/`、`sample/`、`real/`|依序為原機全量、CPU 的 24 對、先前真實六來源。`four` 與 `pilot` 為 `six` 的兩個子集。|
|`detectors.csv`、`source_scores.csv`|各 α 的 F1 與次數。F1-max 是先按來源取最高再等權，每檔重複顯示。真實資料完全正常序列數為零，正常者欄位無法估計誤報率。|
|`peaks.csv`、`unions.csv`|固定區間。`gain_M/lost_M` 的基準為同區間內的作者偏移 D 峰。L 為局部 P，G 為全景 P，M_extra 為作者 M 獨中。|
|`fusion/markers.csv`|固定各融合區間。L_only、G_only、M0_only 同時排除另兩路，第三路改為零起算 M₀。`M0_gain_M/lost_M` 比較同段兩種 M。|
|`fusion/contrasts.csv`|對原版與雙向原版分別做完整來源重抽和刪一檢查，包含負結果。|
|`background.csv`、`resolution.csv`|正常側也套用配對的注入位置評估巧合覆蓋。後者按背景、寬度、區間和標點分組。|
|`pair_bootstrap.csv`、`leave_out.csv`|前者每個背景內重抽整對 10,000 次，種子 1232026。後者在其餘來源挑計分法，排除需 token 的 `grid_`，同分依欄名字典序。|
|`parity.csv`、`injections.csv`、`exposure.csv`|CPU 與原機遮罩差、注入事件覆蓋、包含正常側的事件內外預測點數。方波方向為事後分層。|
|`lag.csv`、`counterpart.csv`|分數相對零起算的提前量。另表以有完整原圖快取的子集核對 A、A_cpu、A00、B、B00。|

`explore.py` 的 `+` 表示兩路平滑後各自標準化再求和，`&` 和 `|` 分別取標準化後的逐點最小及最大值，仍需重新定閾。`_both` 將同一點分正反向平滑再平均。`advance16` 讓訊號提前 16 點，`D_delayed16` 是標峰用分數延後 16 點，邊界採最鄰近值。`grid_move_L` 的 L 特指 3×3 大尺度。標峰名稱中的 L 表局部 P，G 表全景 P。`LG_rank` 將兩路平均秩各除序列長再求和，`LGM_0` 則是局部 P、全景 P 和零起算 M 三路各自標準化後求和。候選計分及標點不讀真實寬度。
