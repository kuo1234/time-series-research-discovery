# 2026-12-19 探索包 CPU 重算與驗收

[回審查結果](README.md) · 只讀已曝光資料。前兩節是審查端已執行的核對。第三節的選用測試需要原 PAPER11 主機的本地點分與既有評估環境。兩者互不依賴。

## 1. 取得本次分析的輸入

在本目錄執行。需要 Python 3.12、NumPy、pandas、SciPy、Matplotlib、GNU tar、sha256sum、GitHub CLI。重播使用 NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3。不要使用 `python -O`。分數包 v1 也含舊 DEV 原始資料，只需取出分數目錄。以下在新的私有工作目錄執行，保留原下載，不要推入 Git。

```bash
set -euo pipefail
umask 077
code=$PWD
work=$(mktemp -d "$HOME/v4-review.XXXXXXXX")
echo "$work"
cd "$work"
repo=kuo1234/time-series-research-discovery
gh release download s12-explore-20261219-af5fbf82 -R "$repo" -p '*.tar.gz'
gh release download s12-recompute-pack-v1-b31de296 -R "$repo" -p '*.tar.gz'
gh release download s12-recompute-pack-v2-3820d1e5 -R "$repo" -p '*.tar.gz'
gh release download s12-period12-e420c595 -R "$repo" -p period12.npz
sha256sum -c - <<'SHA'
6874b8360409911071756be35dd899eefa8a61d68dbf6133af88ed397320d28e  s12-explore-20261219.tar.gz
1fa693a6ffa7751f51650bc1ba97d2fa0da2dd27ee9b20947e6ab8582aae7607  stage12_pack_20261218_v1.tar.gz
6677601f5784480d2ff230b2538165778c21ff8b2d73ca18a6c51cf59154c7d9  stage12_pack_20261218_v2.tar.gz
e420c59548ffa806d1db3328924d50c8ac9b00fc7a522aa987d94d8990f2114b  period12.npz
SHA
tar -xzf s12-explore-20261219.tar.gz
tar --warning=no-unknown-keyword -xzf stage12_pack_20261218_v1.tar.gz stage12_pack_20261218/e0_scores/
tar --warning=no-unknown-keyword -xzf stage12_pack_20261218_v2.tar.gz stage12_pack_20261218_v2/owner_v2/e1/
(cd pack_explore_20261219 && sha256sum --quiet -c SHA256SUMS)
cd "$code"
```

使用本次審查提交的 repo，保留 [S12_R/R01](../../../S12_R/R01)、[S12_TAXONOMY](../../../S12_TAXONOMY)、[舊 O1 結果](../../../../../vlm4ts_o1_temporal_scale) 和 PERIOD12 的 reader12、reader11、alternatives、independent。根清單 SHA-256 應為 `76aa7ffde84429285696738d681f1d81e8b8540258bf00da514fd8ed3a16852e`。使用探索包根清單，內層舊清單有四個檔案在發布時已遮蔽路徑。

## 2. 重算

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
mkdir "$work/out"
for job in replay pilot local refine controls paper probe examples
do
    python -Bu "$job.py" "$work" "$work/out" > "$work/$job.log"
done
```

|程式|可比對的提交檔|檢查內容|
|---|---|---|
|[replay.py](replay.py)|[rank_summary](tables/rank_summary.csv)|原 B0 點分與 559 條的名冊、窗、命中、成本、分層、同時帶。`_g0` 是間距零，與正式 G0 階段無關。`_cap` 為事後逐 ID 回退|
|[pilot.py](pilot.py)|[pilot_summary](tables/pilot_summary.csv)|16 及 40 分開。每 ID 內按事件平均。AP、U、R、正常高分負擔在該分層包含的 ID 上取整條測試段，不是為該長度重標記的 AP|
|[local.py](local.py)|[radius](tables/radius.csv)|真值附近峰距、平手、相位對照。lift 為虛擬峰距減真峰距，在配對可用事件內聚合|
|[refine.py](refine.py)|[refinement](tables/refinement.csv)|不使用真值選峰。`restricted=False` 為全事件，True 僅已入窗事件。首要看全事件|
|[controls.py](controls.py)|[geometry](tables/geometry.csv)、[pressure](tables/pressure.csv)、[overlap](tables/overlap.csv)、[逐組](tables/overlap_by_dataset.csv)|平移、外側峰、三個間距、移除已知 DEV 相符。overlap 中 `mid_B0` 為 B0−ORIG、`mid_V4` 為 V4−B0、`mid_B0+excess` 為同一 B0 的重排增量|
|[paper.py](paper.py)|[paper_sensitivity](tables/paper_sensitivity.csv)|33 個歷史計數組、ORIG 原有 VUS、論文彙總與配對重抽、去重、家族、原成本回退。F1、VUS、召回差為 pp，U 和 R 為每序列平均點和段，保留原單位|
|[probe.py](probe.py)|[period_pairs](tables/period_pairs.csv)|183×10 逐值重播。負例成功指拒答，配對列的 win 指第二個方法多答對。例間共享區塊，McNemar 值僅供查表，不能當獨立樣本證據|
|[examples.py](examples.py)|[案例圖](cases.png)|重建 #558、#530 已曝光 V4 分數與兩種間距下的選窗|

完整輸出另含逐 ID、逐事件診斷，只在本機產生。主要驗收點為 `replay` 的 3,913 列與逐事件一致、`paper` 的 455 和 156 個配對區間、`probe` 的 1,830 個答案。數值環境相同時可逐檔 `cmp`。不同 BLAS、分位數或 CSV 格式版本須先分辨是否只有浮點末位。

RANK 按組名排序重抽，試跑按 ID 排序重抽。PCG64 seed 202712161000，10,000 次，線性百分位。原 PAPER11 使用 PCG64 seed 20261219，按 inventory 首次出現的組序和原列序，逐組配對等量重抽後按原設計重新取最大 F1。overlap 分析改為有效序列、組內序列名排序，不混入無事件 ID，點估計一致但全體區間末位可異。原表引用 paper.py。已知配對取自原 matches.csv，未從原始波形再做身份確認。

## 3. 選用 CPU 補查，不必續跑正式 V4

**目的。** 試跑只有 8 條含單點事件，精確標記增益集中在 Yahoo。若 kuo 仍留有 `~/explore_2612/S12_PAPER11/points/*.npz`、原資料及工作目錄內的評估程式，可用 [paper_refine.py](paper_refine.py) 重做同一個無真值選點對照。在外審環境只測過人工資料、空事件及實際 random40 的共用選峰邏輯。未連接原機，也未跑這 492 條。

在 kuo 取出本審查版本的本目錄後執行，沿用原 PAPER11 既有 Python 及本機程式。找不到任何舊檔就先保留錯誤，不必重新訓練或編碼。下列操作只新增 `paper_refine.csv`，同名檔存在時會停止。

```bash
set -euo pipefail
code=$PWD
cd "$HOME/explore_2612/S12_PAPER11"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/pin" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
"$HOME/vlm4ts_phase_r/venv/bin/python" -Bu "$code/paper_refine.py"
sha256sum paper_refine.csv
```

每條核 B0/V3/V4 點分 SHA、原始標註長度和件數、mean／excess 入選窗及順序。每個 B0 選窗取一個初始峰，V3/V4 只可在左右 16 點且原窗內移動。`events` 是該寬度件數，`seen` 是與入選窗相交的件數，`exact` 是標記進入事件，`near` 是標記離事件 ≤4 點。按事件去重，未進窗一律未中，無該類事件的 ID 以零分母記錄。one、two60 是互斥分層，short 是兩者合併。不可把三列加總。

若補做，請只回傳 **`paper_refine.csv` 和 SHA-256**。預計 492 × 2 種固定選窗 × 3 種標記 × 3 種事件範圍 = 8,856 列。欄位只有序列名雜湊、資料集、相符旗標、方法與計數。無需原始時間序列、標籤、輸入圖或 token。
