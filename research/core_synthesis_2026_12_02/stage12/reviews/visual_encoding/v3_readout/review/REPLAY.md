# 重播方法與核對範圍

[審查結果](README.md) · [事前計畫](../README.md) · [原機執行紀錄](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7869796980)

## 1. 審查端已執行

從包含本次提交的 repo 進入本目錄。使用 Python 3.12、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3。圖另用 Matplotlib 3.10、Noto Sans CJK。需要 GitHub CLI 及 GNU tar。保留 repo 的舊 O1 標註程式與本目錄的上層計畫，請勿使用 `python -O`。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
tmp=$(mktemp -d)
gh release download s12-explore-20261219-af5fbf82 -R kuo1234/time-series-research-discovery \
    -D "$tmp" -p 'v3_readout.zip*' -p paper_refine.csv -p s12-explore-20261219.tar.gz
(
  cd "$tmp"
  sha256sum -c v3_readout.zip.sha256
  sha256sum -c - <<'SHA'
86bdfbf352e21662bdefcd898c94bc5d4a8ec0654e01d2220150289864f50ac5  v3_readout.zip
87dccfa0251ad5bf35a65b48881e4a1e9b8140c2faca8a4eef7ea92c6a75c742  paper_refine.csv
6874b8360409911071756be35dd899eefa8a61d68dbf6133af88ed397320d28e  s12-explore-20261219.tar.gz
SHA
  tar -xzf s12-explore-20261219.tar.gz
)
python -B review.py "$tmp" "$tmp/check"
python -B peak_probe.py "$tmp/probe" --dev "$tmp"
diff -ru tables "$tmp/check"
diff -ru dev "$tmp/probe"
```

- [verify.py](verify.py) 釘選上傳包及來源清單，驗證 ZIP 共 9 個成員（8 個內容檔加校驗清單）。對照 `c84b724` 的計畫與程式、盤點、釋出版評估器及標註模組雜湊。逐條比對舊 GPU 日誌中的影像、L12、L 點分雜湊，492 條全部相符。重複輸入在新讀出的雜湊也一致。依源表對回 L、B0、ORIG 三個門檻全部計數及原 B0/L 標記資料。核對每件三個門檻、寬度、命中隨門檻收緊不增加、峰值必在命中內、未命中件數等於 FN，舊 FP 三個去向可加回原數。
- [review.py](review.py) 不匯入原彙整程式。從計數與事件旗標重新分組，配對抽樣以 PCG64 種子 20261219 於每組內等量抽序列 10,000 次，所有方法共用抽樣，重新求各組最佳 α。`tables/paired.csv` 數值為 0 至 1 比例及其差，轉成百分點時乘 100。`diagnostic_ci.csv` 的 FP、FN、hit、peak 為 α=0.1 的合計件數差，anchor 不依賴門檻，F1 列另標 α。這些診斷區間、逐一刪組和選臂測試是事後探索，未修正來源相關或多重比較。留出選臂遇平手按 L、G、H、S 順序決定。不同結果表的子集有重疊，不可跨子集加總。
- [peak_probe.py](peak_probe.py) 的 `--dev` 模式只讀公開 V3 局部分數。按原記錄的 cut 清除前綴，再於測試段獨立套論文後處理，使用右開區間。pilot16 依 views 穩定排序對應檔號。`raw16` 限於原警報與原峰 ±16 點交集，`lag` 將峰前移 `floor((span−1)/2)` 並限制在警報內，`symmetric` 取正向與反向 EWMA 均值的峰。這是離線對照，固定偏移也不代表精確去除相位延遲。DEV 只有 L，因此 `local` 和 `raw`（以及各自的 ±16 版）相同。沒有以此測試對 PAPER11 調參。
- [plot.py](plot.py) 在當前目錄以結果表重畫 `summary.png`。表中 F1-max 等同原論文比較，逐件定位只用於解釋錯誤。

## 2. 選用的原機 CPU 補查，尚未取得結果

公開 ZIP 沒有逐點分數。若要把「固定 H 警報，再由 L 標記」直接驗到 PAPER11，可在保留本次快取的 kuo 主機執行下列區塊。需要本次提交的 `v3_readout/` 整個目錄，從其 `review/` 進入。只讀既有 `local/*.npz`、收據、原 ZIP 與原標註，不需重跑模型。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
paper="$HOME/explore_2612/S12_PAPER11"
run="$HOME/explore_2612/S12_V3_READOUT_1219"
out=$(mktemp -d "$HOME/v3-position.XXXXXXXX")
"$HOME/vlm4ts_phase_r/venv/bin/python" -B peak_probe.py "$out/data" --lab "$paper" "$run"
(cd "$out" && tar -czf v3_position.tar.gz data && sha256sum v3_position.tar.gz)
printf '%s\n' "$out/v3_position.tar.gz"
```

程序核對原 ZIP、每條快取 SHA，對 L/G/H/S 的 TP、FP、FN 及每件 hit、峰值逐列回驗。任一不符就停，不會輸出半份表。成功後若要續審，只需 `v3_position.tar.gz` 和 SHA-256，無需傳網格或原始序列。

1. `counts.csv` 另列從已縫合 L/G 點分後混合的 25%、50%、75% 全景比例。`post50` 是混合順序及取整對照，原 H 仍以原機先混再縫合的結果為準。這三個新結果僅供探索。
2. `paired_marks.csv` 與 `peaks.csv` 在每種偵測下固定原有警報，每個警報只留一點。比較 EWMA 峰、自身原始峰、原始 L 峰、兩種限 ±16 搜尋、雙向平滑及固定回移。先看 H 在 α=0.1 的 `local` 與 `ewma`，分開單點、2–60 點及排除 Yahoo 的結果。只改標記無法提高 F1。回傳的是雜湊鍵和計數，沒有原始點位。
