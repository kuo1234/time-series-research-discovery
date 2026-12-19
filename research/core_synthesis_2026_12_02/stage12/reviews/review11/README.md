# 重播 PERIOD11 與第十一次外審

[審查全文](../CODEX_STAGE12_REVIEW11.md) · [原計畫](../period11/PLAN.md) · [原版重播](../period11/RUN.md) · [資料](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-period11-e6829a7d)

## 只核對官方結果

在 PR #123 分支的 `research/core_synthesis_2026_12_02/stage12/reviews/review11` 目錄操作。保留相鄰 `period11` 原檔。Python 3.12 加 NumPy 即可。建議用 NumPy 1.26.4 做跨機輸入核對。本機 2.2.6 和 2.3.5 也可從曲線重播。以下 shell 範例用 GitHub CLI 下載，重播本身離線且不使用 GPU。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
REPO=kuo1234/time-series-research-discovery
TMP=$(mktemp -d)
gh release download s12-period11-e6829a7d --repo "$REPO" --dir "$TMP"
PACK="$TMP/period11.npz"
(cd "$TMP" && sha256sum -c period11.sha256)
python -B -m unittest -v
python -B portable.py "$PACK" > "$TMP/summary11.json"
sha256sum "$TMP/summary11.json"
```

預期摘要為 `052f9a6de6e065d7424dd55aab6727248c7dfecfe0b36e8f2fc12f1ee3823e6a`。這個工具固定發布 SHA 和 PIN，接受原名冊與精確重現的單次捨入變體，轉回原始名冊後才交給凍結版核對。`python -B portable.py "$PACK" --verify-inputs` 另檢查每條合成序列的位元組。異機三角函數或 FFT 若不同，嚴格模式仍會停判。工具不會用近似容差跳過雜湊檢查。

## 從封包重建外審表

```bash
OUT="$TMP/out"
python -B explore.py "$PACK" "$OUT"
python -B reconcile.py "$PACK" "$OUT"
python -B matrix.py "$OUT"
diff -qr -x exposed.csv tables "$OUT"
```

只需原法與 A–D 診斷時可單獨跑 `python -B study.py "$PACK" "$TMP/basic"`。完整探索已包含該步驟。[independent.py](independent.py) 從相似度以 SVD 獨立重算 H、Q、首峰、替補與投票，與發布的 190,080 個值比對。H 使用四分之一點候選的整數子集。計算診斷差距時才使用真值。

若還要重建 `exposed.csv`，以以下指令替代上面的 `explore.py` 那一行，接著照跑 `reconcile.py`、`matrix.py` 和 `diff -qr tables "$OUT"`。歷史資料沿用[第十次外審](../review10/README.md)的檔案與雜湊檢查，LUDB 1.0.1 衍生包出自 Kalyakulina 等人、PhysioNet、ODC-By 1.0，[資料 DOI](https://doi.org/10.13026/eegm-h675)。只輸出群組統計。

```bash
REV=0279193d2eac42b80125848b923ff4360c9ab2a3
S12=research/core_synthesis_2026_12_02/stage12
git fetch --no-tags origin research/core-synthesis-2026-12-02
mkdir -p "$TMP/history" "$TMP/ludb"
git -C "$(git rev-parse --show-toplevel)" archive "$REV" "$S12/S12_R/PERIOD8" "$S12/S12_R/PERIOD9" | tar -xf - -C "$TMP/history"
gh release download s12-period10-ludb-d664afb2 --repo "$REPO" --dir "$TMP/ludb" --pattern 'period10-*.zip'
python -B explore.py "$PACK" "$OUT" --history "$TMP/history/$S12/S12_R" "$TMP/ludb"
```

## 表格怎麼看

|檔案|解讀|
|---|---|
|[official](tables/official.csv)、[blocks](tables/blocks.csv)、[changes](tables/changes.csv)|D2/5/10 是穩定組命中條數。gain、loss、區間預設相對 N12.QD。changes 的 index 從零起，含 Nmix 改答或 N6 與 N12 正確性不同的穩定列|
|[A](tables/A.csv)、[B](tables/B.csv)、[C](tables/C.csv)|A 三數為 H、Q、QD 命中，兩數為得 / 失。B 的 P 是生成參數，0 係數真值減半，R² 差仍比較生成 P 與 P/2。from06 計從 .60 正確改為半週期，係數 0 請看 double。C 為配對差的合計|
|[gates](tables/gates.csv)、[gate_relax](tables/gate_relax.csv)、[weak_long](tables/weak_long.csv)、[slices](tables/slices.csv)|拒答依先分數再同意排序。conflict_all 包含未過分數。R² 差只統計兩側有候選者。多義與負例不評正確性|
|[比較](tables/comparisons.csv)、[原配對](tables/pairs_QD.csv)、[新配對](tables/pairs_new.csv)、[圖](tables/pairs.svg)|左方法相對右方法。coverage 內 unique 和聯集按 X、N、全部分開，vs6、vs12 固定指 N6、N12。全體區間用 32 個配對區塊，探索只供描述|
|[ablation](tables/ablation.csv)、[selected](tables/selected.csv)、[逐折範例](tables/folds_tune_N6.csv)|full 使用全量選擇，held 為留塊拼接。excluded=none 是全量。A–C 不共用 D 的分塊，held 留白。訓練折預算等於該折 N12.QD 的誤開次數|
|[new](tables/new.csv)、[steps](tables/steps.csv)、[sweep](tables/sweep.csv)、[errors](tables/errors.csv)|新讀法為 top_h0.55_odd6。top 取第一合格峰頂，h 是三段共同峰，odd 檢查兩輪交替。單獨 odd 數字為原 Q 精修後接首峰再查交替。trend 以部分 R² 取代 Q，fill 僅補拒答。errors 限穩定漏件及負例誤開|
|[roles](tables/roles.csv)、[reconcile](tables/reconcile.csv)、[misses11](tables/misses11.csv)|斜線依序表示精修、共同峰、交替判別用哪層。votes 後接所需同意票數。直線代表拒答接力。cycles 是最大延遲 600 除以 N12 估值的上限|
|[exposed](tables/exposed.csv)|只有已曝光的 N12。other 計穩定與負例以外的作答數。LUDB 沒有指定負例，分母為 0|

[alternatives.decode](alternatives.py) 接受單一表示形狀 `[n,3,144]` 的視覺相似度，三段依序為全、左、右，延遲 28 至 600，間距 4。可單條呼叫。所有調參、換層、形狀限制和舊資料重算均屬事後研究。
