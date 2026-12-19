# 重算 PERIOD12 第十二次外審

[審查全文](../CODEX_STAGE12_REVIEW12.md) · [事前計畫](../period12/PLAN.md) · [lab 操作](../period12/RUN.md) · [發布封包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-period12-e420c595)

在 PR #123 分支的 `research/core_synthesis_2026_12_02/stage12/reviews/review12` 目錄操作。重播只用 CPU。這次使用 Linux、Python 3.12、NumPy 1.26.4、OpenBLAS 單執行緒。GitHub CLI 只用來下載資料。先取得下列固定的 Git 提交及 release，再離線執行。雜湊或重播失敗時請保留輸出，勿直接改常數。原輸入的三角函數和 FFT 可能受 NumPy 版本與 CPU 影響。

## 本次封包與事前決策

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=kuo1234/time-series-research-discovery
PIN=9cbc9d9cf9fd858afebd1ecade3e300169ab4493
LOCK=c0e725ce9b01e537d8de30fbd2d29dc9a54d8ef1040c02caa2b03c1a8c533d27
SHA=e420c59548ffa806d1db3328924d50c8ac9b00fc7a522aa987d94d8990f2114b
TMP=$(mktemp -d)
gh release download s12-period12-e420c595 --repo "$REPO" --dir "$TMP"
bash ../period12/stage12.sh "$PIN" "$TMP/src"
(
    cd "$TMP"
    sha256sum -c period12.sha256
    python -B src/summary12.py period12.npz "$PIN" "$LOCK" "$SHA" --verify-inputs > summary12.json
    sha256sum summary12.json
)
```

預期 `summary12.json` 的 SHA-256 為 `1400033d77131176ab762f4c250e8ed4db4a5ebaefe0237f4cc4f26e0c31f252`。`--verify-inputs` 逐條重建 4,800 點訊號並核對雙精度位元組。若異機只成功執行移除此選項的重播，請明記未驗輸入。

## 獨立讀法、診斷與圖表

```bash
OUT="$TMP/out"
python -B -m unittest -v
python -B audit.py "$TMP" "$OUT"
python -B chart.py "$OUT"
diff -qr -x history.csv tables "$OUT"
```

[replay.py](replay.py) 固定收件指紋，自行以 Gram 矩陣、正規方程和偽逆重建三段候選、交替係數、投票及全部分工。它不匯入封存的預測程式。先查條件數、核對 195,840 個值，再由 [audit.py](audit.py) 核對配對、分母、各正式欄位的計數、兩項區塊差與區間及判定。`variants.py` 的讀出只收曲線和由曲線計算的資料。`diagnostics.py` 包含用真值診斷的實驗，只可在評估端執行。單元測試另查選峰、三段門檻、300 邊界、容差、回歸尺度與跨折隔離。

## 選跑已曝光資料回測

```bash
REV=0279193d2eac42b80125848b923ff4360c9ab2a3
S12=research/core_synthesis_2026_12_02/stage12
git fetch --no-tags origin research/core-synthesis-2026-12-02
mkdir -p "$TMP/history" "$TMP/ludb"
git -C "$(git rev-parse --show-toplevel)" archive "$REV" "$S12/S12_R/PERIOD8" "$S12/S12_R/PERIOD9" | tar -xf - -C "$TMP/history"
gh release download s12-period10-ludb-d664afb2 --repo "$REPO" --dir "$TMP/ludb" --pattern 'period10-*.zip'
gh release download s12-period11-e6829a7d --repo "$REPO" --dir "$TMP" --pattern period11.npz
python -B history.py "$TMP" "$TMP/period11.npz" "$TMP/history/$S12/S12_R" "$TMP/ludb" "$OUT"
diff -qr tables "$OUT"
```

[history.py](history.py) 沿用[第十次外審](../review10/period_audit.py)的歷史檔案驗證，以及[第十一次外審](../review11/portable.py)的名冊捨入處理，另查兩輪輸入雜湊、視圖和雜訊子種子交集。LUDB 1.0.1 衍生資料來自 Kalyakulina 等人、PhysioNet、ODC-By 1.0，[資料 DOI](https://doi.org/10.13026/eegm-h675)。只匯出群組計數。

## 表格索引

|表|讀法|
|---|---|
|[locked](tables/locked.csv) · [contrasts](tables/contrasts.csv) · [subgroups](tables/subgroups.csv)|51 欄的命中、錯誤、誤開與多義作答。D2/5/10 指容差。比較方向一律為 candidate 相對 ref。subgroups 的細分只用 D。|
|[pairs](tables/pairs.csv) · [credit](tables/credit.csv)|兩種讀法各 120 對。某 N6 漏件若有 k 個助手答對，各分 1/k。空白為不適用。|
|[matched](tables/matched.csv) · [圖](tables/paired.svg)|每個 a 同自己的 a=0 作對照。兩邊都命中才算 `both_correct`。末欄只計短題明確誤翻倍、長題正確。|
|[cases](tables/cases.csv)|封包從 0 算的列號。列出 N6.new 或 dual 在 D、真半週期、sharp 的漏件，以及 N6.new 或 N12.new 誤開的負例。Q1/Q3 為二次背景的兩個交替分數，L1/L3 為線性背景。|
|[geometry](tables/geometry.csv) · [crop](tables/crop.csv) · [carrier](tables/carrier.csv)|按估得的 b 分帶。inflation 為單位範數設計矩陣之偽逆對應列的長度。crop 只裁剪末段回歸的延遲範圍，first 與 both 分別要求第一項或兩項。carrier 的 observed 取原 b，其餘以真值構造，單獨檢查分數，故意不裁至 300。|
|[ablation](tables/ablation.csv) · [variants](tables/variants.csv) · [negative](tables/negative.csv)|事後規則及掃描，gain/loss 相對凍結 N6。負例差相對 N12.new，區間為區塊重抽次數差，末欄為重抽差 ≤0 的比例。|
|[frontier](tables/frontier.csv) · [rejects](tables/rejects.csv)|固定 two_odd，每個視圖在 .10… .80 間每 .01 掃一次支持門檻，依誤開預算選 D 最高，同分取低門檻。拒答表只在舊 N6 拒答時試填裸候選，新增數另計。均為事後診斷。|
|[folds](tables/folds.csv) · [probe](tables/probe.csv) · [history](tables/history.csv)|8 折區塊選規則、8 折監督讀出診斷及已曝光歷史回測。probe 的低誤開操作點用全部留出分數事後定，無部署效力。|

`variants.csv` 的 `fit_d_r_k_kind` 依序為背景次數、預差分係數、整數諧波數及使用第一項或兩項平均。`long_b_c` 表示改讀起點與第三諧波門檻。`first_odd` / `third_odd` / `both_odd` 指在長候選改用指定表示的哪個回歸分數。`gate_carrier` 只查基頻，`gate_any` 查前四個諧波中最強者。`slope_j_c` 加入 j 個頻偏項且第三諧波門檻為 c。`hp` 和 `Q` 只改該路徑的最低支持度或最低 R²，皆搭配 two_odd。表中列數包含重複或等價的設定。
