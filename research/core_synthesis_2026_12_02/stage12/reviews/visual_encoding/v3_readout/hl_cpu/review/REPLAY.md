# HL 回審的核對、重播與證據限制

[回審結論](README.md) · [原機規則](../rules.py) · [前輪 V3 審查](../../review/README.md) · [原機執行留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7870410573)

## 來源與重播

檢查的是 PR #123 的 `0faebec86efe5fad96bde6bbea1dedda2f96f669`。本次只在其下新增 `hl_cpu/review/`。從包含這份審查的 repo 中進入本目錄，保留上層目錄，包括 `v3_readout/` 的程式及 `visual_encoding/v3_paper11/tables/paper_check.csv`。審查端使用 Python 3.12.14、NumPy 2.2.6、pandas 2.2.3。上輪自測另需 SciPy 1.15.3，繪圖使用 Matplotlib 3.10.3 和 Noto Sans CJK。GitHub CLI 下載後即可離線執行。請勿使用 `python -O`。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
tmp=$(mktemp -d)
gh release download s12-explore-20261219-af5fbf82 -R kuo1234/time-series-research-discovery \
    -D "$tmp" -p 'hl_cpu.zip*' -p 'v3_readout.zip*' -p s12-explore-20261219.tar.gz
(
  cd "$tmp"
  sha256sum -c hl_cpu.zip.sha256
  sha256sum -c v3_readout.zip.sha256
)
python -B ../test_cpu.py
python -Bu review.py "$tmp" "$tmp/result"
diff -ru tables "$tmp/result"
(
  cd "$tmp"
  ln -s result tables
)
here=$PWD
(cd "$tmp" && python -B "$here/plot.py")
```

最後的圖在 `$tmp/tradeoff.png`。不同字型和套件版本可能造成繪圖或小數末位差異。重播程式只讀取既有實驗檔，輸出請使用新目錄。

|輸入|固定 SHA-256|
|---|---|
|`hl_cpu.zip`|`c86892e61b3430a52074069e99ebe0eeb2dff0fda2c8832dbdc8d88a1d3186e8`|
|`v3_readout.zip`|`86bdfbf352e21662bdefcd898c94bc5d4a8ec0654e01d2220150289864f50ac5`|
|`s12-explore-20261219.tar.gz`|`6874b8360409911071756be35dd899eefa8a61d68dbf6133af88ed397320d28e`|

## 哪些數字能直接重算

- [audit.py](audit.py) 核對兩個 ZIP 的外部與內部校驗、成員與完整列數、版本清單、歷次腳本與原盤點 SHA。從舊包對齊 L、G、H、S、B0、ORIG 三檔全部計數與四種讀出的事件旗標，檢查 492 條、2,349 件、22,140 列序列計數、7,047 列事件、3,862 列警報。用警報的相交對數重算 TP、零相交重算 FP、事件未覆蓋重算 FN。逐臂重建每組最佳 α、事件轉換及七種標點彙總，確認 P 等於 H、post50 和 H 計數與標點彙總一致、RANK 與 HL 同量、嚴格檔全部保留。
- [review.py](review.py) 從盤點順序以 PCG64 種子 20261219 於各組內等量有放回抽序列 10,000 次，抽樣權重由每次序列出現次數另算，每次重新合計計數並取三檔最大值。逐列核對新包 126 筆 F1 比較與 39 筆診斷至 1e−10。`paired.csv` 的 `max` 為逐組選檔、`fixed` 為 0.1，分數及差是比例，轉百分點乘 100。`diagnostics.csv` 為 0.1 的件數或配對數差。精確率分母為零時留空，`fixed.csv` 的 groups 列出有效組數。
- **62.54% 方案可直接驗算。** 在 0.1 逐警報取 `HL OR HH`。若此序列沒有任何保留，就用 P。保留警報的 `pairs` 相加為 TP，零相交個數為 FP。逐件 `hit` 與 `peak` 對兩欄各自取 OR，回退的序列直接取 P 欄。兩邊標記同為區間內 L 原峰，所以可直接聯集。最後兩檔沿用 H 計數。這條路徑沒有使用任何推測的座標，與下方區間重建、分格枚舉的結果一致。各臂按警報聯集，直接相加兩臂的總計會重複計算。
- `sensitivity.csv` 依舊盤點的 input_sha 檢查 488 種輸入，做只取第一條、最後一條或整群移除，另移除 `matches.csv` 中已知與開發資料重疊的 71 條。所有敏感度分析都重選各方法的每組最佳 α。完整樣本仍是主結果。

## 沒有時間座標時能推到哪一步

[ledger.py](ledger.py) 只在計分階段檢查相交關係。真值和 H 警報各自按時間排序且內部不重疊。一個警報相交的真值必為連續序號，相鄰有命中的警報至多重複前者的最後一件真值。由總配對數減不同被覆蓋真值數，列出所有可能的重複邊界，再用短配對數、各臂的 hit、標點、單點真值不可被重複覆蓋和每段最多一個標點等限制排除不合情況。保留所有符合必要條件的解，檢查每個範圍的最大匹配件數。這能檢查表格相容性，不能還原真實時間位置。

- 0.1 時 487 條只有一組相容的相交與 L 標點配對，3 條有兩組、2 條有三組。0.01 時 489 條唯一，0.001 時 492 條唯一。[相容解數](tables/ambiguity.csv)按序列與門檻分開計算。
- [sweep.py](sweep.py) 把弱 H 的 11 個有觀測格子編為位元，每筆真值以跟它相交、或標在裡面的警報類型集合決定是否命中。每種保留規則對集合做交集判斷，TP 與 FP 則獨立依格子加總。逐序列驗證所有相容解對每個規則的覆蓋與精確標中分層計數一致，再試「會刪光時還原 H」。強 H 全程保留。`cells.csv` 的 bit 由 0 起算，`policy` 是各選中格的 `2^bit` 加總，`cells` 是格號清單。`monotone` 指同一寬度若已保留較弱支持，更強的支持也必須保留。`fallback_*` 表均有清空還原。編號 1910 對應任一支持，2038 再保留超過 60 點的警報。
- `folds.csv`、`fallback_folds.csv` 各自在 2,048 種中選擇。`joint_folds.csv` 比兩邊選擇端的分數，留出模式下測試組不參與挑規則。選擇端取 F1-max 等權平均，平手優先不回退、再取較小編號。`same_sample` 為同批上限，`dataset` 留一組，`family` 留整個 Yahoo（A1–A4）、NASA（MSL、SMAP）或 NAB（其餘五組）。`cover` 限選擇端短事件覆蓋全保留，在留出組並無保證。這些規則族和設定是在看過本批結果後設計，仍有選擇偏差。
- [controls.py](controls.py) 僅以原警報及既有篩選旗標制定額外保留決策，同樣核對所有相容解。`wide` 額外保留所有長警報。`_empty` 表示清空則還原，`wide_HL_empty` 等指由指定另一臂清空觸發。`wide_one` 在剩至多一個警報時還原，`wide_no_core` 在無強 H 時還原，`wide_rank` 加回 RANK。隨機對照種子 9031，逐條從 `either` 剔除的警報中不放回抽取與 `wide` 相同的新增數，重複 5,000 次。每次對相容解取上下界再彙總。`length_random.csv` 是此分配下的隨機範圍，與抽樣信賴區間含義不同。
- `switch.csv` 用**整條預測**是否有長警報決定標原始 L 或 H 峰，`reverse` 交換分配。`mark_budget.csv` 的 oracle 才用標籤取整條兩法較佳者。`paired_marks.csv` 未回傳未平滑 H 原峰的逐件旗標，無法精確計算每個單一警報改標 H 原峰後與 HL 的交集。

主結果不依賴額外規則搜索。公開檔案不含原機網格、連續點分、實際預測與標籤座標，因此未重跑 ViT、重新切區間、獨立核算峰值時間或任意調整數值門檻。原機對作者評估器的數值檢查由原機執行紀錄支持，審查端使用固定作者版本通過四組測試，並從回傳表獨立做以上核對。
