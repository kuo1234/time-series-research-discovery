# #98 R2｜獨立可行性重新判定 1

基準：PR #99 HEAD `d5b41a7`。性質：Owner 要求「不要相信原來的內容」後所做的**獨立重新判定**，append-only，不修改 PR #99 的任何既有檔案、結果或結論文字。0 新 CLIP encode、0 training；只讀已曝光 DEV、REAL，以及 PR #99 自己的頻率夾具與其封存 CLIP 分數。PR 維持 Draft，等待 Owner／Reviewer review。

證據來源有兩條，彼此獨立：
- **獨立實作**：[`rejudge1/code/`](rejudge1/code/)，**不匯入 PR #99 的任何程式**；濾波器以累積和／暴力窗計算，kNN 以完整距離矩陣暴力求解；評估用 main `3d2465b` 的 `vendor_i94/i94_eval.py`。
- **程式稽核**：[`rejudge1/PR99_CODE_AUDIT.md`](rejudge1/PR99_CODE_AUDIT.md)，逐行檢查 PR #99 的 `code/` 與 `results/`（由另一個子代理執行）。

## 判定

**以「可論文化、相對 ViT4TS 有實質增量的 wavelet temporal adapter」為目標，R2 目前不可行（低）。**

| #98 的問題 | 獨立證據 | 判定 |
|---|---|---|
| A. 原始時頻訊號是否保有 CLIP 沒用到的資訊？ | 有，但集中在短／點事件（DEV 弱 spike、Yahoo A3/A4）。與 E-CAUSE、Q-B「短事件上數值 kNN 勝 CLIP」相同，不是時頻特有。 | 部分成立，已知 |
| B. 增量是否為小波特異？ | Haar ≈ FIR，且在 DEV 定位上**劣於**端點差分；平滑小波（Ricker）較好，但它就是 LoG 濾波器；頻率選擇性 Morlet 能量只在乾淨的頻率事件上勝出，在 DEV 與 Yahoo 反而變差。 | 未建立 |
| C. 與 CLIP 的整合是否超過單分支與簡單融合？ | 所有增量都是分數融合；NAB 上所有融合都比 LMP 單獨差；在有 CLIP 分數的頻率夾具上 LMP 已接近最佳，LMP+Morlet 的區間全部含 0。adapter 本身未曾被測。 | 無證據 |

保留下來的只有：
1. **實用面**：在點異常為主的資料（Yahoo）加入一個局部數值分支很有用，但不是小波的貢獻；只融合一行 `|diff|` 就拿到約 85% 的 REAL 增量（稽核 §2.5）。
2. **一個窄的開放問題**：對「真正的頻率異常」，頻率選擇性的時頻能量可能有用；但已曝光資料沒有可信的頻率異常標註，在 CLIP 配對夾具上也沒有勝過 LMP。

PR #99 自己的停止決定（不訓練 adapter、停止 Haar 情境閘門）**維持**；需要修正的是它的歸因與部分措辭（§2）。

## 1. PR #99 的數字是否正確？

**是。** 獨立實作重現主要數字（[`tables_dev_ws_levels.csv`](rejudge1/results/tables_dev_ws_levels.csv)、[`tables_real_vus_levels.csv`](rejudge1/results/tables_real_vus_levels.csv)）：

| 臂 | DEV WS weak local AP | DEV WS VUS | DEV WS strong coverage | REAL A3 VUS | REAL A4 VUS | REAL NAB VUS |
|---|---:|---:|---:|---:|---:|---:|
| BASE_LMP | 0.6942 | 0.6972 | 0.9993 | 0.3526 | 0.2206 | 0.4526 |
| HAAR | 0.8173 | 0.6531 | 0.6337 | 0.8579 | 0.6578 | 0.2376 |
| LMP_HAAR | 0.8805 | 0.7562 | 0.8160 | 0.8467 | 0.6518 | 0.3437 |
| LMP_FIR | 0.8890 | 0.7487 | 0.8250 | 0.8132 | 0.6368 | 0.3429 |
| LMP_DIFF1 | 0.7324 | 0.8004 | 0.9172 | 0.7879 | 0.6082 | 0.3263 |

稽核沒有找到標籤、prefix、LOBO 門檻或評估管線的錯誤；PR #99 的 20 項測試通過；HAAR／DILATED／FIR 與暴力公式差 ≤ 3e-14，kNN 與暴力解差 4e-16。

## 2. 但解讀需要修正

以下區間皆為配對 percentile bootstrap，4,000 次，單位為 base（DEV、夾具）或 benchmark 內的 series（REAL）；完整表見 [`tables_paired.csv`](rejudge1/results/tables_paired.csv)。

1. **REAL 的 +0.27 是 Yahoo 的特性，不是小波的效果。**
   - 一階差分單獨在 A3／A4 就有 0.878／0.667，LMP 只有 0.353／0.221。
   - LMP_DIFF1 − LMP：A3 +0.435 [+0.406, +0.463]（98/100）、A4 +0.388 [+0.346, +0.429]。
   - NAB 上 LMP_HAAR − LMP 為 −0.109 [−0.150, −0.072]（6/44 為正）；**沒有任何融合臂勝過 LMP 單獨**（LMP 0.453，最高的融合 0.385）。
2. **Haar 不是最好的濾波器。** 同一管線的 Ricker 在 Yahoo 更強（A3 0.906、A4 0.762）：LMP_RICKER − LMP_DIL 在 A3 +0.144 [+0.125, +0.163]、A4 +0.125，NAB −0.004 [−0.021, +0.010]。三 benchmark 等權：LMP_RICKER 0.662，LMP_HAAR 0.614。
3. **Haar 在 DEV 定位上劣於端點差分**：HAAR − DIL weak local −0.034 [−0.041, −0.027]（0/30）、halo −0.041 [−0.049, −0.034]（0/30）；LMP_HAAR − LMP_DIL weak local −0.024 [−0.030, −0.018]（1/30）。PR README 已報 Haar 弱定位輸給 FIR／DIL，但結論句未帶出。
4. **融合並非真正「等權」**（稽核 §2.3）：Haar 分支的 robust-z 超額峰度 59–157（LMP 2–7），融合分數前 2% 的點中 85%–100% 由 Haar 主導；沒有權重、rank 或截斷的敏感度。
5. **情境閘門的「反證」過弱**（稽核 §2.7）：閘門在弱事件位置的平均權重 0.088（中位數 0.004），等於關掉 Haar，所以 −0.197 是必然結果。停止該候選可以，但不能稱為交互的反證。
6. **PR 只測了最接近差分的 Haar**（稽核 §2.8 另列 10 項未做），沒有測頻率選擇性的時頻能量，所以它的負結果不能推廣到「時頻表示無用」。
7. **相對簡單讀出的增量很小**：LMP_HAAR − BASE_P 在 DEV WS weak local +0.050 [+0.021, +0.080]，halo −0.073，strong coverage −0.175 [−0.201, −0.150]（0/30）。

## 3. 補測：PR 沒測的時頻表示

### 3.1 DEV（30 base × 53 條件，WS）

| 對照 | weak local AP | halo AP | VUS | strong coverage |
|---|---|---|---|---|
| LMP_RICKER − LMP_DIL | +0.002 [−0.010, +0.015] 16/30 | +0.025 [+0.011, +0.039] 26/30 | +0.008 [+0.002, +0.014] | +0.037 [+0.029, +0.045] 30/30 |
| LMP_RICKER − LMP_HAAR | +0.026 [+0.014, +0.038] | +0.054 [+0.039, +0.068] | −0.001 [−0.008, +0.005] | +0.058 [+0.049, +0.066] |
| LMP_MORLET_E − LMP_HAAR_E | −0.073 [−0.098, −0.047] | +0.039 [+0.020, +0.063] | −0.082 [−0.091, −0.072] 0/30 | +0.114 [+0.102, +0.125] |

平滑核的取捨比 Haar 好，但屬於一般線性濾波器的選擇；頻率選擇性能量在 DEV 上沒有幫助。

### 3.2 獨立的乾淨頻率事件（數值分支；0 encode）

30 個 DEV base 的 N0 加上持續振盪（A = 0.15·R_b），事件段 [652, 748) 只改週期、振幅不變、相位連續；另設相位翻轉與振幅 ×2 對照（[`run_freq.py`](rejudge1/code/run_freq.py)）。

| AP | 升頻 24→8 | 降頻 8→24 | 相位翻轉 | 振幅 ×2 |
|---|---:|---:|---:|---:|
| HAAR | 0.845 | 0.809 | 0.129 | 0.535 |
| FIR | 0.846 | 0.835 | 0.144 | 0.540 |
| DIL | 0.845 | 0.711 | 0.168 | 0.522 |
| RICKER | 0.935 | 0.615 | 0.127 | 0.488 |
| **MORLET_E** | **1.000** | **0.998** | **0.260** | 0.797 |
| HAAR_E | 0.925 | 0.896 | 0.116 | 0.822 |

MORLET_E − FIR：升頻 +0.154 [+0.144, +0.163]、降頻 +0.163 [+0.111, +0.218]（皆 30/30）。HAAR − FIR：升頻 −0.001、降頻 −0.027。這是時頻表示唯一明確勝出的情境。限制：事件層級偵測率所有臂都接近 1.0，差異在點層級定位；頻率改變也連帶改變斜率；沒有 CLIP 分數可比。

### 3.3 PR #99 的頻率夾具（12 base，PR 已編碼的 CLIP LMP 分數，0 新 encode）

以 kuo 上 numpy 1.26.4 重建的 60 條原始序列與 `plan.json` 的 raw SHA-256 逐條相符（本地 numpy 2.4.6 只差 ≤ 1.9e-14，但仍改用 kuo 版以保證逐位元配對）；12 個分數 NPZ 與 `manifest.json` 一致（[`run_r2fixture.py`](rejudge1/code/run_r2fixture.py)）。

| VUS | BURST | FREQ | PHASE |
|---|---:|---:|---:|
| BASE_LMP | **0.526** | 0.312 | 0.324 |
| MORLET_E | 0.424 | 0.271 | **0.373** |
| LMP_MORLET_E | 0.483 | 0.312 | 0.378 |
| LMP_HAAR_E | 0.441 | 0.348 | 0.300 |
| LMP_HAAR | 0.356 | 0.332 | 0.273 |

- LMP_MORLET_E − BASE_LMP：BURST −0.043 [−0.176, +0.101]、FREQ +0.000 [−0.062, +0.071]、PHASE +0.054 [−0.032, +0.129]。
- 交叉檢查：LMP_HAAR − BASE_LMP 為 FREQ +0.020、BURST −0.170，與 PR README 的 +0.0203／−0.1701 吻合。

**在有 CLIP 配對的頻率事件上，CLIP 本身已接近最佳，時頻分支沒有可靠的互補增益**（n = 12，檢定力有限；不是等價證明）。

## 4. 未測、但不改變判定的部分

- **真正的 adapter**（把時頻特徵注入 CLIP token 或條件化讀出）從未被測。它需要「CLIP 漏掉、時頻分支抓得到」的訊號作為前提，而 §3.3 沒有顯示這種訊號；#82 也沒有找到有鑑別力的訓練目標。先驗很低。
- **真實頻率異常**：已曝光的 Yahoo/NAB 沒有可信的頻率異常標註。若要繼續，第一步是取得有這類標註、未曝光的來源，而不是先開發模組。
- **文獻新穎性**：本判定沒有重新核對 PR #99 的 LITERATURE.md（PRISM、VETime、Dual-TF 等先例），仍視為未驗證。
- 稽核子代理的重算是從 PR #99 的 `results/*/eval.csv.gz` 出發；從原始訊號重新打分的部分由本文件的獨立實作負責。

## 5. 重放

在本目錄執行；`V` 為 main `3d2465b` 的 `research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94`。

```sh
python rejudge1/code/run_dev.py  $V <kuo:~/i96_r1/stageA 的本地副本> rejudge1/results/dev          # 約 5 分鐘（12 workers）
python rejudge1/code/run_real.py $V <real 目錄> rejudge1/results/eval_real.csv.gz                    # 約 18 分鐘
python rejudge1/code/run_freq.py $V rejudge1/results/eval_freq.csv                                  # 約 30 秒
python rejudge1/code/run_r2fixture.py $V <freq_raw.npz> <kuo:~/i98_r2/out/frequency_clip 的副本> rejudge1/results/eval_r2fixture.csv
python rejudge1/code/rejudge_tables.py rejudge1/results
```

- `<real 目錄>`：`stageC_series.json`（kuo `~/i96_r1/stageC/run_summary.json` 的 `series`）、`raw/<dir>/<series>.csv` 與各資料夾 `anomalies.csv`、`scores/<series>.npz`（stageC 的 `BASE_LMP`、`BASE_P`）。打包檔 SHA-256 `4a5e7b89…`。
- `<freq_raw.npz>`：在 kuo 以 PR #99 `code/frequency_fixture.py`（sha256 `be793c0b…`）與 numpy 1.26.4 重建的 60 條序列；SHA-256 `f571369c…`。
- 檔案雜湊見 [`REVIEW_MANIFEST_REJUDGE1.sha256`](REVIEW_MANIFEST_REJUDGE1.sha256)。
