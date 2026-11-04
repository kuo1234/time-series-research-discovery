# AUDIT-1 結果 — `TECH_BLOCKED_MECHANISM`（L0 停止；L1 未執行；標籤未讀）

> `OWNER_OVERRIDE_RUN`：Reviewer 最後狀態為 `RUN_NOT_AUTHORIZED`；本次依 owner 授權執行封存協定 d1（commit 416abea）。`A3_READ`。

## 1. 結論

依封存協定 §3.6，A3 的 label-free 機制閘門**未通過**：A3 各序列中位 E（每欄 ink-patch 可及 row 數）的中位數 = **208**，超過事前門檻 ≤ 200。依規則立即停止，**L1 沒有執行，沒有讀任何標籤，沒有計算任何 VUS-PR**。這不是 R_fg 有效或無效的證據；它表示在 A3 上，前景遮罩幾乎蓋住整欄，R_fg 與 R_off 幾乎是同一個運算子，本反事實無法有意義地檢驗 C 層讀出假說（H-F1／H-F5）。

## 2. 閘門（A3，n = 100）

| 條件 | 門檻 | 觀測 | 結果 |
|---|---|---|---|
| 影像值域 ⊂ [0,1] | 必須 | 成立 | ✓ |
| 白背景比例（序列中位的中位數） | ≥ 0.5 | 0.841 | ✓ |
| 中位 E（序列中位的中位數） | ≤ 200 | **208** | **✗** |
| top-60 不全在可及 row 內的欄比例（A3 平均） | ≥ 0.10 | 0.144 | ✓ |
| （報告）E = 240 欄比例 | — | 0.260 | — |
| （報告）mean\|s_fg − s_off\| | — | 9.95e-05 | — |

`E_median` 的定義：先對每條序列的全部 window×column 的 E 取中位，再跨 A3 100 條取中位；**不是**事件 column 的統計（L1 未跑，無法識別事件 column）。

A3 序列中位 E 分佈：最小 160、P25 192、中位 208、P75 208、P90 224、最大 240；中位 E ≤ 200 的序列 44/100。

## 3. 前置檢查（全部通過）

- 封存檢查 `SEAL_OK`（core／L0／L1／run 的 sha 與 `SHA256SUMS_sealed` 相同）。
- P1 token sha：145/145 相符。
- P2 重繪：刪除 anomalies.csv 後以上游 `preprocess.py` 重繪，A3 100/100 與 NAB 45/45 逐位元相同；環境版本為釘選值。
- P3 parity：145 條 M0 CPU 重算對已存 FIXED 的 max|Δ| 最大 = 4.47e-08（門檻 1e−6）；非有限值 0；排除 0 條。
- Wall 107 s（CPU，8 threads）。

## 4. 描述統計（label-free，只報告）

| 群組 | n | 中位 E | E=240 欄比例 | E<60 欄比例 | 白背景 | top-60 不全可及欄比例 | placebo 重疊率 | 粗糙度 R_pl/R_fg | mean\|s_fg−s_off\| |
|---|---|---|---|---|---|---|---|---|---|
| A3 | 100 | 208 | 0.260 | 0.000 | 0.841 | 0.144 | 0.843 | 1.036 | 9.95e-05 |
| NABDEV | 11 | 96 | 0.313 | 0.163 | 0.919 | 0.451 | 0.673 | 1.131 | 2.50e-03 |
| NABU | 34 | 80 | 0.230 | 0.295 | 0.935 | 0.564 | 0.560 | 0.919 | 2.81e-03 |

解讀（不判定）：
- ~~A3 的折線在每個 240 窗口內做 min-max 縮放……~~ **〔docs-only 更正，Reviewer 6630924297 §2〕** 原句錯誤。上游 CLI 路徑（`preprocess.py` `__main__`，`standardization=True`）對**整條序列**做 detrend＋min-max，繪圖時固定 `ylim(0, 1)`（`process_dataset` L179–183），markersize 0.1（L302），因此窗口內**沒有**重新縮放；同一窗口內的線可能跨越多個高度。E 偏高的另一個已知來源是遮罩構造本身：`eligible_mask` 對雙線性來源 patch 取 OR，ink 經 16×16 patch 與雙線性支援擴張。兩者各貢獻多少**未驗證**，不作因果陳述。A3 placebo 的最小重疊平移仍有 0.84 重疊，所以即使跑 L1，Δ_spec 也很難有鑑別力（描述，不是結論）。
- NABDEV／NABU 的 E 低很多（中位 96／80），s_fg 與 s_off 的差距大約是 A3 的 25 倍；但協定把 NAB 定為描述性，閘門只看 A3，不能事後改成以 NAB 為主要母體。

## 5. 範圍限定（Reviewer 6630924297 採納）

- `TECH_BLOCKED_MECHANISM` 指的是「ink-patch 可及 row 讀出」這個特定反事實在 A3 上**可辨識性／處理強度不足**；不是 CLIP、row aggregation 或所有前景遮罩的技術失效，也不是統計陰性。
- 整體 score 平均差小，不代表 VUS-PR 差一定小（排名可能敏感）；診斷止於 L0。
- 可寫成：image support dilation makes the current foreground-readout counterfactual poorly identifiable on A3。
- Reviewer final gate：`AUDIT_1_ARCHIVE_WITH_SCOPE / NO_RERUN`。

## 5b. 不可做的事

- 不放寬門檻（208 vs 200 很接近，但門檻是事前封存的）、不改母體、不重跑；`audit1_l0.claim` 已存在。
- 不把本結果寫成「讀出不是瓶頸」或「前景讀出無效」。

## 6. 可能的下一步（需新協定與 Reviewer 審查，本次不做）

1. 若仍要檢驗 C 層：在 NAB（E 低、差異大）上另立協定；但 NABU 屬 E-CONFIRM 確認集，已讀狀態要先釐清。
2. 改成像素級（非 patch 暈區）遮罩，或依振幅定義的遮罩——兩者都是新的運算子，不是本協定的延伸。
3. 或接受 C 層在 A3 無法用此類 operator 隔離，回到論文主線（MM-3 OEWK）。

## 7. 檔案

L0 manifest sha256 `3ebb5d6ae6034a6867b7c30547ee2349600b948cffa0bf443e073ca707dd5496`；`l0_summary.json`、`l0_stop.json`、`l0.log`、`l0_stdout.log`、`seal_check.txt`、`SHA256SUMS_run` 同目錄。逐序列 npz（145 檔，18 MB）留在 kuo job 目錄 `a4dabda1…/out/l0/series/`，未讀標籤。
