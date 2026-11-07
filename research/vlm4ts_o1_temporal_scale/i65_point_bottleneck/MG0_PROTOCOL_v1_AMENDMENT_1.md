# M-G0 協定 v1 — Amendment 1（封存前修正；append-only）

> **回應：** Reviewer 第五輪（PR #66 comment 6704801752）：`MG0_V1_CONDITIONALLY_ACCEPTED / MINOR_PRESEAL_CORRECTIONS / SYNTHETIC_NUMERIC_PREFLIGHT_GO / REAL_TOKEN_ACCESS_NOT_GRANTED_BY_THIS_REVIEW`。
> `MG0_PROTOCOL_v1.md` 原文不改；凡與本檔衝突之處，以本檔為準。**本檔寫在任何真實 token 被讀取之前，也在合成 preflight 執行之前。**

## A1 — 尾端闖入改為雙向（取代 v1 §3.1(c) 與 §3.1 的「實質擾動」定義）

- **E_{W→cos}：** Wcos 前 1% 的點中，在 cos 排名落到 5% 之後的比例（Wcos **新增**的高分點）。
- **E_{cos→W}：** cos 前 1% 的點中，在 Wcos 排名落到 5% 之後的比例（原本的高分點被 Wcos **壓低**；這是協方差污染可能的失效模式）。
- **實質擾動（新定義）：** ρ < 0.95、O_1 < 0.70、E_{W→cos} ≥ 0.20、E_{cos→W} ≥ 0.20，四者任一成立。兩個 E 都逐序列報告。
- **O_q 的限定：** ±h 命中是 many-to-one，**不保證一對一**，所以 O_q 不是定位等價的度量。另外逐序列報告**嚴格**（h = 0）的 top-1%、top-5% Jaccard 作對照。
- 前 q% 的取法：穩定排序（值降冪、t 升冪），取 ⌈q·T⌉ 個點。

## A2 — 「≥ 5／45」是探索性的資源優先門檻，不是檢定力證明（修正 v1 §3.3）

- **刪除** v1 中「少於 5 條時 M-G1 幾乎不可能檢出」的統計檢定力主張。0.02 × 45 / 5 = 0.18 只是平均值的算術分攤，沒有考慮 VUS 的上界、效果異質性、cluster bootstrap 的變異或混合傷害。
- 保留 ≥ 5／45 作為**事前的資源優先決策**：1–4 條仍為 `MG0_INCONCLUSIVE`。少於 5 條仍可能有集中或相反方向的實質變化，必須逐條揭露。
- **標籤更名：** v1 的 `MG0_W_NOT_PERTURBED` 改為 **`MG0_NO_LARGE_TAIL_PERTURBATION_UNDER_TESTED_PROXIES`**，條件不變（0 條擾動，且 45 條全部 ρ ≥ 0.99、O_1 ≥ 0.90，且控制臂沒有觸發）。
  - 它只代表在受測的代理量（ρ、O_q、雙向 E）下，沒有看到大的尾端擾動；
  - **不代表** Wcos 在數學上沒有改變輸出；
  - **也不代表**整個度量家族 NO-GO。

## A3 — 分層報告與技術門檻（補 v1 §3.3、§3.4、§5.2）

- **分層報告：** NABDEV（11）與 NABU（34）**各自**報告 ρ、O_1、O_5、雙向 E、嚴格 Jaccard 的分布與擾動條數。NAB 合併的 45 條只作事前指定的主要 gate。A3 另報。
- **Donor：** 同組 next-in-family 的規則保留；但 donor 之間的 regime 異質，WxΣ 的結果**不得**解釋為普遍的協方差結構。
- **Parity 硬門檻：** `OEWK-cos` 必須與已存的 AP_k3_ovl 分數 max|Δ| ≤ 1e−6。比較在**同一個空間與時間對齊**上進行，也就是 `align_anomaly_vector` 之後的 T 維向量，使用同一 n 與 0.5·(1 − cos) 的距離尺度。不過 → `TECH_STOP`。
- **成本：** v1 §5.2 引用 MM-D 的 7 臂 pairwise 實測（407 s）**不是**特徵分解的量測，已撤回作為估計。成本改由 A4 的合成 preflight 實測：單一（序列, 尺度）的 LW＋eigh 時間，以及單一合成序列在 P 尺度的 OEWK pairwise 時間。真實成本在 M-G0 執行時另行記錄。

## A4 — S1–S5 數值 preflight 的完整操作化（取代 v1 §4 的表格）

**通用設定：**
- d = 896，float64；
- `numpy.linalg.eigh`（LAPACK syevd）；`sklearn.covariance.LedoitWolf(assume_centered=False)`；版本寫入結果；
- 主 seed 20261107，各案例的子 seed = [20261107, case_id]；
- 窗口型案例的 n = 25 窗、N = 225 位置（同 A3 的 P 尺度），共 5,625 個 token；
- 度量估計與 v1 §2 完全相同：μ、Σ_LW、特徵值下限 λ ← max(λ, 10⁻⁶·mean λ)、W = VΛ^{−1/2}Vᵀ。

**分數向量（S4、S5 的 ρ 計算對象）：** 合成 token 上的 **P 尺度 OEWK patch 分數矩陣** [n, N]：
- s_i(p) = 第 3 小 { min_r 0.5(1 − u_ip·u_jr) : j ∈ V_i }，V_i = {j : |i − j| > 3}；
- 攤平成 5,625 維後計算 Spearman ρ；
- 不經 L/M 與讀出（讀出對各臂相同且確定，已在 P0-C／Gate 0 驗證）。
- 實作必須先通過**自檢**：在 n = 9、N = 6、d = 5 的小例上，與逐一迴圈的暴力計算 max|Δ| ≤ 1e−12。

| 案例 | 生成方式（全部由子 seed 決定） | 要求 |
|---|---|---|
| S1 秩虧 | 500 列 = G·Aᵀ＋1e−3·ε。G ~ N(0, I_50)；A ∈ ℝ^{896×50} 為隨機正交欄（QR）；ε ~ N(0, I_896) | 全部有限；下限後條件數 ≤ 1e8；未觸發 fail-closed |
| S2 重複 | 1,407 個獨特列（rank 200 的高斯＋0.05·ε），每列重複 4 次並加 1e−4·ε，共 5,628 列 | 同 S1；記錄 shrinkage 係數 |
| S3 outlier | 5,625 列（rank 200 的高斯＋0.05·ε）；其中固定的 113 列（2%）沿 3 個固定隨機正交方向，各加上 10 × 中位列範數 | 同 S1。描述：這 3 個方向白化後的變異與其他方向的中位數之比（是否被壓低） |
| S4 等向（正對照） | 每個 token = μ₀＋ε，μ₀ = 3·e（e 為固定的隨機單位向量），ε ~ N(0, I) | ρ(s_Wcos, s_C) ≥ 0.999 |
| S5 方向性 nuisance（負對照） | token = μ₀＋B·g＋0.1·ε＋a·e_s，μ₀ = 3 ×（另一個固定隨機單位向量）。B ∈ ℝ^{896×32}：與 e_s 正交的正交欄 × 3；g ~ N(0, I_32)；ε ~ N(0, I)；正常 patch 的 a ~ N(0, 0.05²)，**植入異常**（窗口 6、12、18 的 patch 0–2，共 9 個）a = 1.0 | ρ(s_Wcos, s_C) < 0.99。描述：植入異常 patch 在 C 與 Wcos 下的合成 AUROC（合成 GT，不是任何真實標籤） |

**Fail-closed（S1–S5 與正式 M-G0 共用）：**

| 情況 | 處置 |
|---|---|
| mean(λ) ≤ 1e−12 | 該（序列, 尺度）→ `CELL_FAIL` |
| Σ_LW 有非有限值，或下限後 min λ ≤ 0 | 該格改用 C 並標 `FALLBACK` |
| 變換後任何 token 的 ‖·‖ ≤ 1e−12（u 無定義） | 該格改用 C 並標 `FALLBACK` |
| C 本身也有 ‖x − μ‖ ≤ 1e−12 | `CELL_FAIL` |
| 任何最終分數出現非有限值 | 全域 `TECH_STOP`，不輸出部分結果 |

`FALLBACK` 與 `CELL_FAIL` 的格**不得**計為 Wcos 的結果。正式 M-G0 中，兩者合計超過 5% 的（序列, 尺度）→ `TECH_STOP`。

**Preflight 判定：**
- 全部要求成立 → `MG0_NUMERIC_PREFLIGHT_PASS`。這**只是**數值與工程驗證，不是 `MG0_IDENTIFIABLE`，也不是任何偵測主張。
- 任一不成立 → `MG0_NUMERIC_PREFLIGHT_FAIL`，照實回報。不改案例或門檻。

**成本 preflight：** 實測並記錄兩個時間——S2 規模（5,628 × 896）的 LW＋eigh，以及 S4 的 P 尺度 OEWK pairwise（n = 25）；同時記錄本機 CPU 執行緒數。

## A5 — 授權

- 依 Reviewer 6704801752：本檔、`mg0_preflight/` 的 runner 與 SHA **先推送**，之後才在本機執行 S1–S5。
- 不讀 token cache、不讀標籤、不載入 CLIP、不用 kuo。
- 正式 M-G0（145 條真實 token）的資料存取，待 owner 決定。
