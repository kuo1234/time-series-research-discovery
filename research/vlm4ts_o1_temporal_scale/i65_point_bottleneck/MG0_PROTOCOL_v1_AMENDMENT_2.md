# M-G0 協定 v1 — Amendment 2：執行契約（append-only；寫於讀取任何真實 token 之前）

> **授權：** owner 於 2026-11-07 在對話中回覆「授權」，時間在 S1–S5 preflight PASS（`cc2a0f5`）回報之後。授權內容為以 kuo 已快取的 145 條 token 執行正式 M-G0。
> - 這是 **owner 決定**。Reviewer 6704801752 沒有授權 token cache，本次執行**不是** Reviewer 事前核准。
> - 依 Reviewer 6704543487、6704708378，Issue #60 的 `OPEN_EXPLORATION_AUTHORIZED` 政策仍然有效；本次權限來源記為 owner 指示。
> - **M-G1（標籤）未授權、不執行。** 本次 0 標籤、0 encode、0 新資料。

## B1 — 資料與 parity 參考

- **token：** kuo `$RUN/mmd_tokens_w240/{A3,NABDEV,NABU}/*.pt`（100／11／34）。每檔 sha256 必須等於 `main:…/mm/mmd/out/token_manifest.json`，否則 `TECH_STOP`。
- **parity 參考：** MM-2 已存的 AP_k3_ovl 分數，位於 kuo job `bc986ee3…/out/scores/<G>/<f>.npz` 的 `AP_k3_ovl`，是窗口空間的 stitched 向量。MM-D 曾由同一批 token 重算，並以 ≤ 1e−6 與之比對通過（`mm/mmd/out/gate.json`）。
  - 依 A3，雙方都經 `align_anomaly_vector(·, T, 240, 60, n)` 後比較，max|Δ| ≤ 1e−6；任一條不過 → `TECH_STOP`。
- **T 與 win：** 讀取已提交 `main:…/e_confirm/results/ec_per_series.csv` 的 `T`、`vus_win` 兩欄。
  - 這兩個都是 label-free 的量；win 是 `find_length_rank(value, 1)`，與 VUS 相同。
  - 該 CSV 中其他由標籤衍生的欄位**不讀取、不使用**。n 取自 token 的形狀。

## B2 — 臂（v1 §2 不變）＋一個事後揭露的描述臂

- 主要：`Wcos`。對照：`C`、`WxΣ`。描述：`Wxμσ`。baseline：`cos`。定義完全依 v1 §2 與 Amendment 1 §A4。
- **事後揭露的描述臂 `WcosR64`：**
  - u = normalize(Λ_r^{−1/2} V_rᵀ (x − μ))，V_r、Λ_r 是 Σ_LW 前 r = 64 個特徵向量與特徵值，其餘方向丟棄；
  - r = 64 沿用 AUDIT-2 的 PCA64 慣例，在讀 token 之前固定，不調參。
  - **動機：** S5 preflight 在封存之後觀察到「全維白化放大雜訊下限」（`mg0_preflight/PREFLIGHT_RESULT.md` §2.2），而最接近的先例 Mahalanobis PatchCore 是先降維再白化。
  - **限制：** 這個臂是**受合成結果啟發的事後臂**，只作描述。它不進入任何判定，也不能替代 `Wcos`。
- 每臂、每（序列, 尺度）都套用 Amendment 1 §A4 的 fail-closed 表。fallback 與 CELL_FAIL 的格不計為該臂的結果。

## B3 — 輸出（全部 label-free）

- **逐序列：** 每一對（W–cos、C–cos、WxΣ–cos、Wxμσ–cos、WcosR64–cos、W–C、W–WxΣ）的 ρ、O_1、O_5、E_{X→cos}、E_{cos→X}、嚴格 top-1%／5% Jaccard；以及 P 尺度 patch 分數矩陣的 ρ（窗口層級，描述）。
- **逐（序列, 尺度）的 fit 診斷：** shrinkage、λ_min、λ_max、mean λ、條件數（截斷前後）、participation ratio、被截斷的特徵值數、狀態。
- **判定 JSON：** 依 v1 §3.3 與 Amendment 1 §A2 的標籤，以 NAB（45）為主要；NABDEV、NABU、A3 各自報告擾動條數。
- **stitched 向量：** 每臂一份，留在 kuo 的 `$RUN/mg0_20261107/vectors/`，sha manifest 提交到 repo。
- **單次執行：** claim file `$RUN/mg0.claim`，存在時拒絕重跑。

## B4 — 判定順序（不變）

`TECH_STOP`（token sha、parity、Wcos 的 fallback 與 CELL_FAIL 合計 > 5%、任何非有限分數）→ NAB 標籤 → 分層與 A3 描述。

**標籤的意義不變：**
- `MG0_DISTANCE_PERTURBATION_OBSERVED` 只代表排序被改變，不代表任何增益；
- `MG0_NO_LARGE_TAIL_PERTURBATION_UNDER_TESTED_PROXIES` 不代表度量家族 NO-GO。

## B5 — 封存前的 metric-blind smoke（揭露）

標題「寫於讀取任何真實 token 之前」需要一個例外，這裡如實揭露：

- 封存前，在 kuo 上跑過一次 `MG0_SMOKE=1` smoke（job `622c7723-1f13-4ea5-9418-1f41ca8be505`）。它讀了每組排序後的第一條序列，共 3 條：`A3/A3Benchmark-TS1`、`NABDEV/art_daily_flatmiddle`、`NABU/TravelTime_387`。
- smoke 不寫 claim file，也不寫任何逐序列的度量檔。它印出的只有以下幾項：
  - token sha 狀態；
  - fit 狀態，以及 `mg0_fit_diag.csv`（label-free 的 fit 診斷）；
  - 各臂的 cell 狀態；
  - cos 對 MM-2 的 parity；
  - 度量是否有限。
- **smoke 結果：**
  - parity 三條都是 0.0；
  - 9/9 fit OK，54/54 cell OK；
  - 沒有 TECH_STOP，度量全部有限；
  - 耗時 18.0 s。
- **看到的 fit 診斷（label-free）：** 條件數約 7.4e4 到 4.9e5，遠高於合成 preflight。1e-6·mean λ 的 floor 沒有截斷任何特征值（n_floored = 0）。此處只記錄，**不據此修改任何臂或參數**。
- smoke 期間沒有看到任何 ρ、O、E、J 值，也沒有讀標籤。正式執行會用 **smoke 之後的** `mg0_run.py`，它的 sha 列在 `SHA256SUMS_SEAL`。smoke 模式只在設定環境變數時啟用，正式執行不設。
