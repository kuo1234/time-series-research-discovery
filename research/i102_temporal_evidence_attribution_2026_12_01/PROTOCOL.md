# I102｜Temporal Evidence Attribution：執行契約（Phase 1，0 encode）

Issue #102。起點 main `3d2465b`。唯讀釘選：PR #101 `b6bf5a5`、PR #99 `954ffb3`（只讀，不依賴其未審結論）。本檔在任何以標籤定義的彙總之前提交。所有資料都是已曝光 DEV，結果屬**探索性**；CONFIRM 維持封存。

## 0. 資料與預算

- 輸入：#97 P1 token cache（`kuo:~/i96_r1/p1/run/tokens`，144 條 = 6 DEV base × 24 條件；global P `[21,15,15,896]`、tile `[21,15,60,896]`），`plan.json`／`cache_manifest.json` 逐檔 SHA-256 核對。
- 0 新 CLIP encode、0 render、0 訓練、CPU only。
- 臂：`LMP_OEWK`（＝原 ViT4TS LMP／OEWK，SA `BASE_LMP`）、`LMP_M0`（SA `M0_LMP`）、`BASE_P`、`TILE_P`、`JOINT_P`。自我配對（query＝reference）時必須重現封存分數：LMP 對 vendor `arms()` 與 SA 逐值相同，`*_P` 對 P1 replay max|Δ| ≤ 1e-6。
- 配對：S → N0，WS → W|weak（同一 base、同一雜訊，僅差強事件；fixture 為加法注入）。

## 1. 介入（token swap，`code/tea_run.py`）

對每一配對 (c, c⁻)，每臂計算 2×2：query tokens ∈ {c⁻, c} × reference tokens ∈ {c⁻, c}，輸出**疊合前**的 per-window 向量 v_i(p)（view i、像素 p、時間 t = 60i + p）。另以 `ALLJ`（允許重疊 view 當 reference，j ≠ i）重算 self 配對，作為 matching 規則的診斷。

## 2. 估計量（`code/tea_attr.py`）

標準化：每 base、每臂以同 base N0 stitched 分數的 median／IQR 做仿射（只用正常序列）。區域以強事件距離 d 定義：`H1` 8<d≤60、`H2` 60<d≤120、`H3` 120<d≤240、`FAR` d>240；排除弱事件 ±8。

- **A｜stitched 2×2**：Δtot = s(c,c) − s(c⁻,c⁻)；Q（query 效果，ref 固定 c⁻）、R（reference 效果，query 固定 c⁻）、I = Δtot − Q − R。
- **B｜同時間點跨視窗對照**（ref 固定 c⁻）：δ_i(t) = v_i^{c,c⁻}(t) − v_i^{c⁻,c⁻}(t)。E = 該 view 與強事件區間相交。對同時被 E 與 NE view 覆蓋的 t：C(t) = mean_E δ − mean_NE δ（同一像素內容、同一 reference，差在視窗內是否有強事件 → 視窗內 context，含 attention 與 L/M pooling；NE 的 δ 只有全域 renderer 壓縮／detrend）。
- **C｜matching 規則**：相同 query tokens 下，`LMP_OEWK` vs `LMP_M0`、`OEWK` vs `ALLJ` 的 halo Δtot。
- **D｜readout**：halo 內超過 LOBO τ（其他 5 base 的 N0/N1，名目 1%，i94 strict `>`）的點中，(i) 所有覆蓋 view 都超過 τ 的比例，(ii) 只用 NE view 平均時不再超過 τ 的比例。
- **E｜弱事件**（WS vs W）：弱事件點的 Δtot／Q／R 與 C，按 SAME／NEAR／FAR。

報告：先 base 內平均再跨 base 平均；6 base 的正負計數；2,000 次 base bootstrap 區間（n=6，只作描述）。

## 3. 判讀規則（預先聲明）

- 某成分「主導」：該成分在 H1∪H2∪H3 的 base 平均占 Δtot ≥ 50%，且 ≥ 5/6 base 同號。
- 「視窗內 context 已識別」：B 的 C(t) 在 H1–H3 > 0，≥ 5/6 base，且 TILE_P 的 C 明顯小於 global 臂（TILE 視為 context 受限對照）。
- 若 A–E 都無法區分來源，寫 `NOT_IDENTIFIED`，並提出最小 encode 介入計畫（不執行）。

## 4. Phase 2（條件式，事後補充契約）

只有 Phase 1 指出可用 label-free 訊號時，才在同 6 base 做方法探索；任何候選都要與 `LMP_OEWK`、ZFUSE（數值融合控制）、overlap mean/median/min、上游 sliding 門檻並列，分開報合法 LOBO 門檻與 label-aware 匹配 FP 預算 oracle。新增內容寫入 DEVIATIONS.md。
