# CLP-1 — 真實已暴露資料上的跨層殘差終止測試（封存協定，執行前推送）

日期：2026-11-21。Owner 授權：2026-11-21 Owner 於對話中對 `05_RESEARCH_DECISION.md` §3 的 CLP-1 草案回覆「同意」（將在 PR #81 留言記錄）。
性質：**EXPLORATORY 終止測試**。資料全部先前已暴露；HOLD 不開；不取新來源；不訓練神經網路（只有閉式 Ridge）。
任何結果都不得稱為 confirm 或方法增量。

## 1. 資料

* E-READ **DEV 半部**：`eread_split.csv` 中 split == DEV 的 249 條序列、12,294 個窗口；11 個 benchmark（A1–A4、MSL、SMAP、NAB×5）。
* 影像：kuo 上既有 production line images（`p11_common.paths`），G0 逐檔核對 `p11_series_manifest.csv` 的 `img_sha`。
* 標籤：只有 `clp1_metrics.py` 會開，且只開 DEV 序列；score 階段完全不讀標籤。
* 不動：HOLD 243 條、G2 種子 7201–7220、F1 種子 8301–8410、任何新來源。

## 2. 表示與映射

每窗一次凍結 forward（ViT-B-16-plus-240 / laion400m_e31，上游 `0be0fc5`，`~/vlm4ts_phase_r/venv`）：
`B6 = ln_post(x6)[:,1:]`（shared-LN，與 E-READ 的 B6 相同）、`F = encode_image tokens`。

* 逐序列置中：`B6C = B6 − mean_series(B6)`、`FC = F − mean_series(F)`（對該序列全部窗口與位置取平均，等同 M-G 的 C 變換；transductive、無標籤）。
* Ridge Final→B6（方向事前固定）：`W_b = (FCᵀFC + αI)⁻¹ FCᵀB6C`，以**其他 10 個 benchmark** 的 DEV token 擬合（leave-one-benchmark-out），
  `α = λ · tr(FCᵀFC)/896`，λ ∈ logspace(−6, 0, 13)，選 pooled LOBO 正常重建 R² 最大者（無標籤）。
* 殘差 `R = B6C − FC·W_b`；`SH = FC·W_b`。

## 3. 臂（全部 `|OEWK|P|TOP25|MEAN`：sealed `ms.pairdist` + `ms.ostat(k3, |i−j|>3)`、僅 patch 尺度、每欄最高 60 列平均、平均縫合）

| 臂 | 定義 | 角色 |
|---|---|---|
| `CLP1\|R` | 跨層條件殘差 | **候選**（A；＝線性 B 的 private） |
| `CLP1\|B6` | 原始 B6 | 對照（＝E-READ `B6\|OEWK\|P\|TOP25\|MEAN`，GE 閘門） |
| `CLP1\|F` | 原始 Final | 對照（＝E-READ `FINAL\|OEWK\|P\|TOP25\|MEAN`，GE 閘門） |
| `CLP1\|FC` | 置中 Final | 對照（零訓練幾何） |
| `CLP1\|B6C` | 置中 B6 | 對照 |
| `CLP1\|PCA` | B6C 去掉 LOBO B6C Gram 前 k 主成分，k = 使解釋變異 ≥ LOBO 擬合 R² 的最小 k | 同層容量配對 |
| `CLP1\|RP` | B6C × 固定隨機正交 896×(896−k) | 隨機容量配對 |
| `CLP1\|SH` | FC·W_b | B 的 shared |
| `CLP1\|CAT` | concat(L2norm(B6), L2norm(F)) | 多層 concat（PatchCore 式） |
| `CLP1\|RLS` | R，但 F 取同序列窗口 (i + n//2) mod n | layer-shuffle |
| `CLP1\|RPS` | R，但 FC 的 225 個位置以固定排列打亂 | position-shuffle |
| `DUAL_MAX` | max(rz(B6P), rz(INC))，由 E-READ 已存向量重算 | 既有融合對照 |
| `INC`、`B6P`、`FP` | E-READ 已存向量 | 現行與單層參考 |
| `DIFF`、`CHRONOS` | 既有基線向量 | 數值參考 |

## 4. 閘門（TECH_STOP，全部在看任何臂的表現之前）

* G0 影像 sha 與 manifest 一致；GA `encode_image` tokens == `ln_post(hooked x12)[:,1:]`，max|d| ≤ 1e-4。
* GE（每條序列）：`CLP1|B6` vs E-READ `B6|OEWK|P|TOP25|MEAN`、`CLP1|F` vs `FINAL|OEWK|P|TOP25|MEAN`，max|d| ≤ 1e-5。
* 評估器對等：`INC`、`B6P`、`FP` 的 VUS/AP 對 E-READ DEV 逐序列 CSV，`DUAL_MAX` 對 E-READ DEV_DUAL CSV，max|d| ≤ 1e-9。
* **冒煙（已完成，執行前）：** 4 條 DEV 序列（A3×2、NAB_Art×1、MSL×1），GA 0.0；GE B6 7.43e-9、F 7.45e-9；評估器對等 ≤ 8.3e-17。
  冒煙只輸出對等值與無標籤的 R² 帳（λ* = 0.1；held-out benchmark R²(F→B6) 0.58–0.66），沒有輸出任何臂的 VUS/AP。

## 5. 指標、估計量與事前判定

* 指標：VUS-PR（主）、point AP、AP8（標籤 ±8 點膨脹後的 AP）。
* **主要 estimand：** PRIMARY = 非 Yahoo 7 個 benchmark（NAB_Art、NAB_AdEx、NAB_AWS、NAB_Traffic、NAB_Tweets、MSL、SMAP）等權平均的
  ΔVUS-PR = `CLP1|R` − C*，C* = {`CLP1|B6`, `CLP1|FC`, `CLP1|PCA`, `DUAL_MAX`} 中 PRIMARY 平均 VUS 最高者（在同一批資料上挑最佳對照，對候選不利）。
  兩種 95% CI：分層序列 bootstrap（10,000 次，seed 20261121）與 benchmark 層級 bootstrap（對 7 個 benchmark 平均差重抽）。
* 判定 `GO_SCOPED_ANALYSIS_ONLY` 需同時：
  * C1：主要 estimand 的**兩種** CI 下界皆 > +0.02；
  * C2：`CLP1|R` − `CLP1|RLS` 與 `CLP1|R` − `CLP1|RPS`（PRIMARY）序列 CI 下界皆 > 0；
  * C3：YAHOO（A1–A4）上 `CLP1|R` − C*_Y 的序列 CI 下界 > −0.02（C*_Y 為 YAHOO 最佳對照）。
* 否則 **`CROSSLAYER_RESIDUAL_CLOSED`**：A／B／C 不再提案。
* 即使 GO，也只允許寫成「有範圍限定的分析結果」，不是方法或確認。
* 描述性（不計判定）：R²／k 帳；R − 各對照（B6、FC、PCA、RP、B6C、DUAL_MAX、INC、SH、CAT、DIFF、CHRONOS）；FC − F、B6C − B6、CAT − B6、B6 − INC；三個指標、PRIMARY／YAHOO／ALL11。

## 6. 執行與禁止

* 一次性：`clp1_score.py` 以 claim 檔防重跑；之後 `clp1_metrics.py FULL`、`clp1_stats.py`。
* 永不：改方向、λ 格、k 規則、尺度、讀出；開 HOLD；用標籤選任何東西；結果後新增或刪除判定臂。事後分析一律標 POST-HOC。
* 成本：冒煙 157 窗 forward＋Gram 約 5 s；全量 12,294 窗推估 GPU forward < 15 分鐘；token 暫存約 19 GB float32（結束後刪除並記錄）。
* 程式雜湊見 `SEAL.sha256`（本提交）；run root `kuo:~/clp1_20261121/`。
