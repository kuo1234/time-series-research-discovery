# AUDIT-1 協定草稿 d0 — 官方列讀出 vs 影像前景讀出（單一 operator-level 反事實）

> **狀態：草稿，未封存，未授權執行。** 回應 Issue #60 Reviewer comment 6628063231（`ERRATA_MERGE_GO / AUDIT_1_REVISE_BEFORE_SEAL / RUN_NOT_AUTHORIZED`）的要求：交一份「最小、可失敗、可停止」的協定。本輪只寫文件，以及在**純合成資料**上執行代數 fixtures（`fixtures/test_audit1_readout.py`：17/17 PASS）。沒有讀 token、影像或標籤，沒有用 GPU。
> 即使 Reviewer 判定 GO，執行仍需 owner 另外明確授權。

## 1. 唯一的問題

在**同一張固定的 15×15 融合分數圖**上，只更換列讀出：把上游的「每欄最高 60 個 row 平均」（R_off）換成「只在影像前景可及的 row 上取最高 min(60, E) 個的平均」（R_fg）。這會不會改變 Yahoo A3 的 VUS-PR？

- 這是 C 層（列／時間讀出，H-F1／H-F5）的 operator-level 反事實：encoder、token、記憶、距離、融合都完全不變。
- **A（特徵／context）與 B（參考匹配）不在 AUDIT-1 內**（§8）。理由有三：它們只能得到關聯性結論；需要 GPU 級的 pairwise 計算；Reviewer 要求最小協定。

## 2. 資料與輸入

| 項 | 內容 |
|---|---|
| 主要母體 | Yahoo **A3 100 條**（已讀；每條 25 窗口）。事前選它的理由：序列數足夠；H-F1 預測的「平坦段小振幅點異常被背景稀釋」正是 A3 的型態 |
| 次要（只描述，不判定） | NABDEV 11、NABU 34（L1 中排除沒有標註事件的 1 條；VUS 無定義） |
| Token | kuo `mmd_tokens_w240/<group>/<series>.pt`；逐檔 sha256 = 已提交 `mm/mmd/out/token_manifest.json` |
| 影像 | `$RUN/VLM4TS/results/<ds>/<f>/<f>_line_img.npy`（只用來算 ink 遮罩） |
| Parity 參照 | 已存的 FIXED raw 時間向量（E-ALIGN／E-CONFIRM 的 score npz；路徑與 sha256 在封存時列出） |
| 標籤 | 只在 L1 讀取（已讀資料）；讀取時記錄 sha256 |

## 3. L0：label-free 管線（CPU only；不 import CLIP、不 encode、不用 GPU）

每條序列依序執行：
1. 載入 token [n, 225, 896]，用上游 `multi_scale_aggregation` 算出 L／M；
2. 以 M0 median 記憶（上游，含 query 窗口）算 L／M／P 三個尺度的分數；
3. L／M 經 FIXED harmonic（`isin(idx)`）回投，再以 (L+M+P)/3 融合並做 `nan_to_num`；
4. 用上游 `F.interpolate(..., (240,240), 'bilinear')` 上採樣；
5. 對每個窗口算三種讀出：
   - **R_off**：上游 `aggregate_anomaly_map(·, 0.25)`；
   - **R_fg**：`fixtures/audit1_readout.py: readout_masked`，配 `fg_masks(img, thr=0)`。某 pixel row 可及，若且唯若它的雙線性來源 patch（權重 > 0）中至少有一個 `fg_frac > 0`。在可及 row 中取 stable 排序的前 min(60, E) 個值求平均；E = 0 時退回 R_off 並標記；
   - **R_pl（placebo）**：每欄可及 row 數與 R_fg 相同（同一個 E），但遮罩是一段起點均勻隨機的連續 row 帶；seed = 20261104 + 序列序號；
6. 三種讀出各自經上游 `stitch_anomaly_maps` 的縫合與 `align_anomaly_vector`，得到時間向量 s_off、s_fg、s_pl。

**遮罩只來自影像，不碰任何標籤。**

**L0 自檢（fail-closed）：**
- s_off 對已存 FIXED 的 max |Δ| ≤ 1e−6；
- 每欄 R_off 的 contributor 重建誤差 ≤ 1e−9；
- E 的分佈與 E = 0 的欄數要報告。

L0 的輸出（三個向量、每欄 E、旗標、所有輸入的 sha256、軟體版本）寫完後立刻計算 sha256 並推送。L1 只能讀這份已雜湊的 L0，不能修改它。

## 4. L1：估計量與判定（只在 L0 雜湊之後）

- 指標：VUS-PR，定義同 E-CONFIRM：TSB-AD `generate_curve(label, score, win, 'opt', 250)[7]`，`win = find_length_rank(value, rank=1)`。AP 為次要。
- **主要：** Δ_fg = 序列平均 [VUS(s_fg) − VUS(s_off)]，A3 100 條。
- **特異性（直接配對 contrast，回應 C1）：** Δ_spec = 序列平均 [VUS(s_fg) − VUS(s_pl)]。
- 統計：以序列為單位的 paired bootstrap，10,000 次，seed 20261104，percentile 95% CI。
- **最小實質效果 δ = 0.01 VUS-PR**（事前固定；是 E-LAYER／E-HYB 非劣界 0.02 的一半）。

| 判定（互斥、窮盡，依序判斷） | 條件 |
|---|---|
| `C_READOUT_DILUTION_SUPPORTED` | Δ_fg ≥ δ，且 CI(Δ_fg) 下界 > 0，且 CI(Δ_spec) 下界 > 0 |
| `C_GAIN_NOT_FG_SPECIFIC` | Δ_fg ≥ δ，且 CI(Δ_fg) 下界 > 0，但 CI(Δ_spec) 下界 ≤ 0 |
| `C_READOUT_HARM` | Δ_fg ≤ −δ，且 CI(Δ_fg) 上界 < 0 |
| `C_NO_MATERIAL_EFFECT` | CI(Δ_fg) 完全落在 (−δ, +δ) 內（以事前界限判定等價，不用 p > 0.05） |
| `C_INCONCLUSIVE` | 其他所有情況，包括 CI 太寬、無法判定（CI 寬度一律報告） |

**可以結論：** 在 A3（已讀）上，同一張分數圖換成影像前景讀出後，VUS-PR 改變了 Δ_fg，而且這個改變是否超過同大小的隨機遮罩。

**不可結論：**
- encoder 或 attention 是原因（全文不使用任何 `ENCODER_CAUSE_*` 標籤）；
- 前景讀出在未讀資料上較好；
- 這是新方法的改進。

若判為 `C_READOUT_HARM`，解讀為「背景 row 帶有有用的證據」（與 PONLY 在 A3 較好、L／M 在 NAB 較好的取捨一致），不是失敗。

**次要描述（不判定）：**
- NABDEV／NABU 的同一估計量；
- 每欄 E 的分佈與 E < 60 的欄比例；
- fg_frac 門檻 {1/255, 0.1} 的敏感度；
- 固定 α = 0.01 的 Orion event F1。

## 5. 停止規則（任何一項 → 停止，不重試、不換資料、不改規則）

| 代碼 | 條件 |
|---|---|
| `TECH_BLOCKED_DATA` | token sha256 不符；影像缺漏或窗口數 ≠ token 的 n；s_off parity > 1e−6；融合圖非有限值 > 1% |
| `TECH_BLOCKED_ENV` | 影像 CPU 重繪與快取不是逐位元相同，且 kuo 的 matplotlib／Pillow 版本不是釘選的 3.10.7／12.0.0（環境差異，不是機制失效） |
| `TECH_BLOCKED_PROVENANCE` | 版本相符但重繪仍不同（快取影像來源不明） |
| `INSUFFICIENT_DATA` | 通過 preflight 的 A3 序列 < 90 |

## 6. 上限與成本

- CPU only；wall ≤ 60 分鐘；RSS ≤ 16 GB；輸出 ≤ 1 GB；單一 job。
- M0 是 query 對單一 median 窗口的匹配，每尺度只有 n·225² 次 896 維內積（A3 每條約 1.1×10⁹ FLOP，NABU 最大約 1.2×10¹⁰），**不需要 pairwise**。
- `fixtures/` 的 `eligible_rows` 是逐像素的參考實作，速度太慢；正式 runner 必須用向量化版本，並在合成 fixtures 上證明兩者逐元素相同，之後才能封存。

## 7. 封存前還要完成的事（尚未做）

1. 向量化 runner，並對 fixtures 做逐元素等價測試；
2. 列出 parity 參照檔的路徑與 sha256（從 repo 已提交的 manifest 取得）；
3. 列出 VUS 實作的來源檔與 sha256；
4. 封存：協定＋runner＋tests＋SHA256，推送後才可申請執行。

## 8. 延後項目（不在 AUDIT-1；之後需另一份協定）

- **A（特徵／context）：** 只能得到 `CONTEXT_ASSOCIATION_ONLY`。若要做，「全正常窗口」對照必須與非事件 column 明確不重疊；沒有同圖 pixel-preserving attention 介入，就不得稱 encoder 原因（Reviewer C2）。
- **B（參考匹配）：** 必須先定義 eligible reference 與「重疊／同事件／另一事件」的無歧義 mapping、事件與背景的 matched contrast，以及正負對照；只有命中率或距離 margin 時，只能標 `MATCHING_ASSOCIATION_ONLY`；樣本不足時 fail-closed（Reviewer C3）。
- **CLIP mean／std 正規化：** 另案處理，不與讀出混測。
