# M-G0 正式結果：度量擾動閘門（label-free）

- **封存：** `e15255b`（Amendment 2 ＋ `mg0_run.py`，以及 `mg0_run/SHA256SUMS_SEAL`）
- **執行：** kuo GB10，job `48226689-5b7a-4d6c-9299-36c7e757b950`，耗時 1065 s
- **授權：** owner 授權在 145 條快取的真實 token 上跑正式 M-G0。**M-G1 未獲授權。**
- **未讀內容：** 本次沒有讀任何標籤，也沒有計算 VUS／AP。

## 1. 主要判定

| 項目 | 結果 |
|---|---|
| **NAB 主要標籤** | **`MG0_DISTANCE_PERTURBATION_OBSERVED`**（Wcos 對 cos：41/45 條實質擾動，門檻 ≥ 5） |
| TECH_STOP | 無 |
| token sha | 145/145 符合 `token_manifest.json` |
| cos 與 MM-2 `AP_k3_ovl` 的 parity | 最大差 **0.0**（145 條） |
| Wcos fallback／CELL_FAIL | 0/435 |
| 6 臂 × 435 格 | 全部 OK |
| fit | 435/435 OK |
| 非有限分數 | 0 |
| 執行端 sha | 5 個檔案全部與封存值相同（`out/SHA256SUMS_RUN`） |

依 v1 §3.3，這個標籤**只代表 Wcos 改變了排序**。它不代表偵測增益，也不代表污染機制。

## 2. 分層（實質擾動條數／n）

| 對照 | NABDEV（11） | NABU（34） | NAB（45） | A3（100，次要） |
|---|---|---|---|---|
| Wcos｜cos（**唯一主要**） | 10 | 31 | **41** | 98 |
| C｜cos | 10 | 29 | 39 | 75 |
| WxΣ｜cos | 11 | 33 | 44 | 98 |
| Wxμσ｜cos | 9 | 30 | 39 | 91 |
| WcosR64｜cos（事後描述臂） | 10 | 33 | 43 | 100 |
| Wcos｜C | 10 | 32 | 42 | 96 |
| Wcos｜WxΣ | 10 | 33 | 43 | 95 |

NAB 中 Wcos 未被判為擾動的 4 條：
- `art_load_balancer_spikes`（ρ 0.960）
- `Twitter_volume_UPS`（ρ 0.950）
- `ec2_network_in_257a54`（ρ 0.977）
- `ec2_network_in_5abac7`（ρ 0.971，O1 0.740）

完整數字見 `out/mg0_summary.csv` 與 `out/mg0_per_series.csv`。

## 3. 必須和標籤一起讀的描述（不改判定）

### 3.1 擾動主要來自整體排序，而不是尾端

- 擾動判準是 ρ<0.95 或 O1<0.70 或 E≥0.20。三者分開計數時，NAB 的 Wcos｜cos 有 41 條擾動：
  - **35 條只觸發 ρ**；
  - 觸發尾端代理（O1<0.70 或任一方向 E≥0.20）的只有 **6/45**。
- NAB 的 Wcos｜cos 中位數：
  - ρ 0.917 [p10 0.653, p90 0.955]；
  - **O1 1.000** [0.566, 1.000]，O5 0.899；
  - E 兩個方向中位數都是 0。
- 也就是說，在多數序列上，**白化重排的是中低分的窗口，最高分的 1% 位置在容忍範圍內大致保留**。
- 6 條尾端擾動：
  - NABDEV：`exchange-2_cpc_results`（ρ 0.619，O1 0，E 0.88/1.00）、`exchange-4_cpm_results`（O1 0）；
  - NABU：`ec2_cpu_utilization_fe7f93`、`ec2_disk_write_bytes_1ef3de`、`ec2_disk_write_bytes_c0d644`、`iio_us-east-1_i-a2eb1cd9_NetworkIn`。

### 3.2 只做中心化（C）對尾端的擾動比 Wcos 更多

NAB 尾端觸發條數：

| 臂 | 尾端觸發 |
|---|---|
| C | 17 |
| WxΣ | 18 |
| Wxμσ | 16 |
| WcosR64 | 21 |
| **Wcos** | **6** |

在 A3，Wcos 為 10/100，C 為 14/100。可見全維白化之後再做 L2 正規化，對尾端的影響反而比單純中心化小。依 v1，C／Wx 只用來解釋，**不能把 C 或 Wx 的尾端變化當成 Wcos 的理由**。

### 3.3 Fit 診斷

- Ledoit–Wolf 的 shrinkage 很小，中位數 0.0006–0.0024。
- 條件數的中位數：
  - L 約 4.7–5.5e5，M 約 4.0–4.2e5，P 約 0.9–1.3e5；
  - NAB 最大值 4.1e6。
- participation ratio 的中位數：L 3.7–5.1，M 5.1–6.5，P 11.6–11.7。
- 1e-6·mean λ 的 floor **沒有截斷任何特征值**（n_floored = 0）。
- 真實 token 的條件數比合成 preflight（S1–S3：199–6995）高 1–3 個數量級。也就是說，全維白化會把極低變異方向，相對於最大變異方向，放大約 √cond ≈ 300–2000 倍（以標準差計）。這和 preflight S5「全維白化可能抬高雜訊下限」一致，但本次**沒有檢驗**這個機制。

### 3.4 P 尺度 patch 層級 ρ（中位數，描述）

| 對照 | NAB | A3 |
|---|---|---|
| Wcos｜cos | 0.926 | 0.924 |
| C｜cos | 0.942 | 0.974 |
| WcosR64｜cos | 0.821 | 0.870 |

## 4. 對下一步的含意（建議，非判定）

1. 依封存規則，M-G0 = OBSERVED，**可以申請** M-G1。是否授權由 Reviewer／owner 決定。本文件不寫 M-G1 協定細節。
2. **檢定力提醒。** v1 §5.1 的 ≥5/45 門檻假設擾動能轉成 VUS 變化。但本次只有 6/45 條是尾端擾動，其餘 35 條是整體 ρ 擾動，而且 top-1% 大致保留。若 M-G1 的效果主要來自這 6 條，依 §5.1 例 3，每條需要約 +0.15 的 ΔVUS，平均才能達到 +0.02。若 VUS 對中段排序較敏感，35 條 ρ-only 擾動也可能有貢獻。**這一點只能由 M-G1 回答，不能由 M-G0 推斷。**
3. 若授權 M-G1，建議先由 Reviewer 決定：
   - (a) 是否維持 Wcos 為唯一主臂；
   - (b) WcosR64 能否從描述臂升格，它的尾端擾動較多，但屬於事後臂；
   - (c) 是否把 C 列為同等的對照臂，因為只做中心化就造成 17/45 條尾端擾動，若 M-G1 有增益，必須能區分增益來自中心化還是白化。

## 5. 限制

- 只有排序擾動，沒有標籤，也沒有偵測指標。
- 擾動的 ρ 判準對整體排序敏感，所以 41/45 主要反映中低分區的重排。
- 白化 fit 在同一條序列的 pooled token 上進行（transductive，依 v1）。
- WcosR64 是受 preflight 啟發的事後描述臂，r = 64 在讀 token 前固定。
- 封存前跑過一次讀 3 條序列的 metric-blind smoke（Amendment 2 §B5），看到的只有 fit 診斷與狀態。
- stitched 向量留在 kuo 的 `$RUN/mg0_20261107/vectors/`，sha 列在 `out/mg0_vectors_manifest.json`。

## 6. 檔案（`mg0_run/out/`）

`mg0_gate.json`、`mg0_summary.csv`、`mg0_per_series.csv`、`mg0_patch_rho.csv`、`mg0_fit_diag.csv`、`mg0_cells.csv`、`mg0_parity.json`、`mg0_vectors_manifest.json`、`SHA256SUMS_RUN`、`run.log`
