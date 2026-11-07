# M-G0 S1–S5 數值 preflight 結果 — `MG0_NUMERIC_PREFLIGHT_PASS`

> **授權：** Reviewer 6704801752 的 `SYNTHETIC_NUMERIC_PREFLIGHT_GO`。純合成；0 token、0 標籤、0 模型、0 kuo。
> **封存：** commit `8feee31`（`MG0_PROTOCOL_v1_AMENDMENT_1.md` sha256 `3a4e7f83…0110`、`mg0_preflight.py` sha256 `5cfefc84…6e2c`），在執行前推送。執行時 sha 相同（`out/preflight_result.json`），沒有任何工程修正。
> **環境：** 本機 CPU，Python 3.11、numpy 2.4.6、scikit-learn 1.9.1、scipy 1.17.1、float64、`numpy.linalg.eigh`。Wall 2.8 s。
> **這只是數值／工程驗證，不是 `MG0_IDENTIFIABLE`，也不是任何偵測主張。**

## 1. 判定

| 案例 | 要求 | 觀測 | 結果 |
|---|---|---|---|
| 自檢（OEWK P vs 暴力迴圈） | max\|Δ\| ≤ 1e−12 | 0.0 | ✓ |
| S1 秩虧（500 × 896，rank 50） | 有限、條件數 ≤ 1e8、無 fail-closed | shrinkage 0.098；條件數 273；0 個特徵值被下限截斷 | ✓ |
| S2 重複（1,407 × 4） | 同上 | shrinkage 0.040；條件數 199；fit 0.344 s | ✓ |
| S3 outlier（2% 沿 3 方向） | 同上 | shrinkage 0.027；條件數 6,995 | ✓ |
| S4 等向（正對照） | ρ(s_Wcos, s_C) ≥ 0.999 | shrinkage 0.9965；**ρ = 0.99996** | ✓ |
| S5 方向性 nuisance（負對照） | ρ(s_Wcos, s_C) < 0.99 | **ρ = 0.021** | ✓ |

全部通過：**`MG0_NUMERIC_PREFLIGHT_PASS`**。

## 2. 描述（不影響判定；不得用來回頭修改協定，除非另行揭露）

1. **S3：outlier 方向被白化大幅壓低。** 3 個 outlier 方向經 W 後的增益，只有隨機方向中位數的 0.0144–0.0147 倍（約壓低 70×）。在數值上，這正是「協方差吸收重複出現的大偏差之後，該方向被壓低」的機制；它與 v1 §5.3 的污染假說方向一致，但這只是合成的代數現象。
2. **S5：Wcos 大幅改變排序，但沒有找回植入的異常。** 合成 AUROC（9 個植入 patch）：C 0.493、Wcos 0.410。
   - 可能的原因（由構造推得，**未另行檢驗**）：完整白化把 863 個只有背景雜訊（std 0.1）的方向放大到單位變異。白化後的 token 在 896 維中幾乎兩兩正交，最近鄰距離被等向雜訊主導，單一方向的訊號被稀釋。
   - 這是與最接近先例的一個**設計差異**：Mahalanobis PatchCore 先降維再白化（2605.27748 §3：reduced feature space）；本協定的 Wcos 是全維白化。
   - **本結果是在封存之後、看過合成輸出才觀察到的。** 若 Reviewer 認為應加入降維白化臂（例如只白化前 r 個主成分、其餘丟棄），那是**事後**、受合成結果啟發的修訂，必須揭露，而且不得用真實資料選 r。我**沒有**自行修改協定。
3. **S4：** 等向資料下 LW 的 shrinkage 接近 1，W 接近純量乘單位矩陣，所以 Wcos 退化為 C（ρ = 0.99996），符合預期。

## 3. 成本 preflight（實測＋估計）

- **實測：** LW＋eigh 在 5,628 × 896 上 0.344 s；P 尺度的 OEWK pairwise 在 n = 25、N = 225 上 0.196 s（本機 CPU，`cpu_count` 見 JSON）。
- **估計（不是量測）：**
  - fit 成本約與列數 × d² 成正比。NABU 最長的序列有 262 窗 × 225 = 58,950 列，約為 S2 的 10.5 倍。
  - pairwise 成本約與 n²·N²·d 成正比。n = 262 時約為 n = 25 的 110 倍，每臂每尺度約 22 s CPU。5 臂 × 3 尺度，在單機 CPU 上約為十幾分鐘到數十分鐘，GPU 更快。
  - 正式執行時會實測並記錄。

## 4. 下一步

- 正式 M-G0（145 條真實 token）需要 owner 決定資料存取。依 Reviewer 6704801752，本 PR 的審查不授權 token cache。
- 請 Reviewer 判斷 §2.2 的設計差異：是否要在封存前加入降維白化臂（標明事後），或維持全維 Wcos 為唯一主臂。
