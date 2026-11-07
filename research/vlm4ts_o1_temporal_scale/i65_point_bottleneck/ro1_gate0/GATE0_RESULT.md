# RO-1 v2 Gate 0 結果 — `RO_PURE_NOT_IDENTIFIABLE`

> **授權與範圍：** owner 授權的本地 CPU 純合成執行（2026-11-07），Reviewer 尚未核對 RO-1 v2。未碰 kuo、token cache、真實資料或標籤，0 CLIP、0 GPU。
> **封存：** `GATE0_SEAL.md` sha256 `2341c841…6353`、`gate0_run.py` 原始 sha256 `f4498f3a…7b60`，於 commit `d0ec3ca` 執行前推送。
> **兩次工程修正（不改設計）：**
> 1. run-1 卡住：主程式覆寫 `sys.argv` 後，multiprocessing 的子程序讀到錯誤路徑。修正後 sha `a2c9906d…3e34`（`SHA256SUMS_RUN2`）。
> 2. run-2 在彙總時出錯：`DataFrame.map` 是方法，欄位必須用 `df["map"]` 存取。最終 sha `aeaf5e1e…a32a`（`SHA256SUMS_RUN3`）。
>
> 宣告、門檻、operator 都沒有改。報告的所有輸出都來自 run-3（`out/` 在 run-3 前清空重算）。Wall 192 s。

## 1. 判定

依 `GATE0_SEAL.md` §5：
- G0-a 通過；
- G0-b 在兩個邊界都通過；
- G0-c 在 FUSED_OR 邊界**未通過**。

所以判定為 **`RO_PURE_NOT_IDENTIFIABLE`**。依 RO1_PROTOCOL_v2 §6，**不進入真實資料**；Gate 1／2 不申請。

| 檢查 | FUSED_OR | FUSED_MEAN | 門檻 |
|---|---|---|---|
| G0-a：FIXED VUS 與 Addendum 2 的 max\|Δ\| | 0.0 | 0.0 | ≤ 1e−9 ✓ |
| G0-a：自寫 mean-stitch 與上游 `stitch_anomaly_maps` | 0.0 | | ≤ 1e−12 ✓ |
| G0-a：nearest 與 `np.kron` | 完全相同 | | ✓ |
| G0-b：FWHM 中位數，FIXED → GIR | 29.5 → **8**（×0.27） | 27 → **4**（×0.15） | ≤ ×0.70 ✓ ✓ |
| G0-c：VUS（s = 0.01），FIXED → GIR | 0.7528 → 0.7594（**+0.0066**） | 0.7213 → 0.7594（+0.0380） | ≥ +0.03 ✗ ✓ |
| 常數圖：GIR 與 FIXED 的 max\|Δ\| | 0.0 | | 協定 §3 的性質成立 |

## 2. 描述（不影響判定）

在 specified oracle 下，s = 0.01、24 條平均：

| 讀出 | FUSED_MEAN VUS／AP | FUSED_OR VUS／AP | P_ONLY VUS／AP | FWHM（MEAN／OR／P） |
|---|---|---|---|---|
| FIXED（bilinear＋mean） | 0.721／0.191 | 0.753／0.195 | 0.767／0.211 | 27／29.5／20 |
| GIR（nearest＋min） | 0.759／0.152 | 0.759／0.158 | 0.773／0.167 | 4／8／4 |
| NN_MEAN（nearest＋mean） | 0.754／0.138 | 0.781／0.170 | 0.787／0.177 | 20／24／16 |
| BIL_MIN（bilinear＋min） | 0.799／0.236 | 0.787／0.222 | 0.822／0.270 | 16／17／10 |

## 3. 解讀

1. **寬度大幅變窄，指標幾乎沒有跟著變好。** GIR 把響應寬度縮到 4–8 點（相位互補交集的代數預測是 4 點），但 VUS 只多 +0.007／+0.038。零容忍 AP 反而**下降**：0.19 → 0.15–0.16。
   - 原因（由定義可推得，未另外量測）：nearest 上採樣讓每個窗口內 16 px 的值完全相同；跨窗取 min 之後，事件附近會留下約 4 點的**同分平台**，峰值偏移 −2。同分平台讓逐點排序無法把事件點排在鄰點前面。
   - 結論：在這個 oracle 下，「FWHM」不是 VUS／AP 的好代理量。這也呼應 Reviewer R1 的提醒：FWHM > 24 不能直接推出 VUS 會受損。
2. **RO-PURE（GIR）在本設定下無法作為讀出瓶頸的有效檢驗**：它在 oracle 中都產生不了 +0.03 的 VUS 差。即使把它用在真實資料上，`NO_MATERIAL_EFFECT` 也只會是預期中的結果，無法區分任何假說。
3. **BIL_MIN 的 oracle 增益較大**（VUS +0.03～+0.08、AP +0.03～+0.06），但它是**看過結果之後**才看到的描述性臂。依封存規則，**不得**把它改升為主要 operator 再進真實資料。若要測，需要另立協定，並揭露它是事後挑選的。
4. 結合 Revision 1 的 D1：在 FIXED 管線下，融合之後的時間重建（bilinear、stitch）在 VUS 上的 oracle 空間本來就小。oracle 的 FIXED VUS 0.72–0.75 與 DIFFLIKE 0.93 之間的差距，**在這個測試裡沒有被證明可以由融合後的讀出取回**。可能的來源包括 L/M 回投、同分與平台結構、或 VUS 標籤延伸的交互作用，都尚未辨識。

## 4. 對路線的含意（建議，非判定）

- 依協定：RO-1 的主要臂停止；Gate 1／2 不申請；RO-INK 不單獨執行（它原本就是次要、探索臂，不是替代 gate）。
- Issue #65 的讀出優先順序，應從「融合後的時間重建」收窄為：「讀出影響在這個 oracle 下可以量到，但最容易操作的純讀出 operator 無法在 VUS 上產生可檢驗的差異」。
- 讀出線中尚未測的只剩 L/M harmonic 回投（D1）。memory／metric 仍是競爭路線。下一步由 Reviewer／owner 決定。

## 5. 檔案

- `GATE0_SEAL.md`、`gate0_run.py`、`SHA256SUMS_SEAL`、`SHA256SUMS_RUN2`、`SHA256SUMS_RUN3`
- `out/gate0_result.json`、`out/gate0_summary.csv`、`out/gate0_per_series.csv`、`out/gate0_psf.csv`、`out/gate0_psf_summary.csv`
