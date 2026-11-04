# AUDIT-2 F-only — implementation preflight（封存候選）

> 回應 Reviewer 6633271354（`F_D1_DESIGN_ACCEPTED / IMPLEMENTATION_PREFLIGHT_GO / SEAL_PENDING_CODE_AND_FIXTURES / RUN_NOT_AUTHORIZED`）。
> 本輪所有運算都只用**合成資料**（kuo，CPU）。沒有讀真實 A3 的 token、影像、數值或標籤，也沒有訓練真實 probe。

## 1. 封存候選檔案

| 檔案 | 用途 |
|---|---|
| `audit2_core.py` | 幾何、標籤、null、CV、加權 AUROC、bootstrap、判定 |
| `audit2_f.py` | L0（不讀標籤）／L1 驅動程式 |
| `audit1_core.py` | AUDIT-1 封存版複本（ink、fg_frac），未修改 |
| `test_audit2_f.py` | 20 個合成 fixtures |
| `cost_probe.py` | 合成資料的成本探測 |
| `smoke2_build.py`、`smoke2_run.sh` | 合成端到端 smoke（假 RUN：100 條假序列、隨機 token、真實上游 render） |

sha256 見 `SHA256SUMS`。

## 2. preflight 找到的三個問題，以及 d1 的對應修訂（A1～A3）

| # | 發現（合成證據） | 修訂 |
|---|---|---|
| **A1** | d1 的「整組事件循環平移，且平移後每點距真實事件 > 16」在 A3 不可行。每條約 10 個事件時，約 100 個事件對 × 33 個禁止位移 ≥ T（1,680），多數序列找不到合法位移 | null 改為**逐事件重新放置**：每個事件區間依序放到一個均勻抽取的**合法**起點（區間 ±16 點內沒有真實事件，也沒有已放置的 null 事件）。合法起點由確定性枚舉得到，不做開放式搜尋；任一事件沒有合法位置 → 該 replicate 無效（fail-closed）；無效 > 5 → `F_PIPELINE_SUSPECT`。事件數與長度保留；標籤由全域時間決定，所以重疊窗口之間一致（F-T5、F-T2b） |
| **A2** | 上游 render 的每個窗口都有 matplotlib 座標框：第 0 列與第 0 欄 ink = 1.0，第 239 列／欄有淡的反鋸齒（F-T1c）。用 AUDIT-1 的定義（`fg_frac > 0`），一條 z = 0.5 的水平線會得到 69 個 ink patch；只有 15 個真正有線條 | F 用的 ink 定義改為：忽略外圈 2 px，像素 ink > 0.2 才計入。同一條水平線得到 15 個 patch。PIX 向量仍用原始 patch 像素（含框），與 CLIP 看到的輸入一致 |
| **A3** | 第一次 smoke（隨機 token）中，PIX 的 null AUROC 平均為 **0.681**，不是 0.5。原因是正例必定是「某一點的 stroke 所在 patch」，負例卻是「任何 ink patch」，兩者的幾何分佈不同。probe 學到的是選取幾何，不是異常 | 負例改為**幾何配對抽樣**：每個遠離事件的 patch column 以固定 seed 抽**一個**內部時間點，用與正例**相同**的 stroke 規則取 patch。修訂後 null 平均：CLIP 0.500、PIX 0.503（smoke） |

A2 對 AUDIT-1 的含意見 §5。

## 3. Fixtures（kuo 執行環境，上游 renderer 0be0fc5＋Phase R 修補）：**20／20 PASS**

- F-T0：`zseries` 與上游 `preprocess_time_series` 逐值相同。
- F-T1：時間 → 像素。每個抽樣點在預測座標 ±1 px 內都有 ink；尖峰頂點列誤差最大 1.35 px（n = 38）。
- F-T1c：座標框存在；F-ink 排除只有框的 patch。
- F-T2：
  - 每個非邊界尖峰都找得到正例（30／30）；
  - 頂點 patch 在每個重疊窗口都是正例。
- F-T3：事件 ±1 個 column 內沒有負例；正例都是 ink patch。
- F-T4：邊界事件不產生正例；負例抽樣有確定性。
- F-T5：
  - 重新放置有確定性、合法，並保留事件數與長度；
  - 過密時 fail-closed。
- F-T6：fold-0 的分數等於「只用訓練列擬合、套到被擾動驗證列」的模型（PCA、z-score、logistic 都只在訓練折內擬合）。
- F-T7：類別不足 → `F_NOT_EVALUABLE` 路徑。
- F-T8：加權 AUROC 與 sklearn 的 `sample_weight` 版本相同（含 ties）。
- F-T9：
  - 無資訊特徵：null 平均 0.500，observed 0.511，未超過 null 第 99 百分位；
  - 有資訊特徵：observed 0.942 > null 第 99 百分位 0.861。
- F-T10：7 個判定標籤都可達。

## 4. 合成端到端 smoke 與成本

**smoke（假 RUN）：**
- 正例 8,609、負例 8,597；每折正負例都在 1,675～1,769 之間。
- 結果：
  - CLIP（隨機 token）AUROC 0.497；
  - PIX 0.788；
  - Δ_F CI [−0.305, −0.277]；
  - null 平均 CLIP 0.500、PIX 0.503；
  - 判定 `F_PIX_MORE_DECODABLE`，符合隨機 token 的預期。
- PCA explained variance：CLIP（隨機）0.10、PIX 0.93。
- L1 給錯 manifest sha 時 exit 20（正確拒絕）。
- L1 wall 110 s（9 workers）。

**成本探測（合成資料，假設 270,000 訓練列、67,000 驗證列）：**
- 單次 fit：CLIP 5.2 s、PIX 4.5 s；
- 1,010 次合計：序列執行約 4,919 s，9 workers 平行約 547 s；
- 單一 worker 峰值 RSS 4.4 GB。

A2 會減少 ink patch 數，A3 讓負例數接近正例數，所以真實訓練列預期遠少於 270,000。

## 5. A2 對 AUDIT-1 的含意（假說，未在真實資料上驗證）

AUDIT-1 的 E（每欄可及 row 數）用 `fg_frac > 0` 定義，因此座標框讓第 0 與第 14 個 patch row **在每一欄都可及**，再經雙線性暈區擴張。

在 3 個合成窗口上，移除外圈 2 px 後，中位 E 從 144／160／160 降到 80／96／96，約少 64 列。這可能是 A3 中位 E = 208（門檻 200）的部分原因。

我**沒有**在真實 A3 影像上檢查，也**沒有**重跑 AUDIT-1（Reviewer：`NO_RERUN`）。若要確認，只需一個 label-free 的描述性檢查：在快取影像上計算有框與無框的 E。這只能寫成 AUDIT-1 的事後說明，不能改變它的封存判定。

## 6. 尚未做的事

- Reviewer 核對 SHA 與本文件後的 `SEAL_GO`；
- 真實 A3 執行的授權。
