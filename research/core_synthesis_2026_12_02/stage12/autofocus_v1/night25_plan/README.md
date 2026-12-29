# NIGHT25　複核高分誤報，保護短峰與持續長段

**原機直接開工。** NIGHT24 沿原封存進行，無須等它結束。新工作目錄、收據與裝置鎖分開，GPU 若衝突先排隊。這輪不動部署、論文或 VLM。所有面板已曝光，目標為 All870 原生 VUS-PR 嚴格超過 .70。

1. 讀 [NIGHT23 正式包與 L4X870 審查](REVIEW.md) 和 [工單與依賴](jobs.csv)。先做 S0 回歸。原機判斷可沿用哪些逐點快取。沒有新權重、訓練或數值偵測器。
2. [執行規約](PLAN.md) 的 CPU 排名與候選清單、GPU 合成反證可以同時開始。原機先封全部盲規則。隔離的 CPU 枚舉在候選及支持封存後進行，結果不得回流決策。先報可動量，再跑正式 870。GPU 需通過合成條件，未過仍要交 CPU。
3. 依 [驗收與回傳](RETURN.md) 同時報完整分數、逐件保護、誤報、作者 F1 和失敗原因。請打包 **night25_results_v1.zip** 與外部 **night25_results_v1.zip.sha256**，發新 Pre-release，回下載驗證後留言 PR #128。嚴禁上傳私有分數或標記。

|工單|要回答的問題|入口|
|---|---|---|
|P25 / W25|W960 的優勢能否在保留純短的條件下重現|[review25.py](review25.py)、[controls25.py](controls25.py)|
|Q25 / C25|只靠已有圖欄能否判斷高分框值得降分|[review25.py](review25.py)、[edge25.py](edge25.py)|
|G25|遮住中央配背景，再交換中央，能否認出視覺上常見的高分內容|[layout25.py](layout25.py)、[transport25.py](transport25.py)|
|U25|規定只能動空框時，能否過線，誤傷一個真框多貴|[upper25.py](upper25.py)，只准評估端使用|
|A25|等框等點能否把一個可疑長框換給外面的持續訊號|[rescue25.py](rescue25.py)，獨立警報支線|

### 原型與重播入口

Python 3.12，NumPy 1.26.4。雲端已跑公開彙總核對、9 個小測例與私人 J14 的幾何、風險及有限動作診斷。下列原型不含正式偵測器、模型、權重、原始資料或私有載入器。原機補接畫圖、模型、評分、分機與驗收，執行所有新正式實驗。無須另取私人診斷包。

```bash
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B -m unittest -v test_night25
# 可選，第一行讀 NIGHT23 preview 和 L4X870，第二行讀 NIGHT23 完整與 preview
python3 -B replay.py /path/to/release_zips
python3 -B final23.py /path/to/release_zips
```

單檔示意。cap_mask 是原 J14 的 CAP240 警報，wide 為兩格網 W960 XA 分位，short 為帶支持檢查的 W60 最大分位。render_input 僅允許傳入製圖器。encode 回傳 [controls25.descriptor](controls25.py) 的矩陣。正式版按 tile 快取，串流彙整，另存見證供開標前反序重算。

```python
import review25 as rv
from layout25 import tiles
from transport25 import check_parent

q = rv.queue(j14, cap_mask)
x = rv.x960(j14, wide, short)
c = [rv.cached(b, wide, short) for b in q]
domains = [tiles(len(j14), b) for b in q]
side = [any(not (l and r) for _, l, r in (t or [])) for t in domains]
votes = [check_parent(t, render_input, draw, encode) for t in domains]
curves, agree, careful = rv.revised(j14, x, q, c, [v[0] for v in votes],
                                   [v[1] for v in votes], side)
```

若 GPU 未跑，獨立用 rv.apply(j14, q, c) 產生 CACHE5。不可把未執行的 REVIEW5、BRIDGE5 假報成沿用基準。
