# NIGHT24　全量 870 檔的視覺時序與固定名額重排

**給原機的交接**　請在獨立目錄執行。NIGHT23、L4X870 繼續依原鎖結案，兩者結果均不進 NIGHT24 選參數。原機負責全部運算，包括單元測試、原型對照、GPU、原生計分、統計、驗收及回傳。雲端只交付研究、規約與小型參考程式，沒有跑原型或新實驗。

1. 先看 [研究依據與 0.70 上限](RESEARCH.md)、[CPU 主規約](PLAN.md)和[工單依賴表](jobs.csv)。目標是 All870 原生 VUS-PR 嚴格大於 0.70，同時查明逐事件代價。各面板都曾曝光。
2. 研究備忘錄第 3、4、5、6、7 節依序對應 A24、B24、D24、E24、C24。先鎖輸入與方法。快取齊時 PATH、STATE 分機並行，幾何驗算與 [GPU 支線](GPU.md) 可同時準備。固定名額重排與校準共用前兩路的中間結果。三條主曲線只用既有 L4 g21 描述與 J14，GPU 延後不擋 CPU。
3. 依 [評估、上限和決策](EVALUATION.md) 先封盲輸出再評分。依 [回傳清單](RETURN.md) 將匿名彙總與公開驗收器打包成 **night24_results_v1.zip** 及外部 **.zip.sha256**，發新 Pre-release，下載重驗後回報 PR #128。

|公開原型|用途|
|---|---|
|[path24.py](path24.py)|不重疊的兩段參照、往返核對、受限對齊與逐欄代價|
|[state24.py](state24.py)|有序對表示、邊界篩選、動態規劃分段、段外實例投票|
|[rank24.py](rank24.py)|g21 幾何、支持分組、重排及前 1% 雙取整保護|
|[controls24.py](controls24.py)|三條主臂及 34 條拆解或負對照，合計 37 條新曲線|
|[inverse24.py](inverse24.py)|多視圖覆蓋矩陣、非負稀疏分量與分段分量、方向投影|
|[zoom24.py](zoom24.py)|跨圖中央遮罩、重畫清單、留相位觀測、直接回投及兩個候選位置|
|[envelope24.py](envelope24.py)|隔離評估端的樂觀上界、來源重抽和 Holm3|
|[test_night24.py](test_night24.py)|交由原機先跑的小型測例，另需補原機整合測試|

### 執行入口

Python 3.12、NumPy 1.26.4。先用原機受控環境從本目錄執行。禁止用 -O。此處沒有正式資料載入器、模型權重或逐點封存。

```bash
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B -m unittest -v test_night24
```

```python
# 私有轉接器只傳入一條匿名原分和指定的同檔 L4 圖欄。
from rank24 import predict
from controls24 import family
bank = {60: (starts60, g21_60), 240: (starts240, g21_240)}
main, evidence, witnesses = predict(j14, bank)
all_curves, _ = family(j14, bank)  # 小樣全臂核對，已包含三主臂
```

正式版需由原機實作分塊、共享中間結果及獨立逆序重播。請勿直接以慢版逐檔重複跑 37 次。未提供另一份私用包也能讀取全部規約。若小樣出錯，保留失敗證據，修正並重封後再擴算。雲端發布的 night24_plan_v1.zip 是本目錄的快照，與原機未來的 results ZIP 分開。
