# NIGHT33｜長段與短脈衝能否共存

**原機唯一工單。真實 U350 先行，通過的分支才補 520。** 保留 MIX 互斥主線，並行 NEST 父子事件、INTRA_ONLY 獨立類別及 SHIFT_CHILD 錯位對照。共用 W240，新增 CLIP 讀圖為零。局部尺度另算圖價。尚無 NIGHT33 新成績，維持 `KEEP,BASELINE,0`。

[33 項派工](jobs.csv) · [長短共存與歷史查重](NEST.md) · [其餘機制](METHODS.md) · [門檻和交付](RETURN.md) · [歷史重算](history.csv) · [原機橋接](site33.py) · [CPU](run33.py) · [派工與放行](gate33.py)

## 直接交給原機 Luna

> 使用 [night-runner](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-vit-night32-98a083ca/night-runner.skill) 接手 NIGHT33，以本包覆蓋 N32 範例。先看站點卡、有效收據及在途，不重領。BU 接真實 U350 對照，VU 同步交 W240 長檔。到件即並行 JU（MIX）、IU（INTRA_ONLY）、NU（NEST、SHIFT_CHILD）、XU（其他控制）。EU 到件後接 ENU，共存線不等任何小窗。JU 封好另送 QU，LU 與 HU 並發，TU 只接兩點交集。分線驗收，依 gate33.py 只補獲准分支及必要對照的 New472＋Tuning48，U350 不重跑。按事件接續到匿名交付，負結果也交。不要全軸小窗、改臂、部署或合併。

若有舊工作在途，原派工者先收妥。只沿用同實作、同鍵的特徵與已驗收件。MIX、INTRA_ONLY 需包含本包的三個 8 點格欄位。缺欄時用原 W240 快取補 CPU 解碼，比對原 score，不重新買圖。不得拼接不同父根或沿用舊放行決定。切分採 N32 同版名冊。

## 入口

Python 3.10+ 和 NumPy。公開 ZIP 不含原始資料、站點卡、renderer、模型、已封 G21、排程器或 TSB_AD 原機計分器。以下在解壓的 night33_plan 內執行。第一條只列可派任務，原機依收據和共享鎖啟動。測試是開發檢查，無須擋住真實資料。

```bash
python3 -B gate33.py
python3 -B gate33.py VU BU
# 選用
sha256sum -c SHA256SUMS
python3 -B -m unittest -q test33 test_nest
```

每個 worker 只處理單檔，所有路徑在原機私有目錄，寫入是原子硬連結，既有輸出不覆寫。已有原子收據框架可直接呼叫同名函式。CPU 不啟 CUDA，BLAS／OMP 各單緒。

### 1　VU、JU、IU、NU、XU

VU 讀 [N21 G21](https://github.com/kuo1234/time-series-research-discovery/blob/039c834b7f95df1c6cbc0dc7fd07050dd18d6352/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night21_plan/space21.py) 的 W240 規則整圖。每張 L4、8、12 各取 15 欄 × 30 維。若缺，依下節補必要 W240，原始 G29 能量、15 維分數或合併欄不能替代。原機把同檔圖庫接到 get(width,start)，回傳 FP32 [3,15,30]，層序 4、8、12，起點從 0 算。下列 Python 範例中的 get 和 n 由站點提供。

```python
from site33 import global_input
from io33 import write
write('input.npz',global_input(n,get))
```

`input.npz` 僅 n 整數純量及 phase0、phase1，形狀 [3,g,15,30]，g 各為 floor(n/240)、max(0,floor((n−120)/240))。不加尾圖。每張三層同一次前向，白圖另記。

```bash
python3 -B run33.py scan input.npz mix.npz
python3 -B run33.py scan input.npz INTRA_ONLY.npz --arm INTRA_ONLY
python3 -B run33.py scan input.npz NEST.npz --arm NEST
python3 -B run33.py scan input.npz SHIFT_CHILD.npz --arm SHIFT_CHILD
for arm in L4 L8 L12 DROP4 DROP8 DROP12 FREE MAX PULSE STATE ORDER NO_PULSE NO_STATE NO_ORDER SHIFT_ORDER
do
  python3 -B run33.py scan input.npz "$arm.npz" --arm "$arm"
done
```

以上列出每件的命令，各檔、各臂按表並行。四個結構答卷必須同源，只有 mix.npz 可申請局部圖。[ENU 接線](NEST.md) 直接讀四份 NPZ。

### 2　QU、LU、HU、TU

```bash
for p in CONTEXT W90 W120 W180 HIGH90 HIGH60
do
  python3 -B run33.py ask mix.npz --policy "$p"
done
```

只在已封 MIX 下，按相同檔、寬、起點、像素、模型及平台鍵取聯集。每列 [寬,起點一,起點二]。CONTEXT 是三個同中心控制的子集，不再買一次。HIGH90 與 HIGH60 同中心。只允許 HIGH60 或後續 SPLIT 要 W60。零請求仍交完整原答。TU 在 HU 答卷封好後才發第三張。新圖工作走共享 GPU 鎖。

已有描述直接用。缺件可用 [night10 cache.py](https://github.com/kuo1234/time-series-research-discovery/blob/039c834b7f95df1c6cbc0dc7fd07050dd18d6352/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night10/gpu/cache.py) 的已初始化模組 g，先 `g.net.requires_grad_(False).eval()`。呼叫 `site33.extract(g,batches,debit,emit)`。batches 同寬跨檔按凍結名冊和起點打包，每批 1…32 項 (私鍵, 已按原協議正規化的一維裁段)。原序列只在繪圖側使用。debit(real,pad,white) 每次前向前扣圖，含失敗，emit(key,raster,G21) 只交私有庫。固定 FP32、同平台、同批組，關 autocast 和 TF32。原機先查授權取圖鍵，留存實際讀圖收據，不可把未授權的全軸庫混入選址。

```python
from site33 import packet
from io33 import read,write
from multiscale import GRAPH,PAIR,POLICIES
m = read('mix.npz',GRAPH)
for p in POLICIES:
    write(p+'.views.npz',packet(m,p,get))
```

```bash
for p in CONTEXT W90 W120 W180 HIGH90 HIGH60
do
  python3 -B run33.py pair mix.npz "$p.views.npz" "$p.npz" --policy "$p"
done
python3 -B run33.py ask HIGH60.npz --policy SPLIT
```

依 [60,起點] 補 TU。同一個原機 Python 環境用 `write('third.npz',packet(read('HIGH60.npz',PAIR),'SPLIT',get))`。即使零張也可執行。各局部答卷都交 score 和 mirror，實際請求須核父鍵與封存清單。輸出 key 為 io33.digest 的陣列摘要。

```bash
python3 -B run33.py split HIGH60.npz third.npz SPLIT.npz
for p in HIGH90 HIGH60 SPLIT
do
  python3 -B run33.py combine mix.npz CONTEXT.npz "$p.npz" "C_$p.npz" --policy "$p"
done
```

### 3　隔離驗收與後續派工

EU、ENU、EL、EH、ET 按 [RETURN](RETURN.md) 建 U350 收據。EX 獨立跑，不擋 GATE。下例的 ROOT 為原機預先封好的 U350 父根。傳入已驗收或終態的任務名，勿自行填報未完成工作。

```bash
python3 -B gate33.py BU VU JU IU NU QU EU ENU LU HU TU EL EH ET GATE --receipt u350.json --root "$ROOT"
```

VR 及以後只接放行分支。後續每次都附相同收據與根。共用 W240 只跑一次。未放行寫 NOT_RUN 與原因。若只有 NEST 通過，跑 VR、BR、JR、IR、NR、ER、ENR，不發任何小窗。若只有 HIGH60 通過，僅需 HIGH90、HIGH60 及共用父件。若只過 SPLIT，兩圖版仍為必要對照。若兩線同過，再讀已封答卷組合。無需重跑 U350 或重建全軸小窗。
