# NIGHT34｜保留 RES_RX，分開診斷、提名與交付

**交給本地 Luna 的單一工單。** [34 項派工](jobs.csv) · [歷史核對與方法](METHODS.md) · [驗收、擴量與自主研究](RETURN.md) · [派工查詢器](dispatch34.py) · [盲端](run34.py) · [隔離計數](eval34.py)

> 用 [night-runner](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-vit-night32-98a083ca/night-runner.skill) 接 NIGHT34，以本包取代手冊中的 NIGHT32 範例數字。先看站點卡、同版收據和在途。同步派 B34、G35、V35、O35、P34、S34、T34、X34，先送可用的真實長檔。前四條查基準與固定 35 檔，P34、S34 直接用已封 U350，T34 盤 B24，X34 登記本地研究。不要等診斷全結束才開始其他盲端。RES_RX 原分、J14、M2、主次位置、O 與鎖全部唯讀。封存後才隔離評估。依各分支收據只補獲准的 R520。允許本地端自行追查問題、改進或新增研究並平行派工，另留探索紀錄。成功／失敗都掛接續，負結果也交，直至匿名交付或具體缺件。

原生 VUS-PR 基準取同批原機 RES_RX，U350 為 .717790779，All870 為 .708451872。**本輪不改這條排名，原生分數應逐檔相同。** 主要問題是同量搜尋下能多找到多少舊榜漏件，以及能否把其中一部分變成有用的獨立短件提示。沒有 NIGHT34 真實結果。維持 `KEEP,BASELINE,0`。

## 第一次接手

本包可在原機的 Python 3.10+、NumPy 環境獨立跑 CPU 工人，不必另找審查包或複製腳本。baseline/ 是固定 [N33 e44c7b8](https://github.com/kuo1234/time-series-research-discovery/commit/e44c7b8e06e92833853690c3a096eea04d8576b2) 的四個原碼檔。私有資料、鎖、模型、歷史取圖器、TSB_AD 原生計分器和排程仍在原機。公開 CLI 不會自動登入、領機或發布。

```bash
# 在解壓後 night34_plan 內
python3 -B dispatch34.py
# 已收到這兩項終態時的查詢範例
python3 -B dispatch34.py B34 G35
# 以下是選用的接線檢查，同版可略過
sha256sum -c SHA256SUMS
python3 -B -m unittest -q test34
python3 -B order_channels.py --plan baseline selftest
```

|獨立首批|輸入和首件|後續|
|---|---|---|
|B34|核 N33／N32 收據、名冊、版本及唯讀主幹，先交可用分片|各隔離端共用，不為核對重算 350 條原分|
|G35、V35、O35|固定 35 檔各取第一份原分、G21、原端點|EG35、EV35、EO35 分別計分，D35 歸因|
|P34|350 檔已封 PULSE、RES_RX、J14|EP34 → GP，先查舊雙漏 174 是否還原|
|S34|同批三分數與 W240 G21|L34 → ES34 → GS，獨立判定短件提示，再決定是否值得讀 W90|
|T34|既有 B24 同版 W240 A 軌切段|ET34 → 有足夠配對和完整 token 才 XT → EXT|
|X34|登記觀察到的問題、可用快取及負責人|XA 自主管理追加研究與截止快照|

同一分支一位派工者，沿用主控、GNU Parallel、共享鎖與原子領件。依「私有批次根／artifact／檔槽／臂」唯一寫入。主控、A、B、C 工位上限 12／24／20／10，每機至少留兩核，按忙核與鎖較大值、剩餘配額、未預約 RAM ×.69 除單工峰值、未領件取非負可用最小值。CPU 停用 CUDA，BLAS、MKL、OMP、NumExpr、BLIS 都單緒，NUMPY_MADVISE_HUGEPAGE=0。按首件 RSS 修正估計，保留原批組。GPU 共享卡依 MPS 手冊，預留估計與實際峰值較大者的 1.3 倍，統一記憶體只扣一次。先掛接續再核在途，斷線消費已有收據，不重派。

## 私有資料契約

每個指令都是一檔一件，可由不同工位同時執行。例中的檔名代表私有分片路徑，輸出目錄先建立，禁止覆寫。NPZ 不含 object，輸入鍵精確匹配。位置從 0 起，區間左閉右開。用原有資料準備器按匿名槽輸出下列陣列，若原機已有同義格式，可直接呼叫同名 Python 函式。

|檔案|鍵與來源|
|---|---|
|res.npz|res[n] 原始 RES_RX 浮點分數，不改 dtype，非重切分|
|base.npz|res、j14、pulse 三條同檔原生陣列。pulse 必須是 N33 **PULSE 單臂 score**，不可用 MIX.pulse8、NEST 或舊榜取代|
|views.npz|原 N33 input.npz。n 整數純量，phase0、phase1 原始 FP32 [3,g,15,30]，W240，L4／8／12。g 分別為 floor(n/240) 和 max(0,floor((n−120)/240))，無尾圖|
|mix.npz、NO_ORDER.npz|原 N33 已封輸出，保留原陣列摘要和父鍵。缺件若有同版原特徵，可先補缺件並標示重建，無獨立原端點不能宣稱重現|
|trunk.npz|res、j14、m2[n] 固定原 M2 CAP240 α=.1 遮罩、boxes、primary、secondary、locks[n] 原鎖聯集、o 原五窗。後四類清單依原機數字編碼，缺位用原合法哨兵。全部歷史副本另驗收據|
|truth.npz|僅隔離端可讀。y[n] 原 0/1 標記，alarm[n] 必須等於 trunk.m2。來源、窗、分組另由隔離名冊提供|
|segments.npz|T34 用既有 B24 W240 A 軌。cuts 為從 0 到 3g 的整數切點，mean[段數,900] 是每一段有向轉換嵌入平均。無同規格輸入不冒用其他尺度|

B34 在可信端核同槽原序、n、dtype、原窗、圖鍵、各層相位及父摘要。B34 範例轉接如下，使用原機既有陣列。R520 若無 N33 PULSE 答卷，有合法快取時用 `python3 -B run34.py pulse views.npz pulse.npz` 產生。使用前核 arm=PULSE、parent 等於該 views 的 io33.digest。

```python
from common34 import write, digest
import numpy as np
with np.load('pulse.npz',allow_pickle=False) as p:
    assert p['arm'].item()=='PULSE' and p['parent'].item()==view_digest
    write('base.npz',dict(res=res,j14=j14,pulse=p['score']))
write('res.npz',dict(res=res))
```

## 本地單檔命令

先按已就緒的工作分發，不要把下面所有命令串成一個長任務。第一份真實件即納入正式批次。

```bash
# G35 / V35 / O35
python3 -B run34.py geo res.npz geo.npz
python3 -B run34.py trace views.npz trace.npz
python3 -B order_channels.py --plan baseline file views.npz mix.npz NO_ORDER.npz channels.npz

# P34 / S34 / L34
python3 -B run34.py nominate base.npz nominations.npz
python3 -B run34.py separate base.npz views.npz seats.npz
python3 -B overlay34.py trunk.npz seats.npz overlay.npz
python3 -B guard34.py trunk.npz delivered_trunk.npz

# T34 與有條件的 XT
python3 -B run34.py dwell segments.npz support.npz
python3 -B run34.py confirm segments.npz tokens.npz confirm.npz

# EP34 和 ES34 在不同的隔離程序讀封存資料。每件成功時 stdout 是私有 JSON
python3 -B eval34.py nominate base.npz truth.npz nominations.npz
python3 -B eval34.py separate base.npz truth.npz seats.npz

# 僅 BUY 或 R520 的 Z 許可有效時才可發問與取圖
python3 -B run34.py ask seats.npz request.npz
python3 -B run34.py zoom seats.npz crops.npz markers.npz
python3 -B eval34.py zoom base.npz truth.npz seats.npz --markers markers.npz
```

delivered_trunk 必須來自實際交付端讀回，不可拿原檔自己驗自己。overlay 僅供顯示，不進主模型。全檔不取圖仍有合法零席輸出。啟動命令和派工器傳回的 key、原機版、上游根、輸出目錄、負責工位、成功與故障事件一併私存。放行查詢和站點自主管理見 [RETURN](RETURN.md)。
