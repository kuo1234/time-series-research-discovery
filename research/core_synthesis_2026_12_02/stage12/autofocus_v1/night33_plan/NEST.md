# 共存分支｜同一長段能否保留內部的短脈衝

先用同一組 W240 描述回答兩個問題。允許一個長段包含一個短脈衝，會改善全軸排名嗎？在相同提示數下，它能否多找到短件，同時保住原有長件？兩種用途可各自通過。此線不取局部圖，不增加 CLIP 前向。

## 查過哪些相近實驗

對照庫中 Stage 4、Stage 12 的方法及程式、NIGHT01–32 的公開紀錄與 PR #128 討論。下列研究已涵蓋部分問題，未在可查紀錄中找到完全相同的父子聯合解碼與錯位反證。這項查重不涵蓋未公開的本地試驗。

|相近工作|已做過的事|本次要補的證據|
|---|---|---|
|[S4_BLINDX H3](https://github.com/kuo1234/time-series-research-discovery/blob/039c834b7f95df1c6cbc0dc7fd07050dd18d6352/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/S4_BLINDX_REPORT.md)|可逆邊界與持續變點。30 組開發 pilot 對 RAW_k3 的 VUS-PR 差 −.1774，協議不同|同一個解釋能同時保留兩種事件嗎？|
|[N14 P1](https://github.com/kuo1234/time-series-research-discovery/blob/039c834b7f95df1c6cbc0dc7fd07050dd18d6352/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night14/P1.md)、[N24 B24](https://github.com/kuo1234/time-series-research-discovery/blob/039c834b7f95df1c6cbc0dc7fd07050dd18d6352/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night24_plan/PLAN.md)、[N30 L30](https://github.com/kuo1234/time-series-research-discovery/blob/039c834b7f95df1c6cbc0dc7fd07050dd18d6352/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night30_plan/DISCOVERY.md)|長段平滑、轉換分段、雙端支持與內部補全|只改長段內允許的事件組合，外部候選和權重固定|
|[多專家追蹤 ④](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8263565974)、[N32 正式結果](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8282554122)|已有 224 題、672 個有身分的短件，含長段內注入。真實試驗曾在固定框內移位。N32 同額短件淨增 410／403／415，仍毛失 3／2／2 個長件|直接改事件模型，分開量測覆蓋與脈衝定位。停止重做框內移峰|
|[INTRA_ONLY 建議](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8283654961)|不同類可自由重疊，僅同類互斥|檢驗有條件的父子關係，與完全獨立及完全互斥對照|

## 四條同圖答卷

|任務|臂|允許的組合|
|---|---|---|
|JU／JR|MIX|單相位內任何位置只能由一個外層事件佔據|
|IU／IR|INTRA_ONLY|每類各自解碼，同相位取聯集再平均兩軌|
|NU／NR|NEST|外層仍互斥。跨度至少 4 欄的 STATE 可含零或一個嚴格內部的 PULSE|
|NU／NR|SHIFT_CHILD|只將內部脈衝證據環移半軌，保留原位外層脈衝、長段及所有其他邊|

沿 [MIX 方法](METHODS.md) 先合併三層的同一條邊。每相位一欄 16 點，4 欄是第一個超過 60 點的二次冪長度。長段為 [s,s+d)，僅 s+1…s+d−2 有左右鄰居可供折返判斷。過短的段、邊界尖峰、ORDER 及其他 STATE 都不能成為子事件。沒有第二層遞迴。若同一段有兩個短峰，它們仍會競爭唯一的子席，必報密集雙中與毛失。

令 W 是長段原權重，Pᵢ 是同欄原脈衝權重。無子情形權重 W。內部第 i 欄有子情形為 W·Pᵢ/(d−2)。外層用 W·Zₛ 走原前後向，Zₛ=1+Σ內部 Pᵢ/(d−2)。按可用位置數取平均，避免等強訊號因長度獲得更多總權重。若該段的外層邊際機率是 qₛ，則它對 i 的子質量是 qₛ·Pᵢ/((d−2)·Zₛ)，對各可能父段求和。詳見 [nest33.py](nest33.py)。每個長度用兩次滑窗和，無須列出每一對父子。

- score 是外層聯集覆蓋，長段已覆蓋的點不能再加一次。子事件可改變長段被採用的機率。
- pulse8 是外層脈衝加子脈衝的邊際權重，state8 是全部 STATE 覆蓋，child8 只記內部脈衝。先各相位計算，再依可用軌平均至 8 點格。MIX 和 INTRA_ONLY 的 child8 為零。SHIFT_CHILD 僅在計算子事件時將 P 向右環移 floor(欄數/2)。
- 四欄算例，長段 W=3，僅內部一欄 P=2，其餘只有背景。MIX 的脈衝邊際為 1/3，NEST 為 5/9，其中 3/9 來自子席，INTRA_ONLY 為 2/3。NEST 的該欄總覆蓋為 8/9。這是程式的可手算檢查，無法預測真實準確度。

## ENU／ENR 原機接線

用 [README 單檔命令](README.md) 生成四份同源答卷。標籤只進隔離端。以下由隔離 worker 每檔執行一次，rows 是同批共用的已驗收列集合。

```python
from io33 import read
from multiscale import GRAPH, TRACE
from evaluation33 import nest_metrics, nest_summary
outputs = {arm: read(arm+'.npz',TRACE) for arm in ('INTRA_ONLY','NEST','SHIFT_CHILD')}
outputs['MIX'] = read('mix.npz',GRAPH)
rows.append(nest_metrics(y,outputs,source))
# 核齊 350 檔（含零席）後
cells = nest_summary(rows)
```

另將四條 score 交原機原生評分器。三個 nest 差值均按同批 NEST 減 RES_RX，分別為 VUS-PR 檔均、AP 檔均與 VUS-PR 來源等權。和 cells 一起依 [放行介面](RETURN.md) 寫入 branches['NEST']。任一答卷缺件或有額外圖均不得晉級。若只有 NEST 通過，R520 僅需四臂、原基準和共用 W240。

**U350 排名入口** 採 MIX 的 +.003、來源等權正、AP 不退。**定位入口** 按 pulse8 降序，同分取早，只取完整且正權重的 8 點格，中心至少相隔 64 點，每檔最多四席，四臂各取該檔共同最小席數。任一格交到同一真值段只計一次。對 MIX 長件零毛失，正常點不增，短件命中嚴格勝三個對照，且對 MIX 有至少兩個淨正來源。只過定位時，結論限提示用途。任何情況都不可將它接到 W60 選址或聲稱單點精確。

**全量歸因** 原主比較仍為 MIX 對 RES_RX。NEST 的排名以對 RES_RX、MIX、INTRA_ONLY、SHIFT_CHILD 為次要 Holm4，定位按短件對後三者作 Holm3。重抽與區間依 RETURN，未跑的比較 p=1。每個宣稱都要求 R520 同向、全量雙側校正後 p<.05、檔均及來源等權配對下界正。歸因於共存需同用途勝後三個對照。只贏 SHIFT_CHILD 表示位置有訊號，只贏 MIX 則仍可能是鬆綁互斥的效果。排名突破另需對 RES_RX 達到原全量 +.010 及其保護條件。定位仍須維持上列安全條件。不得挑最好分支替換主答。

**可辨識範圍** 真實 0/1 標籤的連續陽性是一件長事件。裡面再出現一個短峰，無法靠這份標籤證明那是獨立的短異常。nest_cells 報真實短件 1／2–60、長件 ≥61、正常點、共同和自然席數、毛增失，另列純長、純短、混合及密集組。nest 報父子質量、兩相位、真實長段內外脈衝、長核心、接縫和正常誤提名。若原機已具上述注入題的同規格 W240 描述及獨立注入身分，僅以既有件列父段內外命中與無注入誤報。缺少時標 NOT_RUN，不補圖、不擋真實主試。不能把長段內部的高權重當成有標記的短件。
