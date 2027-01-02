# 原機派工、計圖與驗收

## 派發順序

按 night-runner 的站點授權、派工、恢復和匿名發行章節，使用本輪 [jobs.csv](jobs.csv)。四機共享上限 12／24／20／10，單機保留兩核，按忙核、鎖、剩餘名額、未預約 RAM × .69 除單工峰值、未領件取可用最小值。GPU 依卡及 MPS 規則，預留實測與估計較大者的 1.3 倍，統一記憶體只扣一次。表中 GiB 是工位初估。VU／VR 僅缺 W240 時派獨立 GPU 補件，預留 6 GiB。每條線一位派工者，在原機私有批次根下按 artifact、版本及檔原子領件。沿用共享排程器，先掛成功及失敗接續再核一次在途，斷線只接缺件，禁止重領。

|到件|動作|
|---|---|
|開始|BU 接 U350 既有 RES_RX、真值、窗與原生評分。VU 先交同批真實 W240 三層長檔。|
|VU 首件|JU 主線、IU 類內互斥、NU 父子及錯位、XU 其他控制並行。已封輸出不可隨開標更改。|
|JU|QU 鎖中心、層、寬及雙相位的鍵，EU 接原生。QU 完成就平行 LU、HU，不等 EX。|
|NU＋IU＋EU|ENU 對四條 W240 答卷做原生配對和 8 點格等額定位，獨立於小窗和 EX。|
|HU|TU 只取明確二點交集。EH 與 TU 可並行。EL、EH、ET 各自評估，ET 另讀已封 LU 做組合診斷，組合缺件不擋獨立閘門。|
|U350 收據|GATE 回傳核准分支。VR、BR、JR、ER 是獲准分支的共用父件。IR、NR、XR、LR、HR、TR 及其評估依表中 permit。其餘分支寫 NOT_RUN，若上游出錯則明列 INCOMPLETE。|
|R 階段|只派 New472 和 Tuning48，已接受 U350 不重算。FINAL 以檔數加權合併，分開交 U350、New472、Tuning48、R520、All870。全部未過就只交 U350。|

每檔條件就緒可先開工，整批評分及閘門須齊分母。以計畫、原機版本、私有名冊切分、圖鍵、白圖與裝置、評分協議、各臂和預先凍結的政策建立 S0。輸出封摘要，父子逐件可追，並核同檔、同順序、同層、同圖。只在隔離評分側讀真值、來源與舊基準。開標後不改演算法、中心與門檻。全軸舊系統如果原先依賴 W60，另記歷史圖數，不拿來選址。不得為了比較補跑舊全軸。

## 圖片帳

1. **實驗實付。** 每次 CLIP 前向按 batch 實際張數，含重讀、失敗、白圖與補白。三層 hook 一次前向算一張。共用同一次前向的多臂只付一次。讀既有特徵算零新增，列出每寬取用數、新算、重用、重試與總輸入，核對所有 debit 和 forward 明細。
2. **每種方法單獨需要的圖片。** 同樣的批組規則，從 W240 起展開必要圖鍵。不得因研究時命中快取或被其他控制先讀過就當作免費。每段帳 B=real+pad+white+repeat，四欄互斥，real 是必要不同圖，repeat 是額外重送的實圖。已讀取的白圖和補白依實際歸屬，不重扣。缺可比的單臂收據時按同寬 32 張排列另報估算並標示，不得拿估算冒充實付。控制臂不算進候選獨立服務。公開總量、增幅、每千新增圖的精確與短件淨增、ΔVUS-PR 及 AP。無增量用 NA。同圖對照直接報配對差，不除以零。
3. **界限。** MIX 每檔 floor(n/240)+max(0,floor((n−120)/240))，All870 預期 280,131 實圖。設 h 為高信心席、m 為其他席、t 為第三張請求，h≤2、m+h≤4、t≤h。候選增加 2m+2h+t，最多 10 張／檔。W60 其中最多 6 張／檔，U350 ≤2,100，R520 ≤3,120，All870 ≤5,220。所有研究控制一起最多 6m+4h+t ≤24 張／檔，U350 ≤8,400。以上為局部實圖上限，另列補白、白圖、重讀。不得用任一全軸小窗成本作為稀疏分母。任一未授權 W60、重複計價、漏帳或超額使該支無效。

## U350 放行

以下是本輪提出的研究門檻，無已證實的收益保證。用 350 檔全分母，未取圖檔也在內，固定 TSB_AD 1.5、原窗、rank 1、NONE、generate_curve opt250。只對位元一致的分數、真值、窗和引擎共用結果。無耗時門檻或裝置冷測。

- **MIX** 對 RES_RX 原生檔均 ΔVUS-PR ≥+.003，來源等權差正，AP 不退。達標才補 XR 的全套機制控制。其他分支可獨立通過，必要的 MIX 只作父件。
- **NEST** 依 [父子事件規約](NEST.md) 獨立申請。對 RES_RX 的排名門檻與 MIX 一樣。另一入口是同額 8 點格短件定位，須勝 MIX、INTRA_ONLY 和 SHIFT_CHILD，至少兩個淨正來源，對 MIX 長件零毛失且正常點不增。NEST 的增量圖片必為零。通過任一用途就可補該分支，按用途判讀，MIX 不過也可補。IR 隨 MIX 或 NEST，NR 和 ENR 只隨 NEST。
- **CONTEXT、HIGH60、SPLIT** 各對同檔 MIX，固定各自申請的中心，每格只交一個標記，同分取離中間最近再取早。舊標記以 MIX 在相同格、相同規則重讀。按連續真值段計精確單點與 2–60、≥61 件，重複命中只算一次。兩類非單點事件均須零毛失，正常標記不增。再滿足下列一項才放行。
  - 定位 HINT 每千新增輸入圖片精確單點淨增 ≥2，且精確數嚴格勝同席鏡射及固定替代。以 N31 同額相位差的量級訂出篩選值，並未把它當作歷史實付邊際率。
  - 排名 RANK 相對 MIX 的原生 ΔVUS-PR ≥0.10×新增圖片／W240 圖片，AP 和精確淨數不退，原生差嚴格勝上述對照。多讀 1% 要多 .001，5% 要多 .005。這只是局部對父件的門檻，最後還要與 RES_RX 比。
- CONTEXT 固定替代為同中心 W90、W120、W180。HIGH60 固定替代為同中心 HIGH90。SPLIT 除與 HIGH90 及第三張反向位置比較，還得用同一路徑 HINT 或 RANK 對 HIGH60 單獨付清第三張的增量。若無額外圖、零席或無足夠證據則停止。組合只作預設診斷，不能救回未過的分支。

### GATE 介面

由可信原機評分端產生一份 u350.json，ROOT 為獨立傳入的同批 S0 SHA-256。程式查根、分母、協議與數字，不代替名冊歸屬、圖鍵及計分證據驗收。只向派工端傳整批開關，不能依來源挑檔。下列為原機 Python 接線，變數由原生評分與實際圖片收據提供。

```python
from evaluation33 import measure, summarize
# 對每檔每個局部分支產生一列。scores 值為長 n 陣列，native 值為 (VUS_PR, AP)。
# CONTEXT 鍵為 MIX, CONTEXT, mirror, W90, W120, W180。
# HIGH60 鍵為 MIX, HIGH60, mirror, HIGH90。
# SPLIT 鍵為 MIX, HIGH60, SPLIT, mirror, HIGH90，touched 為 HIGH60.third[:,0]。
rows.append(measure(arm,y,centers,scores,native,touched))
# 每段 bill 四個非負整數鍵 real, pad, white, repeat。非 SPLIT 的 third_bill 傳 None。
assert len(rows)==350
branches[arm] = dict(summarize(rows,pair_bill,third_bill),verified=True)
# NEST 的 cells 與三個對 RES_RX 的差值見 NEST.md，驗收後再寫入。
branches['NEST'] = dict(verified=True,extra_images=0,cells=cells,
                        dv=nest_vus_delta,dap=nest_ap_delta,equal_dv=nest_source_delta)
branches['MIX'] = dict(verified=True,dv=d_vus,dap=d_ap,equal_dv=source_equal_d_vus)
receipt = dict(root=ROOT,scope='U350',files=350,protocol='TSB_AD_1.5_NONE_opt250',
               res_rx=res_rx_mean,base=w240_bill,verified=True,branches=branches)
```

verified 只可在同批名冊、守恆、舊分、實圖、父件與原生核對完成後置真。舊分 RES_RX 須回到 .717790778948982。缺件的分支不列入 branches，另交原因和缺件數，不能被其他臂代答。每項 permit 由 gate33.decide 逐支檢查，NOT_RUN 須先寫終態收據再傳入 done，WAIT_RECEIPT 不可當作通過。

## 全量判讀與交付

主要排名比較為 MIX 對 RES_RX，All870 舊分 .708451872。事前以 +.010、來源等權及檔均的 95% 配對下界正、雙側 p<.05、去任一或二來源仍正、AP、Standard-F1、全相異、純短與純長均不退，才報排名突破。列 .71 及 #126 的 .737607 距離。機制歸因分族 Holm 校正，三單層與三去層一族，FREE、MAX、三單專家一族，三去一及 SHIFT_ORDER 一族。INTRA_ONLY 對 FREE、MIX 對 INTRA_ONLY 另作配對 Holm2，差值、來源等權及兩側區間分列，調整後 p<.05 且兩種下界均正才支持相應機制。INTRA_ONLY 不獨立申請擴量。NEST 的次要檢定與宣稱條件見 NEST.md。未放行缺臂 p=1。定位與排名分開，三個局部政策各自驗收，兩用途各 Holm3，除原有圖價及安全條件外，R520 同方向、All870 配對下界正且調整後 p<.05 才保留用途。第三張增量亦須獨立成立。若局部只有對新父件的優勢，明列其與原系統之差，不得稱替換成功。

來源整群配對重抽共用 PCG64(16) 10,000 組，檔差和除以抽中檔數，來源均值另作等權，線性百分位。雙側 p=(1+次數(|重抽差−原差|≥|原差|))/10001，平手容差 1e−9。報前 1% 早晚同額、長核心與覆蓋下降、正常點及段、密集雙中、單短長毛增失、中心拒絕與誤報、舊榜共同漏件。依 N32 的 M2 Bi／CAP240 α=.1 固定與同點四格報空框、作者／一對一／逐點 F1。固定席位的結果不自動外推到警報與歷史標記。實驗圖帳與候選圖帳並列。保留 J14、M2、O 和舊鎖。

只在既有授權下匿名交付 night33_results.zip 與外部摘要。含 README、限制、協議、工作表、版本、分母、排名與配對、分層與事件、定位、警報、請求與圖片帳、裝置、每臂決策、nest、nest_cells、核對器及 SHA256SUMS。列 OK、NOT_RUN、INCOMPLETE、INVALID 和原因。小群抑制，不附名冊、逐檔資料、影像或私有路徑。回下載比對後同串回報，未授權發行時留在原機等待交付。
