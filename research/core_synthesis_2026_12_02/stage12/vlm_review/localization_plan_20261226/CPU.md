# 只讀重播與驗收程式修正

[總覽](README.md) · [工作表](jobs.csv) · [測試資料](fixtures.json) · [驗收](ACCEPTANCE.md)

下列 I0～C6（含 C2S） 由原機實作，僅用 CPU。以 [9c671afe](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/score_u.py) 與 [第一批 ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-parallel1-9c671afe) 為舊版本。新實作建議另置 `vlm_local2/`，輸出獨立目錄，舊工作區唯讀。不要再執行 `run_u.sh`、`begin`、`ask`、`seal` 或原本會寫回舊目錄的 gate。表名及命令是實作介面，尚無新 runner。

## I0　先查哪些資料還在

|可用輸入|可跑內容|缺件處理|
|---|---|---|
|公開 `vlm_parallel1_results.zip` 與 [M2 CPU 封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1)|按[外審核對說明](https://github.com/kuo1234/time-series-research-discovery/blob/eb592975f218ae90ba4af106b9f5e99328fc19f5/research/core_synthesis_2026_12_02/stage12/vlm_review/parallel1_review_20261226/README.md)執行 `audit.py`、`synthetic.py`，重建公開表及舊合成原框重播|公開 U 路由為分桶。沒有實際座標與選項，不能由此生成 U 移峰、切口或重切|
|原機 `flow.series("u")` 所指分數、`~/m2_n0_cpu_v1/out/{roster.csv,pred_seal.json}`、私有 y|C0，C4～C6 的 M2 幾何、HEIGHT 與舊命中上限|只有警報表時限於公開核對，禁止從標籤逆推分數|
|`$VWORK/private/p1/u/<key>.npz`、`public/p1/u/{input_seal,pred_seal,score_seal}.json`|取 FULL、loc 重播 FULL 固定門檻與混合定位清單|loc 已混入五點區最大，不能拆成真正 MICRO。單獨有 loc 只能標 `MIXED_LOC`|
|`private/p1/u/{q1,retry,center,first,micro}/{queue,answers}.jsonl`、可用的 q1 框|C1 正負動作、C2～C6 視覺候選及路由。按 [flow.route](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/flow.py#L73-L105) 恢復原排程|有完整收據和 d 可在新目錄重建 FULL/loc，需對上原陣列 hash。缺失階段逐一標，不能當正常或推測答案|
|`private/p1/p1{dev,check,shift}/`、`private/n0/<set>/`、`private/synth/<set>/{map.csv,events_T.csv}` 與輸入收據|原合成 N0 完整重切、五種定位與長事件分母核對|只有公開合成收據可跑已有幾何重播。無原分不能完成新框原分最大或 HEIGHT|

1. 核對第一批 VLM ZIP 的 SHA-256 `5a1f2d5a5ae4489c2a6551202c99fb9f3abb21cbc1ef97639ccb430a44a72044`、內部 201 檔、U_SUMS、環境與原機封存。分別記可讀、缺件、摘要不符。摘要不符隔離該輸入，絕不可靜默換版本。
2. 核對每階段的 request body 集合、view ID、PNG 摘要、選項、左右順序與 queue/answers 摘要。重用相同 body 時邏輯視圖各計，實送按實際請求。查脫序、重複、孤兒、截斷、過期快取、同圖冒充雙視圖。U 歷史應為 40,466 邏輯視圖、39,415 實送、每檔 ≤160。任何新 U 請求為違規。舊容器有自己的空目錄檢查，不直接呼叫。
3. 每 key 保存允許模組。預測程式只見 key、固定分數、框、題目幾何及答卷，不能讀 y、來源、合成題型與舊事件旗標。所有預測批次先寫新封存，評分端再載既有 y。缺一檔不得將可用子集指稱 U350。輸出 `inventory.csv`、`checks.json`。

## T0　先修四處，另存 legacy 與 fixed

|位置|待實作改動|驗收例|
|---|---|---|
|[judge.positions / boxes_of](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/judge.py#L25-L39)|先依模式分支，再讀 m。無視覺臂絕不走 micro。合成 FULL 原表曲線取峰、真實 FULL 用舊分加 loc，要保留這個差異|[測試案例](fixtures.json) 造四種不同最大點。任意改 micro 不得改 old。測 raw、old、first、micro、micro_first、缺答、錯位、兩格順序|
|[judge.one](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/judge.py#L72-L76) 與 [gate](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/judge.py#L115-L137)|將 y 的極大連續段 [s,e) 按 e−s>60 分類。對已問格 [l,r) 只要任一長事件滿足 s<r 且 l<e 就計入長格。任一事件分母包含長格，每格只算一次。零分母回 `INSUFFICIENT`，不用 max(1,n)|T6、D1、D5、60／61 點、剛好貼邊、長短同格。舊 CHECK 31/1182、SHIFT 8/472，修正後應為 39/1566、10/627|
|[score_u.count](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/score_u.py#L98-L138) 及 [extras](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/score_u.py#L270-L307)|新增各峰集合的事件旗標。分開 n_main、n_extra、n_total、unique_events、normal、duplicate_hits 與每框名額差。保留舊 pair_P 僅計主峰，另計 pair_multi、pair_height、有效拆分|Bi .1 歷史 FULL 應為 1,752+393=2,145，主峰 728、全部峰 773、HEIGHT 757。密集雙中主峰 9，全部峰按實際相鄰事件重算，外審 13～15 為核對界限|
|[score_u.passed](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/score_u.py#L23-L32) 與 [judge.finish](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/judge.py#L134-L141)|舊 gate 維持舊版。新判定按版本、批次與預登記的條件 ID 集合逐項檢查，不使用固定 16 項、僅信任整體 passed、四捨五入後判定或 SHIFT 省略長事件保護|刪必要條件、提供錯批次、把字串 false 當真、加入空分母、相同 ID 重複或漏臂都不能通過。測一失一得的長事件，淨差零仍停|

**五種讀出**在同一份已給定框上實作，整數需排除 bool，非法模式報錯。完整區為 `a=60*j+5*index(first)` 至 `a+5`。遵循原 `R3.SEC` 順序。在舊重播只接受原程式的正格，保留舊排程。未找到框內合法點回舊分最大，不能把框外點夾成端點。

```text
old         -> argmax_earliest(d[B])                  # 完全不讀 loc
raw         -> argmax_earliest(d_changed[B])
first       -> per cell: argmax_earliest(d[a:a+5])
micro       -> per cell: valid m, otherwise skip
micro_first -> per cell: valid m, otherwise first
```

對後三種按排程從候選列表取第一個在 B 的點。先在 FULL 同一份新框跑全五種，再在 M2 原框跑同組，括號中的 argmax 均轉回絕對位置。舊 `peak_old` 另存 `legacy_bug`，確認 896+448 檔同 `peak_micro`，修正版只要求具辨識力的測試題不同。不可硬要求每個真實檔不同。舊 `flow.sign(veto)` 和 `core.final_sign` 規則不同，C1 使用前者，不回寫舊決定檔。

## C0　鎖定資料和輸出

- 參照 [check_inputs](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/score_u.py#L180-L201)。U 用 `M2_NONE`、`M2_Bi_0.10`，N0 僅按自己的基準。讀取欄名照原封存，尤其 .001 不自行格式化猜名。舊合成用 N0 的 `a,seg__Bi__0.1,peak__Bi__0.1`。以 [readout](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/score_u.py#L64-L95) 重新核框及 P0，無框保留。
- 先比 M2、N0 的 2,100 筆排名和 6,300 筆框計數，原分、H、[l,r)、P0、舊 [l,r,p] 各算摘要。數值表容差 1e−9，整數逐檔相等。U350 Bi .1 應有 16,308 件、覆蓋 3,008、短 P0=265、長 P0=455、空框 960。重播 FULL 時另對齊原生 .646879、覆蓋 2,882、P=728 及全部舊收據。顯示六位數只供人工核對。
- **分開 hash**。第一批 `box_sha256` 包含峰。現在用有形狀與 dtype 的小端連續資料各自計 `d_hash,H_hash,mask_hash,interval_hash,p0_hash,proposed_hash,extras_hash,children_hash`，保留舊 hash 供追溯。移峰時只允許 proposed 變，附加時只允許 extras 變。C1 和影子框各自另存。

## C1　把「加分」和「門檻上移」拆開

僅用來解釋舊 FULL，禁止流入新主臂。原格字典保留未決 0，以 [core.curve](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/core.py#L127-L145) 原幅度、漸變與尺度遮蔽重播 `M2 / UP / DOWN / FULL`。UP、DOWN 先把另一符號置零再合成。另算 `UP_EFFECTIVE=d+max(FULL−d,0)`、`DOWN_EFFECTIVE=d+min(FULL−d,0)`，驗兩個有效改動相加能還原 FULL 增量。兩定義有差時列跨尺度衝突與細格遮蔽。

每個方向 Bi、CAP240 都按相同 α=.1 測三種讀出。其一，以 M2 的原門檻切各 H。其二，各自重估平均與標準差。其三，每檔精確取 M2 同方向警報點數 K，H 大者優先，同分取較早，K=0 時空集合。三者都照原分 d 取框內峰，另列舊 FULL 的混合定位。控制 K 只匹配點數。輸出 `thresholds.csv.gz`，包含 τ、τ′、均值／標準差變化、H 逐點變化方向計數、正常點、空框、得失、K、平手及跨尺度變化。

**必要反例**。UP 逐點不小於 M2，平滑權重非負，原門檻組舊覆蓋損失必為零。若有損失，逐點核遮蔽、平滑、浮點與閾值比較，停止機制解讀。舊只加的 155 檔應重現 187 失、84 得。逐個原覆蓋事件比原閾值與重估閾值兩個旗標，另報 UP、DOWN、FULL 的 2×2 交互。先記同門檻是否仍覆蓋，再判重估造成新增損失或救回。保留無法歸因的交互作用。這項診斷不能解釋或改善原生 VUS-PR。

## C2～C6 共用的候選規則

1. 位置採零起算半開區間 B=[l,r)，p=P0。每個方向和 α 依其原始 B 重新對絕對座標，保留原 Bi .1 排程，不以另一方向再問。W=240、960 只能提供上下文，無舊五點答案。舊格無題、未決、技術錯誤、第一視圖與第二視圖分歧均保持，記具體原因。
2. **最小重播** `LEGACY_MICRO` 依 [flow.py](https://github.com/kuo1234/time-series-research-discovery/blob/9c671afeaaa34d9c218e8584a30aacd0ba7a5191/research/core_synthesis_2026_12_02/stage12/vlm_parallel1/flow.py#L73-L128) 復原舊正格、FIRST 一致區與兩張 13 點近照。視圖字母要先用各自 slots 還原，`m=seed−2+slots[index(letter)]`。字母不同也可能指同一點。LEFT、RIGHT、MULTIPLE、NONE、UNSURE 都不是座標。原 §6.1 的 ±4 測試用此版本，預期 CHECK／SHIFT 短 962／369，各失 1 件舊長命中。
3. **新臂共用池 Q**。在上述條件上只留完整 W60、解碼後 verdict=D 且 center=D、兩合法不同參考、非 fallback、沒有指向同位置的相反粗格動作。FIRST 與 MICRO 沿用最終 retry 後的同組參考，兩次還原後一致，m 在五點區及 B 內。原近照兩次改字母但使用同一參考，第二參考獨立核對只在 V4 測。候選依原 schedule index，再按 m 排，重複座標只留首次。`Q(B)` 由座標唯一歸框，不把鄰框的點夾入。第一次合法點若等於 p，MOVE 保持，ADD1 另找首個不同點。
4. **失效回退**。缺資料不是反證。無合法候選保持 p。未知列序、非法 seed、兩圖實為同圖或跨檔串接屬資料錯誤，隔離受影響預測，狀態要區分資料損壞與正常拒答。發生候選在本框但支持區跨框時另列旗標，保守版要求整個五點區在 B 內。

## C2　有限移峰，只評一點

|臂|每個框的操作|要解答的問題|
|---|---|---|
|KEEP／M2|p|原命中、原覆蓋|
|MOVE2、M4、M12|Q 中第一個距 p ≤2、4、12 的 m，沒有即 p|位移增大是否有用，M4 為預指定單峰挑戰|
|GUARD4|B 長度 ≤60，五點區完整在 B，p 與 m 都在同一區，Q 在 B 只有一個相異位置，距離 ≤4 才動|保守拒答能否消除舊長損失。框短仍可能碰長事件|
|NEAR4／FAR|±4 內依距 p 最近、同距依排程。FAR 取任意距離首個合法點|分離排程偏差、遠處第二事件與局部校準|
|SEC_MAX／CENTER／MIRROR|相同 FIRST 區的 d 最大、中心 c=a+2、鏡射 2c−m|五點內是否含獨立視覺定位證據|

M4 與對照做兩張表。第一張各自可行即用，否則回原峰。第二張先鎖共同格，要求四點都在同一 B 及 ±4 內，取同一最早格，不能讓每個方法挑不同格。補一張四者都會實際移動的交集，報排除數。另比同絕對位移的反方向 `2p−m`，無效不夾邊。不要用 ±4 容差當精確成功，主指標一定要落在事件內。按位移 0、1～2、3～4、5～12、>12，列原峰→正常、正常→命中、長→短、短→長、同一件和不同件。主表每框只計最後一點。

## C3　第二候選峰，鎖 P0

- **ADD1** 先取 Q 中第一個不等於 p 的 m。再檢查 B 內除 p 是否有至少一個自然局部峰。若無，主比較兩邊都不額外給點，記 `no_height`。若有，ADD1 採 m，HEIGHT 採最高的其他自然峰 h。自然峰在框內比較，外側視為負無窮，平頂取最左，依 `(−d[t],t)` 排。m 可以不在自然峰上，m=h 記平手。名額為每個 B 的 0 或 1，保持各檔各框逐一相等。**主結果分母仍為全體短事件**，未採納框保持 p。
- **額外對照**。`HEIGHT_ALL` 在有自然次峰的每框都給 h，顯示篩選效果。`ADD_FREE` 不要求次峰，改對同框最高的非 p 樣本及同額隨機點。`SEPARATE5` 兩邊都要距 p ≥5。`ADD_NEAR4` 限 ±4、`ADD_FAR` 限 >4，兩邊都採相同限制，分辨近鄰偏差和不同事件。`ADD2` 最多兩個相異附加點，兩邊共同名額取合格數較小者再截 2。全部探索，不能替代 ADD1。
- **視覺歸因**。在同一採納框、同一個 FIRST 區，和非 p 的五點區 d 最大、中心、鏡射做合法交集比較。另在確有 ≥2 個可選 m 的框，比用 d 排 Q 和用排程排 Q。對同檔同名額以 PCG64([4218402, int(SHA256(key)[:8],16), rep]) 依 B 順序從合法非 p 樣本不放回抽取，rep=0…19，先逐檔平均。HEIGHT 採納框由 VLM 指定，這項只比較「挑哪一點」。與 HEIGHT_ALL 的差異另討論「在哪些框花名額」。
- 每個額外點按母框起始、額外排名排序，先將全檔 P0 命中事件去重入帳，再分新命中、原已中、與其他附加點重複、正常。多個框碰一件只得一次。每個 arm 驗 `n_total=n_main+n_extra`、`n_extra=new+already+duplicate+normal`。報相對 M2 及 HEIGHT 的增益，不能將增加名額的結果寫成單峰改善。

## C4　密集短事件與拆分上限

1. 僅從原框造種子。第一組 P0+ADD1，第二組 P0+HEIGHT，第三組合併 Q 與最多三個其他自然峰，去重。每框只配含 p 的候選，依 Q 優先、原排程，其餘依 d 下降再時間，找首個距 p 至少 2 的 q。對一對種子令 u=min(p,q)、v=max(p,q)。兩者相鄰無內點時只可標峰。保留候選不足、無同框、同一 W60 只有一份解答、已有不同母框等原因。
2. `MARK` 只標兩點。`VALLEY` 取 (u,v) 內最小 d 的最早點 t，`MID` 取 floor((u+v)/2)。各自以 [t,t+1) 為假設間隔，輸出 [l,t)、[t+1,r)，子框各保留自己的 seed。每框最多一刀。`WIDE` 在谷底兩側取連續的 `d ≤ d[t]+0.25·(min(d[u],d[v])−d[t])`，只在谷嚴格低於兩端、寬 ≤12 且完整位於兩端間時提出。三者均為 CPU 幾何對照，沒有視覺間隔判定。
3. 開標後算四層上限。全相鄰短對中有多少同母框能碰兩件、候選池確有兩點能分別命中、選中的兩點都對、預設切口能真正拆對。再列同一長事件內雙峰的誤切與長事件跨兩母框原本已碎的情形。用真值挑可行點／切口均標 `ORACLE_ONLY`，只交給評分端。大量情形缺 q 時先擴候選，不急著訓練判斷間隔。

## C5　邊界精修的 CPU 對照

鎖 B 及 p，再分有／無已採納 ADD1，後者也保護 q。`B_KEEP` 保持。`B_STEP` 從左右各縮 k=1、2、4 作不同臂，若不能同時合法則整框保持。`B_LOW` 從每端取連續低於 B 內 d 第 25 百分位（linear）的最外點，最多各 4 點。`B_CORE` 只顯示 p±2 的交集作極端代價對照，若有 q 取兩小窗的最小包絡。所有非極端臂只允許向內，操作後必須保留全部保護點、至少一點且至少原長度的 80%。同條件再測僅左、僅右。

評分端另枚舉每側 0…4，按相同限制，在不丟任何已覆蓋真異常點下最多能釋放多少正常點。分單一、跨多事件、長事件、原本就是空框。只縮框無法消除原空框，還可能把原非空框縮成空框。不要以正常點減少直接推論空框下降。無真實邊界答卷的項目保持 `NOT_ASKED`。

## C6　候選不足還是答錯

逐事件依序統計 `全體 → 有原框 → 原框內有已問且可見的 W60 證據 → 通過正格 → 一致五點區與事件及該框有共同交集 → micro 命中 → 可用名額 → 最後採納`。每一層必須沿用同一條可行路徑，不能把不同格的證據拼起來。另列全框幾何、未排程、粗格、技術失敗、拒答、答錯格、答錯點、被保護條件擋下、被名額淘汰、與 P0 重複，以及遠離 P0 的群組。用全體 N 與上一層雙分母。真值導出的候選上限一律只在評分端使用。

## C2S　不讀真值的長事件保護試驗 CERT61

這是額外的單峰探索，沿用 M4 同一題與同一名額。目標是量出「要求任何可能的長事件都保留」會限制多少移動，無需再問 VLM。它只對連續長度 >60、精確命中定義成立，不保證短事件、誤報或縮框安全。

設 T 為檔長。對一個舊 p，任何含 p 的長事件都包含至少一個同時含 p 的 61 點子窗。反過來，每個含 p 的 61 點窗本身也可能是一件長事件。因此只要逐一保住這些子窗的命中，就能保住所有可能含 p 的長事件，不需知道哪一窗是真事件。

- **CERT61_PARENT**。當 T≥61 時，含 p 的 61 點窗起點範圍為 `lo=max(0,p−60)` 至 `hi=min(p,T−61)`，兩端包含。只有 `hi ≤ m ≤ lo+60` 才能把 p 移到 M4 建議的 m，否則保持。視窗要在整份序列上取，不能先裁到母框。這是這些窗的交集。在離左右端都達 60 點的內部，交集只剩 p，即使移一點也可能破壞某個可能的長事件。記 `no_safe_move`。T<61 無長事件可能，照 M4，但不可當成通過長事件測試。
- **CERT61_SET**。僅作診斷。若只要求整份輸出的任一主峰仍在事件內，其他框的峰可能提供保護。從 P0 全集開始，按框時間順序試一次 M4 的建議。每次暫換一點，以峰遮罩的前綴和檢查所有 61 點窗。凡原集合曾命中的窗都必須仍含至少一個新峰，否則撤回當次移動。以原集合為參照，對累積接受的更新檢查，最後再驗一次。可用滑窗計數只更新受影響的起點。不能讓兩個移動各自依賴另一個已移走的舊峰。不同母框代打只保全事件級命中，**不能免除 LONG_HIT 的逐母框條件**。
- 反例。T=200、原峰 90，移到 91 會使 [30,91) 失去原峰。若另一個原峰 70 一直保留，此窗仍有峰，SET 可以放行，PARENT 仍不放行。另測 T=100、p=2、m=5，所有合法 61 點窗仍含 5。測例見 [fixtures.json](fixtures.json)。
- 輸出 `cert61.csv.gz`，按檔記申請移動數、採納數、原有命中窗數、失守窗數、被擋下的舊長損失和短事件新命中（最後兩項只在評分端比 M4）。若幾乎沒有可動點，誠實呈現此限制，將主要投資留給 ADD1。
