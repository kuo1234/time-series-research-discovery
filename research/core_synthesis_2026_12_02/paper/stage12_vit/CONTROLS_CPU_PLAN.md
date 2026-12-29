# READOUT01 勘誤與 CAPACITY01 同保驗證｜原機 CPU 補查計畫

[論文 PR #131](https://github.com/kuo1234/time-series-research-discovery/pull/131) · [原機進度][reply] · [勘誤與原審查](CONTROLS_AUDIT.md) · [E6 完整規格](CAPACITY_CPU_PLAN.md) · [證據索引](EVIDENCE.md)

**本輪要拿到一份可以重播的選點方案。** 固定 E6 每個母框的名額、主峰及 L4 種子的合法範圍，能否保住 D 已命中的每一件短事件和長事件，再精確命中 16 件不同的短事件？如能，還要查這 16 件中有幾件是找回 B 曾經命中的事件。如不能，須指出限制在哪裡，或說明缺什麼證據。

## 1　先看原機還要做什麼

|順序|現況|請在原機執行|
|---|---|---|
|R　READOUT01.1|原機已回報 88 次逐刪，公開表值已核對。|沿用更正後的驗證紀錄，補四列安全收據。僅在缺少必要紀錄時執行 §2 的相應步驟。|
|C0　CAPACITY01|公開包可核對總數。完整圖、保護身分與實際選點留在原機。|先盤點正在驗收的 CAPACITY02，沿用同一 E6 已驗證的端點、圖、證書、測例。依 §3 補缺，保留原判定。|
|C1　主問題|上限與 D 的差額在兩面板各為 16。|做 §4 的 `D_ALL`，從同一套點重播 U350 及其中的 U279。分開回答「能否做到」與「是否已是最高」。|
|C2　加嚴及對照|D 與 B 曾命中的短件集合不同。|做 `BD_ALL` 及 DONLY 對照。若無法同保，回傳衝突證明的檢查結果。必要項完成後才考慮固定原落點的敏感度。|
|交付|原始證據留原機。|按 §5 至 §7 驗證並回傳安全 ZIP 與 SHA-256。已有交付包可補差額，不必重包原始資料。|

本計畫是 [E6 原機規格](CAPACITY_CPU_PLAN.md)的增補。原機負責實作、運算、測試與打包。只讀已開標的 E1 和 E6，兩批分開處理。除非另有新任務，無須推論、訓練、重算 700 筆原生評分、重抽、改動排名曲線或重切警報。此處的數字都是[既有報告](CONTROLS_AUDIT.md)及[原附記表 D、E](CAPACITY_AUDIT.md)的核對基準，先封存實際求解結果再比對。維持正文與原停止判定。

## 2　R｜READOUT01.1 的勘誤如何結案

**已釐清的範圍。** [原說明][oldtext]將 U279 均 KEEP 的逐刪最低差放進 U350。依[勘誤][fixed]和[固定摘要][summary]，下表四個值對應索引 3，已用百分點表示。索引 0 是整體點估計，1、2 是區間兩端。最低差不能當成信賴下界。

|面板|檔案 / 來源|均 KEEP，`both_keep[3]`|均 CLIP，`both_clip[3]`|
|---|---:|---:|---:|
|U350|350 / 23|+1.470|+2.103|
|U279|279 / 21|+1.434|+1.819|

1. **R0 核對版本。** 保留 [b170cbcf 發行包][release] 與 [EVIDENCE.md](EVIDENCE.md) 登記的原 SHA-256。從可信的 `4bbdf209` 原始碼樹取 `readout01/`，核對 `summary.json` 的 SHA-256 為 `a40bcc09de417d2288d0566a9cc69cd89912c80437c2e8dd357eb3edfafbb126`。沿用或執行該版 [`python3 -I verify.py`][verify]，檢查 `freeze.json`、`native_ok.json`、`audit.json`、兩面板 14 個均值差和勘誤表。論文分支的 `check_controls.py` 對舊包仍會報歷史 `HOLD`。禁止把新 README 塞回舊包。
2. **R1 留存逐刪憑據。** 若已有全精度四列結果及核對紀錄，直接輸出。若缺，依[原計分程式][score]在原機核 `prepared.json`、`private.json`、`sealed.json`、作業名冊、`private_results.json` 的同批關係，要求檔鍵唯一且一致。用 `ds` 分群，U279 限 `overlap==0`。依臂序 `T_raw,T_keep,T_clip,M_keep,M_clip` 只取 `results[k][0]` 中每臂的 VUS-PR 第 0 欄，排除 AP。先對五臂整體均值及七個對比，點估計容差 $10^{-10}$ 個百分點。
3. **R2 缺紀錄時才重建。** 對每一面板、每個來源 $g$、每種讀出 $r$，剔除該來源的全部檔案。用相同保留檔集合 $I_g$，分別估計 M2 和 TTA，再求 $100(\overline{M_r}_{I_g}-\overline{T_r}_{I_g})$。兩者都用 KEEP 或都用 CLIP。另一條路以逐檔差 $d_i=M_{r,i}-T_{r,i}$ 算 $100(\sum_i d_i-\sum_{i\in g}d_i)/(n-n_g)$。檔等權。缺配對、非有限值、漏來源或零分母都停止該列。兩路逐次核對，保留全精度及並列最低者，最後才取三位小數。共 88 次，四個最低值與同面板 `pp.both_keep[3]` 或 `pp.both_clip[3]` 的絕對誤差均須小於 $10^{-11}$ 個百分點。
4. **R3 負例。** 原機已報交換面板會被拒，保留該收據。在暫存副本另測交換 KEEP/CLIP、重複一列表值、漏一來源或誤用索引 0。檢查器須拒絕，無語義的檔案列序變更則應通過。分清公開表檢查和私有逐刪檢查。原始 88 次只有文字回覆時標 `REPORTED`，不可用摘要欄冒充原機重算欄。逐來源資料含單例群，不要求公開。

## 3　C0｜先使舊上限可重播

**限定問題。** [E6 第二批][e6] `vp2-f9c49c6e556e`，`REAL / M2 / Bi / 0.1 / K`，原逐框 $K_i$ 與主峰固定。A/C 共用 DONLY，B/D 共用 L4。A、B 是 RAW，C、D 是 LOCK2。D 使用 L4 種子，原 M2 排名與母框不變。零起算、整數半開區間、零容差。每檔連續正段為事件，長度 1–60 為短件，超過 60 為長件。每件以 `(file,eid)` 去重，跨框仍只算一次。完整名冊包含無框、無事件及無短件檔。

|對表項目|U350|U279|
|---|---:|---:|
|母框 / 名額 / 空框|1,902 / 5,551 / 960|1,690 / 5,116 / 844|
|全長度相交對 / 一對一命中|3,025 / 925|2,918 / 833|
|全體短件 / 觸框 / 主峰命中|13,640 / 1,907 / 265|13,582 / 1,851 / 242|
|`U1 / UK / Ulock`|425 / 712 / 610|380 / 657 / 567|
|DONLY `Umove_A / Ukeep_A`|425 / 425|396 / 396|
|L4 `Umove_B / Ukeep_B`|465 / 465|435 / 435|
|D 當前短 / 長，目標短|449 / 619，465|419 / 572，435|

- **封存。** 按[原規格 §2](CAPACITY_CPU_PLAN.md)與 [CAPACITY01 原機收據][cap]驗 E6 ZIP、`out/freeze.json`、`REAL_pred.json`、`REAL_opened.json`、`REAL_event.json`。同批 `private/REAL/pred/<k>/{seal.json,views.pkl.gz}` 對 `private/REAL/labels/<k>.npz`。在可信原機驗摘要後才讀，從 `grids['Bi','0.1']` 取母框、`detail['Bi','0.1','K']` 取槽。與 E6 `roster`、`alarm`、`local` 逐鍵核對，記 `E6_JOINED` 或 `LOCAL_ONLY`。用同一份 U350 解按原旗標取 U279。來源加總在原機驗。
- **完整邊。** 一套用區間交集，另一套直接掃 `y` 和每個合法整數點。比對框邊、兩族槽邊的鍵、長度及交集見證。含未命中事件、零度節點、長短同框與長件跨框。`near.reachable11`、建議小窗及四臂已命中對只供交叉檢查。兩路不能共用篩選後的邊表。
- **合法幾何。** 按種子 `u` 的時間順序重建責任區 $[l,h)$，驗 `c=st+4*col`，逐槽核 `[max(l,c,u−2), min(h,c+4,u+3))` 與原 `[lo,hi)`。`j=0` 主峰另縮成 `[p,p+1)`。各槽含種子與實際採納點，互斥、回退合法、嚴格保序。主峰可能位於時間中間。保留每框所有槽。
- **七個舊端點。** 依原規格 §5 逐檔驗兩套建圖、增廣匹配、獨立最大流與等值割、完整補點與標記重播。`U1` 是另一個預算。`Ulock` 每框先扣主峰一槽，再加回跨框去重的主峰短件。槽圖已含主峰，不再扣一次。`Ukeep_A/B` 強制保各自 RAW 長件。逐一核 [CAPACITY01 彙總][agg]與原附記界限。若 CAPACITY02 已交付足夠證據，登記所用版本、欄位與檢查結果，沿用通過的步驟。

## 4　C1、C2｜能否保留舊命中再增加 16 件

### 4.1　先固定「舊命中」的定義

對每檔以封存採納點投回真值，建立各臂命中的相異短件 $S_X$ 與長件 $L_X$。令 $S$ 為全部短件，$T$ 為必保短件，$Q$ 為必保長件。主問題保留的是事件身分，允許命中它的槽或事件內落點改變。禁止借用另一族的槽。每列都是獨立問題，不能拼接不同列的最好數字。

|方案|合法槽|必保短件 $T$|必保長件 $Q$|用途|
|---|---|---|---|---|
|`Ukeep_plus_B`|L4|$S_D$|$L_B$|接回舊計畫，核對 B 原長件是否全部保留。|
|**`D_ALL`**|L4|$S_D$|$L_D\cup L_B$|主驗收。保住 D 的每件短長命中，也保住 B 原長件。|
|`BD_ALL`|L4|$S_D\cup S_B$|$L_D\cup L_B$|加嚴。把 B 後來漏掉的短件也列為必保。|
|`Ukeep_plus_A`|DONLY|$S_C$|$L_A$|對照原計畫。|
|`C_ALL`、`AC_ALL`|DONLY|分別為 $S_C$、$S_C\cup S_A$|$L_C\cup L_A$|查 C 新增的長件，以及 RAW 與精修聯集的可行性。對照差額為 9 件，另行判定。|

先比對事件集合。E6 表 E 報告 B→D 短件在 U350 為 +57/−4，U279 為 +56/−4，長件皆 +0/−0。只有逐檔確認 $L_B=L_D$ 後，前兩列才可引用同一解與證書。A→C 兩面板短件皆 +42/−6，長件皆 +1/−0。只保 A 的長件不能回答 C 新命中的那件是否還在。

**「新增」有兩種基準。** 設完整選點方案 Z 的重播結果為 $S_Z,L_Z$。對 D 的新增集合 $G=S_Z\setminus S_D$，分開報 $G\cap S_B$（找回 B）及 $G\setminus S_B$（兩臂都未中）。`BD_ALL` 若可行，找回的 B 舊件已包含在相對 D 的新增內。另報相對聯集的新增數，禁止把找回的件再加一次。若要求「連 B 都保住，另有 16 件兩臂都沒中」，須以聯集為基準，另驗 $|S_Z|\ge |S_B\cup S_D|+16$。若舊上限與 B→D 失去 4 件的紀錄都成立，聯集已比 D 多出這批舊件，在同一上限下無法再多 16 件全新事件。

### 4.2　為什麼值得驗，以及怎麼取得證書

**條件推論。** 若 D 每槽都合法、已覆蓋 B 全部長件，且槽獨立，D 自身就給出 `D_ALL` 的起始解。從這份解沿增廣路加一件短件，可以換掉負責舊事件的槽，又讓原本命中的事件全部留下。只要圖與舊上限正確，保住 D 原短件應能達到同一保長上限。現階段缺的是這些前提與完整落點的原機驗證。`BD_ALL` 的聯集是否能同時被配滿，另須求解。

1. **必保可行性。** 逐檔將每個合法槽與每個可命中事件各設容量 1。右側只留 $S\cup Q$，先令 $H=T\cup Q$ 全數有配對。在 `D_ALL` 可由 D 每個相異命中任取一個代表槽起步，重複槽保持可用。嚴格聯集另解 $H$ 的完整匹配，含無邊必保事件。若無法配滿，用未配必保事件出發的交替路找出 $X\subseteq H$，另從完整圖驗證鄰槽 $|N(X)|<|X|$。存兩集合與缺額證書。若連已驗合法的 D 都無法保住自身，先查錯，不能宣稱幾何上不可能。
2. **擴充至最優。** 只再加入未配短件，沿增廣路改配，直到無路可增。每次驗舊事件仍被覆蓋。另一條建圖路徑算 $S\cup Q$ 的最大流 $F$，保存可行整數流、殘餘可達集與等值割。由於每次增廣保留已配事件，當 $H$ 可飽和且槽獨立時，最大短件數為 $F-|Q|$，比必保短件多 $F-|H|$。任一流達最大值仍要另驗其實際保護身分。
3. **實作陷阱。** 原 [`matching.py`][kernel] 會嘗試傳入的所有事件，呼叫前須剔除非必保長件。它回傳 `len(mat)-len(required)`，加入必保短件後要加回 $|T|$ 才是短件總數。`BD_ALL` 還須以總數減 $|S_D|$ 才是相對 D 的淨增。把 `assert add(...)` 改為顯式呼叫、逐項檢查及失敗處理，或在最佳化模式啟動前拒跑。不得讓 `python -O` 略過必保配對。SciPy 總基數吻合不能驗證身分。
4. **完整實點。** 匹配槽取合法交集內的一個整數，優先保留原採納點，餘者以固定次序選定。按原規格未配槽回退 RAW。另存主問題的目標見證，未用槽可回退 D 原點以免意外帶入 D 以外的事件，註明回退版本。兩種回退均須重新驗滿額與命中。逐檔保存必要集合、完整槽點、流與割、回退及重播明細。若實際存在額外間距、槽交疊或順序耦合，匹配只給放寬上界，按原規格 §5.3 改用逐槽逐點聯合整數求解，區分有證明的不可行與逾時。
5. **獨立重播。** 用另一個程序只讀封存標記、原幾何、基線採納點與完整輸出點。重建事件、驗主峰、每框 $K_i$、每槽恰一點、合法區間、無碰撞及物理順序。重新求 $S_Z,L_Z$，逐檔核 $T\subseteq S_Z$、$Q\subseteq L_Z$。不用求解器的命中欄、配對表或摘要代替重播。逐檔和面板皆驗「相異短件＋相異長件＋正常峰＋重複峰＝名額」。分報正常峰、重複峰變動與移動槽數。空警報框在固定母框下不變。

### 4.3　什麼結果才算回答了問題

|主驗收項|通過條件|
|---|---|
|逐件零損|每檔 $S_D\setminus S_Z=\varnothing$、$(L_D\cup L_B)\setminus L_Z=\varnothing$。短長分列舊有、保留、失去、新增，核 `after = before − lost + new`。總數持平仍要查身分。|
|同一套點同時新增 16|U350 從 449 到 465，U279 從 419 到 435，各有 16 件 D 未命中的相異短件。保留 D 全部 619、572 件長命中，另列新長件。新增與淨增都要等於 16。|
|子集一致|用 U350 方案原封不動取 U279，逐鍵核對新增集合。兩邊都恰增 16 且零損時，兩份新增名單應完全相同，U350 其餘檔新增為零。只能報一次 16，不能相加或稱兩次獨立成功。|
|確認最高值|每檔獨立上下界相等且方案重播通過，才可加總為精確上限。另列 `BD_ALL` 的可行性、實際找回及全新件數。加嚴失敗不推翻 `D_ALL` 的合法見證。|

- **可達與最優分列。** 完整合法見證足以回答「能做到」。若僅有見證而沒有上界，寫「至少」，最高值待驗。不可用 16 截斷最優求解。若最優解超過舊值，保留差異並暫停舊上限認定。若 U279 的可行增量足夠，可另外從 D 起步，只在 U279 內逐次增廣至恰好新增 16 件，其他檔沿用 D，重播這份目標解。不得挑不同 U279 解替換 U350 解的部分統計。
- **未達與不可能分列。** 合法且完整的上界低於目標，或某檔具必保不可行證明，才支持對應約束下無解。缺檔、逾時、少一份割或只找到較差方案，分別報界限與未決原因。不能加總可行檔來替整個面板下結論。若新證據與舊可行解或界限衝突，先列 `FAIL` 查因。
- **可選診斷。** 另鎖死 D 所有原本命中事件的槽座標，僅允許原正常槽移動，驗是否仍能新增 16。與 `D_ALL` 分列，量出容許移交或釋出重複槽的影響。此項不改主判定。所有結果使用真值，只驗容量。無從宣稱偵測器可盲選新增件、減少誤報或改善 VUS-PR 及警報框 F1。

**平手解的限制。** 單份最優方案中的「找回 B」件數只描述該方案。若要知道零損新增 16 件時最多或最少能找回幾件，可在已證最優的獨立槽圖上另做兩次最小費用流。固定各檔已證的流量、對必保事件到匯點的邊設下界 1，僅在 $S_B\setminus S_D$ 的事件到匯點邊分別給費用 $-1$ 與 $+1$，其餘為零。兩端各重播一份。此診斷只在主目標等於已證上限時使用，未做時不宣稱新增名單唯一。

## 5　原機執行順序與必要反例

先把 CAPACITY02 現有產物逐項映射到此計畫，記 `REUSED / RERUN / MISSING`、輸入和設定摘要、程式版本、對應檢查。只重做缺項及受變更影響的下游項。若既有方案與原標記都在，先做獨立重播。缺完整保護解才需再求解。只剩公開包時，交盤點、程式測例與可驗總數，私有部分填 `MISSING`，不用重跑 GPU。

下列為建議的**待實作介面**，可直接擴充現有原機程式。`READOUT_FIX` 指向勘誤版可信樹的 `readout01/`。`WORK` 為獨立新目錄，`LOCAL_CONFIG` 只在原機保存 E1、E6、CAPACITY02 與輸出路徑。依實際程式替換指令，回傳時列出所用版本與參數。R 的驗證已有相同版本收據時略過相應命令。

```bash
python3 -I "$READOUT_FIX/verify.py"
python3 followup.py inventory --config "$LOCAL_CONFIG" --work "$WORK"
python3 followup.py readout --work "$WORK" --reuse-verified
python3 -m unittest discover -s tests
python3 followup.py capacity --work "$WORK" --smoke
python3 followup.py capacity --work "$WORK" --panel U350 --derive U279 --reuse-verified
python3 verify_local.py --work "$WORK" --replay-all
python3 followup.py export --work "$WORK" --out "$WORK/public"
python3 -I verify_public.py "$WORK/public"
python3 followup.py package --public "$WORK/public" --out "$WORK/return"
```

**必要測例。** 沿用原規格 §6 的小圖窮舉與真實小樣本，再補下列案例。先驗人工預期，再全量。私有測試記錄不得混進公開測例。

|故意構造|必須看到的結果|
|---|---|
|槽甲可命中舊短件或新短件，槽乙只能命中舊短件，原命中由甲負責|能把舊件交乙並以甲新增一件。鎖死甲的舊位置則無增益。|
|一槽可選 B 獨有件或 D 獨有件，無其他槽可選|`D_ALL` 可行，`BD_ALL` 不可行。兩件只鄰接一槽。不能丟一件後報整體通過。|
|用另一件取代一件必保短件或長件，總數不變。另放非必保長件供匹配|身分檢查拒收替換解。額外長件不得增加短件目標。檢查 `len(mat)` 與扣除項。|
|兩槽重複命中一件、長件跨框、長度 60 與 61、右界相接、主峰不在第一個時間槽|按相異事件計數，切點分類正確，邊界無假交集，主峰不移位。|
|遺漏無邊節點、刪一條未命中邊、回退碰撞、少填一槽、改配後保護失敗、流值與割不同|各自被盤點、雙路建圖、重播或最優性檢查拒收。|
|開啟 `-O`、改變遍歷順序、不同平手解、子集換入另一批同件數事件|最佳化模式明確拒跑或同樣正確。改序不改最優值。平手各驗合法，子集換件必須拒收。|
|四列逐刪收據錯位、以摘要冒充重算、缺檔仍報精確、負例遭忽略、包內混入私有欄|公開驗包器能抓出結構及證據狀態矛盾。私有重算是否真實仍須原機核實。|

## 6　請回傳的檔案

**優先沿用 CAPACITY02 原包。** 可交原有安全包、外部 SHA-256 和增補包，或在仍未封存的同一安全包加下表。若另交，建議 `controls_cpu_followup_v1.zip` 與 `controls_cpu_followup_v1.zip.sha256`。README 列明父包連結、SHA-256 與同義欄位映射。已有同等欄位不用重複產檔。下列名稱為建議格式，CSV 使用 UTF-8、唯一鍵、表頭、整數件數、未驗填 `NA` 並附原因。

|交付檔案|必要內容|
|---|---|
|`README.md`、`REPORT.md`|實際重播及驗包指令、資料範圍、偏離項、§7 各項結論與失敗原因。|
|`manifest.json`、`inventory.csv`|原提交、勘誤提交、計畫與原機程式版本、輸入封存摘要、執行環境、開始結束 UTC、映射狀態，以及逐項沿用、補跑、缺失與驗證狀態。|
|`readout_loo.csv`|只交四列。`panel,contrast,files,sources,folds_expected,folds_checked,summary_pp,local_min_pp,abs_error_pp,display_pp,receipt_status,reason`。保留全精度，顯示值另列。若只有回覆而無可讀數值，原機欄填 `NA`，文字註明已回報的誤差界。|
|原規格 §8 的 `edges.csv`、`capacity.csv`、`actual.csv`、`retention.csv`、`gaps.csv` 等，或原包映射|兩面板七個端點、原保護診斷、各自分母、已證上下界、可行與未決檔數、名額守恆、來源加總及舊值核對。舊 `retention.csv` 的長件基準是 RAW，另補下一列的精修基準。|
|`capacity_retention.csv`|按 `panel,scenario,solution,baseline` 一列。分最優解和目標解，對應族分 RAW、LOCK2、聯集。報 `before,kept,lost,new,after` 各自的短、長件數，另報 `required_short,required_long,missing_required_short,missing_required_long,recovered_raw,novel_vs_union,net_vs_lock,normal_peaks,duplicate_peaks,moved_slots,total_slots`。不可行列不填假命中數。|
|`certificates.csv`|按 `panel,scenario,solution` 報 `expected_files,exact,bounded,missing,infeasible,invalid,required_feasible,flow_cut_mismatch,replay_checked,replay_failed,protection_failed,hall_checked,hall_failed,lower,upper,attainable,optimal,reason`。前五種端點狀態互斥且合計等於應有檔數。|
|`checks.csv`、`tests.json`|每項 `checked,passed,failed,skipped,reason`。含兩路邊差、逐鍵聯結、舊表比對、來源加總、兩面板選點及新增集合雙向差、正常與重複峰守恆、必要反例及負向驗包。|
|`src/`、`tests/`、`verify_public.py`、`SHA256SUMS`|去識別化演算法、設定與依賴、人工案例、標準庫驗包器及檔案摘要。可引用已封存的同版程式。內部摘要不含自身，外部摘要另對最終 ZIP 產生。|

**私有留存。** 保存每檔輸入連結、事件集合、全邊、槽點、回退、兩套解、等值割、不可行證明和逐刪紀錄，供原機追查。增補包只給面板彙總與必要的通過計數，不公開個別來源逐刪結果、單例群、逐檔或事件鍵、位置、真值、可反查的明細雜湊、原序列、分數、pickle、機器路徑或原始日誌。舊規格要求的逐來源對帳仍在原機完成，若公開會暴露單例，只交加總差、檢查群數和抑制原因。

**封包驗收。** 從乾淨白名單目錄打包，再由新目錄核對 ZIP 外部摘要、內部檔名與摘要，重跑公開驗證器。須拒絕重複鍵、意外成員、路徑穿越、缺列、錯誤加總、未驗卻宣告通過及未允許欄位。以暫存副本故意破壞，確認拒收。人工檢查文字和程式無私密資料。只上傳安全 ZIP、外部摘要或對應發行附件連結，勿提交實驗資料到論文分支。

## 7　回報時請直接回答

1. **R**　四個勘誤表值是否吻合？88 次逐刪沿用哪些紀錄、哪些有原機數值收據、哪些仍僅有文字回覆？公開表與私有重算分列。
2. **C0**　兩面板七個端點各有多少檔已驗精確？完整邊、逐鍵對表、來源加總、最優性和重播各有多少失敗或缺失？
3. **C1**　`D_ALL` 在 U350、U279 各保住多少舊短件、舊長件，失去多少、新增多少？能否用同一份方案各新增 16 件？是否已證明最高？分別回答 `YES / NO / UNKNOWN`，附界限和理由。
4. **C2**　`BD_ALL` 能否連 B 的舊命中都保住？相對 D 的新增中，找回 B 與兩臂全新的各幾件？另報 `C_ALL / AC_ALL` 是否受新增長件影響。有衝突時列不可行檔數、缺額與證明是否通過。
5. **交付**　附版本、附件與 SHA-256。分開報依原規格 §8.3 的原機驗收 `PASS / PARTIAL / FAIL`、各研究問題的答案和未驗項。證明加嚴方案不可行也可以是有效驗收。若有未解缺漏，先交已完成項及缺件表，暫停相應結論。公開包只能核對彙總與收據，原機證書驗收和論文准入另行處理。

[reply]: https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8095273712
[release]: https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-controls-b170cbcf
[oldtext]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/README.md#L22
[fixed]: https://github.com/kuo1234/time-series-research-discovery/blob/4bbdf20922210dba7db5bc8219139b00df07ba6b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/README.md#L28-L35
[verify]: https://github.com/kuo1234/time-series-research-discovery/blob/4bbdf20922210dba7db5bc8219139b00df07ba6b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/verify.py
[summary]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/summary.json
[score]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/score.py
[e6]: https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel2-12a9a3d6
[cap]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/README.md
[agg]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/aggregate.json
[kernel]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/matching.py
