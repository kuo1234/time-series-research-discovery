# 原機工作單　CPU 補查、登記與獨立驗證

[計畫](README.md) · [方法](METHOD.md) · [判決](EVALUATION.md) · [ZIP 內容與回傳](RETURN.md)

## 0　從哪一份程式開始

這是實驗規格，v1 入口尚不會產生 v2。以[舊執行提交](https://github.com/kuo1234/time-series-research-discovery/commit/4841f6ead653b90b6573fee5dd7906f076c95838)為實作起點，保留其完整目錄供回歸，在相鄰 `mp/tri_v2/driver/` 實作新版本。不要改寫任何舊封存。`PLAN_SHA` 填本計畫在 PR #123 公告的 40 位提交。下段只準備目錄和版本，並未執行實驗。

```bash
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
: "${PLAN_SHA:?Set PLAN_SHA to the plan commit from PR 123}"
git fetch --no-tags origin refs/pull/123/head
git merge-base --is-ancestor "$PLAN_SHA" FETCH_HEAD
git fetch --no-tags origin refs/heads/exec/s12-tri-v1
V1=4841f6ead653b90b6573fee5dd7906f076c95838
git cat-file -e "$V1^{commit}"
ROOT=research/core_synthesis_2026_12_02
MP="$ROOT/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp"
WORK=$(mktemp -d "$HOME/tri-v2.XXXXXXXX")
mkdir -p "$WORK"/{legacy,dev,smoke,registration,formal,verified,scored,delivery}
git worktree add --detach "$WORK/code" "$V1"
git archive "$PLAN_SHA" "$MP/tri_v2" "$MP/tri_validation/review" | tar -xf - -C "$WORK/code"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY="$HOME/vlm4ts_phase_r/venv/bin/python"
MODEL="$HOME/explore_2612/S12_PAPER11/upstream/model.pt"
EU="$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py"
printf '%s\n' "$WORK" "$WORK/code/$MP/tri_v2" "$WORK/code/$MP/tri_validation/driver"
```

如分支已移動，按完整提交取回。舊 v1、v1.2 的回歸依賴與目錄見[前版準備步驟](../tri_validation/RUN.md)，包含 stage4、舊 driver 及授權可用的實際資料。v2 實作請另立提交或完整檔案摘要清單，和計畫 SHA 分開。CPU 工作使用 `CUDA_VISIBLE_DEVICES=''` 的子程序，禁止 `python -O`。指定輸入與工作目錄，所有寫入都在新版本目錄。

## 1　第一階段，先做 CPU，不重跑 ViT

### 1.1　取回來源

|只讀輸入|要取的資料|角色|
|---|---|---|
|[tri-v1 正式包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v1-4841f6e)及[封存公告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7889379038)|`tri_v1_results.zip` 及 S4、S5、S6、CLOSE、Q2 五份 `tri_v1_<批次>_points.zip`。各自解到對應批次下的 `local/*.npz`|全部重播，列出舊 S 合併和逐批結果。CLOSE 和 Q2 分開|
|[舊真實資料批次 v1.2](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v12-79b3b63)及[舊版摘要](../ad_validation/review/AUDIT.md)|`ad_v1_results.zip` 的 R_P11、R_EXT6，對應 `ad_v1_<批次>_points.zip` 或原機副本及授權真值。釘選 `79b3b63be6abc9dd116338b8b9d15f7c869315b8`|492 與 42 條已曝光開發資料。P11 含合成子集，EXT6 曾參與選法，均不得轉作 R_NEW|
|[v1 CPU 補查](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v1-cpu-4841f6e)與[上輪審查](../tri_validation/review/AUDIT.md)|`ad_cpu_audit.zip` 的 checks、原表、既有校準與回歸。優先使用原機保留的授權逐條明細|核對舊 A＋B 和 A＋D000。只有群組摘要時不能反推逐件八格|
|更早 S1–S3、Q 與既有登記紀錄|只取新舊 key、輸入摘要、種子及曝光清單。若需從頭重建 v1 校準，另按前版取 S1–S3 的原點分|隔離查核，不重列成新樣本，不要求重跑舊 GPU|

可用原機唯讀副本。逐包對外層及內層摘要。缺舊配對真值或點分，能從舊表讀的項目先交，受影響項目明記 `INCOMPLETE`。舊資料取得權限不自動延伸至公開逐條資訊。

### 1.2　請照順序交付的 CPU 補查

下表工作均以 v1 原始資料為 DEV。每張表的欄位和檔名見[交付單](RETURN.md)。計數先以同條、同事件、同方向、同檔位配對，後按來源和長度彙總。不能把來源彙總相減當成獨中數。

|工作|必要內容與驗收|
|---|---|
|C0　重播舊版|對照 v1 實作和舊版 seal、清單、NPZ 每檔與 29 路每陣列、三別名、預測、評估表。舊 v1.2 只有原有的預測表，新增峰與政策用 tri-v1 補查程式重建。A、X、Y 原段、原峰、U 峰、作者計數及 v1 guard、quota 都要對回原值。列出每個差異的階段與原因|
|C1　真事件互補|用 [A3P,X,Y] 及 [ORIG,X,Y] 各做覆蓋與標中八格，兩套再以四位命中交叉。原 A 獨中、僅 Y、兩者皆可救且 X 失去分開。按 X 未覆蓋、覆蓋但失峰、共段競爭、候選不足、排序錯誤分解。用 v1 `comparison=AM0` 配對得失核對邊際|
|C2　正常區域重疊|正常點上做 [A,X,Y] 三位遮罩八格，列獨有與共同外點。純正常、事件前、間隙、事件後各列。另在原始警報段層級記無交集 FP、與另一臂 FP 互相交疊或獨有、跨越多件、合併與碎裂。按來源及 T 列全空與正常觸發。逐段和逐點不能互換|
|C3　保護與補段|全跑 [方法表](METHOD.md)。每一份 Araw、A3、Y3 依序追蹤弱段、證據不足、已在段內、落入被刪段、距離過近、補段競爭、未入候選、重排、最終命中。對 FULL 與 NO_A、NO_Y、NO_BOTH 做直接對照。逐次列補段帶回的最後覆蓋、最後命中、FP 和正常時間|
|C4　縮邊與去留|X → GUARD → TRIM → ADD 各步對原 A 和前一步，按同一事件核對得失。查原 FP 被刪、碰到事件的段縮成 FP、邊界漏失和純正常時間。GUARD 對同名額 QUOTA、FULL 對 NO_TRIM、NO_GUARD、A_MAIN 分開。另交正常校準|
|C5　多峰與拆分|ADD 同段做 C4 四候選、擴充候選、PICK4、PICK、MULTI_ONLY、FULL。供研究的四候選集合 C4 和本表第 C4 項工作分欄。核對容量、切點、每段點數、點誤報及一對一。CLOSE 加入同峰同名額中點切割對照。逐列查 1、4、16、60、240 間隔，單獨列方波單點、長段被誤拆及近距離全漏|
|C6　配對正常投影與脆弱性|S、Q2 以注入範圍投影到同一對的正常側，分覆蓋與峰列雙方、僅注入、僅正常、皆無。CLOSE 按 block 投影各事件，正常側真值始終為空。P11 重列排除既有 DEV、近常數、同值去重兩端及逐一剔除 Yahoo／NAB／NASA，與 EXT6 分列。沿用舊排除清單，不能另選不利個案|
|C7　正式前驗收|全方向、三檔及最大檔對照，原機輸出 DEV 數值與獨立資格分欄。通過下列測例、封存與假資料回歸，打包上傳 `tri_v2_cpu.zip`，先在 PR 留資料缺口及版本|

**最少要對回的 v1 觀察值。** 只作舊版輸入回歸，精確值以舊表為準。雙向固定 0.1 的 S 原 X 為 FP 7,601、FN 46、單點 132／40、2–60 點 543／393。X 對 Y 的 2–60 點獨有標中為 5／4。CLOSE 的 X 相對 A 事件外點 +3,155。P11 的 X 對 A3P 單點標中得 23、失 43。若不符先查原 A 峰與 A3P、合併種子與重複資料、α 和方向，不要依目標值改公式。

<a id="quiet"></a>

### 1.3　獨立於主方法的正常校準

這輪另問「能否讓一條純正常序列完全不發報」。只在舊 S4–S6 正常側凍結，按 T、方向、方法分格，不依背景選閾值。舊 S4–S6 已曝光，僅可校準和開發，不計新通過。不得套舊版 cal95 的門檻到 v2。

1. 固定 0.1，各法分別算每段的強度。下列所有 Z 都先在完整時間軸計算才取段內值。原 A 為段內 `max Z(H_A)`，X 為 `max Z(H_X)`。FULL 的主段子段用該子段內 `max Z(H_X)`，補段子段取其所有原始合法提案在該子段內的 `Z(H_來源)[t]` 最大值。若該子段無中心，使用該子段內 `max Z(H_X)`。全程使用全條 Z。
2. 每條用所有輸出段的最高強度，無段記負無限並保留在分母。格內由小到大取第 `ceil(0.95×(n+1))` 個，從 1 起算。若超出 n 或無有限門檻，該格 `INSUFFICIENT`，不可拿鄰格補。保存 n、k、值、正常清單摘要及來源 seal。
3. 只在新 S 固定檔另列 QUIET95，各方法按自己的凍結格只留嚴格超過的整段及原峰，不另外救回。每 T、每背景、總計都列正常觸發及犧牲的覆蓋和標中。每個 T 觸發率均 ≤5% 才算達成安靜目標，另對自己的未校準母臂套短事件與 FN 不退。不能只報合計，不能參加 F1-max。此為經驗目標，不保證真實資料也有 5% 上限。

## 2　原機必做測例與程式更動

- 複用 v1 的 `predict.py / scores.py` 兩圖取分、舊 `detect.py` 基準及 `evaluate.py` 作者計數。新增 v2 各種來源提案、保留集合、名額、候選與子段關聯。舊評分假設只刪完整段，須以原始遮罩、階段遮罩和父子關聯重寫，只有 GUARD 可以套原刪報等式。
- 最少測全空、常數、同高平台、序列首尾、截尾窗、僅 A 原峰、僅 A3、僅 Y、兩臂同點、部分重疊、主段空仍可補一次、提案與主段相距 1 或 2、補段相鄰合併、超額及排序平手。E 的半徑 4／5、峰距 1／2、谷差恰 1、禁止切中心、兩峰無合法谷、四峰上限、重排平手及多次插入都要有預期輸出。
- 另測只改峰計數恆等、縮邊把 TP 變 FP、切入一個長事件導致重複 TP、一段碰兩件且間隔僅 1、寬 4／6 共段正反順序、無純正常或缺一類短事件、無合格 R、已登記 R 缺件、只有三群、同血緣多通道。小型手建案例用一般二分配對驗容量。打亂真值和配對資訊後預測位元組必須不變。
- 更新 `cohorts.py / real.py / stats.py / export.py`。不能沿用寫死的舊正式批次、R_NEW 未跑、`claim_status`、固定方法數或僅依 source 分群。獨立資格來自登記及查核，模擬測例不納入成績。並行、單程序與中斷續跑須有相同輸出。刻意破壞最後一批 seal，確認全批都沒有開標紀錄。

## 3　獨立批次

沿用 [v1 資料配方](../tri_validation/RUN.md)與[產生器](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_validation/driver/cohorts.py)，只換下表種子、批名和 ID 前綴。不得直接調用仍綁定舊版種子的 CLI。先查原機曝光紀錄。若種子先前用過或出現未預期的同值序列，預測前停止該批、另版登記，不能在看分數後換 seed。

|批次|固定 seed|原機產生內容|
|---|---:|---|
|SMOKE2|2026122300|舊 `_stress(seed,True)`，四對加首條正常去尾 7 點，共 9 條，獨立測試目錄，不參與任何正式統計|
|S7、S8、S9|2026122301、2026122302、2026122303|各 288 對、576 條。三批合併為新 S，仍只分四背景|
|CLOSE2|2026122304|沿用 `_close` 的 112 個 block，每塊 1 正常＋5 間隔變體，共 672 條|
|Q3|2026122305|沿用 `_square`，96 個共享噪聲與起點的 block、272 對、544 條|
|R_NEW|登記版本及清單|獨立且獲授權的完整來源，沒有則明記 `NOT_RUN`，不以舊資料替代|

- **S** 保留 sin、square、chirp、ar 順序，T＝1440、2880、5760，每格 i＝0…23。用舊 `_stress(seed,False)` 原抽樣順序。寬度 `[1,2,8,24,60,120][i%6]`，每寬度各有 ±2、±4 倍背景母體標準差的矩形注入。至少留兩端 240 點。每個 pair 分別推論正常與注入，不能共用分數或參照庫。
- **CLOSE2** 每條 T＝2880，背景順序同 S，寬度向量依序 `[1,1] [1,8] [8,1] [8,24] [1,120] [120,1] [1,1,1,1]`。每個背景、向量 p、重複 r＝0…3 用 `default_rng([seed,family_index,2880,p,r])`，沿用 v1 相位、噪聲、起點及第 j 件幅度 `[2,−2,4×(−1)^j,−4×(−1)^j][r] × std(x)`。五條注入用同一乾淨背景與起點各自生成，間隔為 1、4、16、60、240 個正常點。整體與近距離子集各只納一次該正常側。按單一 g 評風險時補回同 block 正常側，禁止加總五個 g 的正常結果。強度與符號耦合，分格解讀。
- **Q3** 半週期 144、T＝2880，六寬度、強度 2／4、正負、四次重複，分 outside、inside、cross。單點沒有 cross。保留對應條件的獨立正常側，優先查看弱內推單點，不能排除難格。兩種壓力測試均只以 block 描述。
- **識別碼** 保持 [v1 的原字串順序](../tri_validation/RUN.md)，前綴 `tri-v2`，批名換新。S 對為 `tri-v2/{batch}/{seed}/{family}/{T}/{i}`，CLOSE2 塊為 `tri-v2/CLOSE2/{seed}/{family}/{p}/{r}`，Q3 塊為 `tri-v2/Q3/{seed}/{w}/{h}/{s}/{r}`、加 `/{condition}` 得 pair。pair 原字串加 `/0`、`/1`，CLOSE2 加 `/normal`、`/gap/{g}`，試跑尾條加 `/tail`。以每個完整原字串 UTF-8 的 SHA-256 前 24 個十六進位字元取 ID。另對連續小端 float64 值列取完整摘要，跨舊批及所有新批核對 key、種子和內容，保留舊 P11 已登記同值例外。共享 block 是設計內配對，不可當新獨立來源。
- **R_NEW** 預測前按[來源規格](../tri_validation/RUN.md)查版本、授權、設備、系統、時間、標註完整性、重疊和曝光。排除已看過的 P11、EXT6、O1、舊確認資料及同源的相鄰切片、重採樣、改名鏡像或其他通道，尊重專案保留清單。每條至少 660 點、有限、非常數、順序間距已知，取完整合格序列，不依標籤、異常率或寬度挑片。無標註不能當純正常。共享系統歸同一 `lineage_group`，代理標籤僅探索。預先記納排與授權。若 R 日後才有，必須沿用同一凍結版本及參數，在看到其標籤前另登記、封存及驗證。

## 4　先封存、全批通過、再讀真值

上一輪各批重播後即開標，[時間紀錄](../tri_validation/review/AUDIT.md)顯示未等待全批。這輪的驗證程序只能寫收據，不能呼叫 `truth`。以下是需實作的工作順序，各批都要有實際指令紀錄。

1. **預檢。** 模型 SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`，作者評估器 `1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`。沿用推論模式、FP32、batch 16、關 TF32、Agg，記錄作業系統、庫、CUDA、GPU、字型、環境與相依鎖定。以 SMOKE2 跑到解包。確認清單通過，隔離檢查的 `isolation.json` 及完整 SHA 必須留存。
2. **登記。** 在 PR #123 公開計畫 SHA、實作 SHA、完整程式清單摘要、參數及校準摘要、資料資格、每批 seed／條數／清單摘要、R 狀態和 UTC。登記前核對 JSON 的方法名、數值、種子與本文。JSON 是參數清單，各步實作細節以方法及驗收文件為準。若 CPU 結果引發方法變動，必須先另立計畫版本，原版本結果照留。正式資料尚未推論前凍結。
3. **預測與封存。** 每條只做兩張圖的 ViT 編碼。凍結 29 路 NPZ，CPU 產生每個方向、檔位、基準和消融的遮罩、保護、提案、排名及子段。不得用標籤決定哪些方法才執行。每批 `seal.json` 綁定輸入、程式、權重、參數、校準及所有預測檔案，封存後不可續寫。同一登記內所有批次預測完成，再一起公開各自 seal 完整 SHA。無候選 R 先登記未跑，不加入待驗批次。
4. **全批驗證。** 啟動新的 CPU 程序，只讀公告 SHA、封存、點分及凍結設定。核對每條收據、NPZ 和陣列，重播全部預測並逐位元核對規範化內容。逐批產生 `verified/<batch>.json`。統一程序等待**每個**返回碼，核對登記集合、公告及所有收據，全部 PASS 才原子寫入 `verified/all_pass.json`，內含各批 SHA、返回碼及完成 UTC。缺批、變更、重複或任何一批失敗都不建立通行檔，不開任何一批標籤。
5. **開標與評分。** 另啟新程序，核對通行檔摘要、全部檔案未更動及批次一致，之後才能讀真值。記 UTC 和程序順序，必須 `max(verified_utc) ≤ all_pass_utc ≤ min(reveal_utc)`。各批可在此之後平行評分。真值及評分寫入獨立目錄，禁止回填預測或改門檻。依[判決文件](EVALUATION.md)產出每一張表、來源失敗與資格說明。
6. **失敗處置與交付。** 檔案傳輸失敗只從原封存重傳，恢復後仍須全批重驗。程序、資料或預測版本變動要另登記。已意外開標則失去該批未見資格。無法完成時保留失敗與未開標狀態，交部分包並明列缺件，不以零或舊結果補。正常完成時必須按[回傳單](RETURN.md)打包上傳、重新下載、逐包核對並回報。
