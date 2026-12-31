# E30｜原機驗收、結果 ZIP 與 PR 回報

[總表](README.md) · [單檔接線](HOST.md) · [回傳封裝器](pack30.py) · [前輪協議](https://github.com/kuo1234/time-series-research-discovery/blob/98eb392c42cff7001fddda522283876358f64f59/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night29_plan/RETURN.md)

## 一　相同協議、配對差與不確定性

1. TSB_AD 1.5、原機 rank 1 原窗、NONE、generate_curve 原生 opt 250、完整標記，先每檔後 All870 等權。AP 為 average_precision_score，Standard-F1 為 metric_PointF1 不指定 preds 的最佳門檻。只在隔離端使用最佳門檻。全 870 及各控制記母曲線、實際改變檔數、點數、秩變化、正負差總和、嚴格勝平負及 1e−9 容差版。比較原始 ViT4TS 需同檔同窗同版本同平滑，否則 NOT_RUN。J14 不等同原始 ViT4TS。
2. 每版用封存 42 檔禁快取核正規化、平手、排序、方向及原生對加速最大絕對誤差 ≤1e−9。未變檔須同引擎重現。正式主表只收原生或有逐檔等價收據。必要控制含母臂不動、局部亂位、FREQ 單用、D 平均、放榜影子。隨機對照第一個預定重複跑全原生，其餘 31 可列 FAST_ONLY，位置與警報全部重播。主臂另跑 125／250／500／1000／全相異門檻，最高同分群、正規化新增同分、首跳面積、250 序號 0／1／2／24／249、扣首跳、原生與全相異差。全相異缺件不判穩定。
3. 分 All870、Full822、U350、New472、New248、Tuning48、Distinct805、去 UCR 642、去 YAHOO 611、135／735、W960 可用／缺域、純長／純短／混合、密集程度、盛行率、原榜全漏、有效視圖分層。135 和 735 的逐檔差總和核回 870。另列最差 5% 檔與正貢獻前兩來源占比。子群重疊，不能累計為多次獨立驗證。
4. 沿原機固定 23 來源順序，`Generator(PCG64(16)).multinomial(23,[1/23]*23,10000)` 產生所有主臂共用的來源整群重抽。每來源差總和 a、檔數 n，檔均差 `(w@a)/(w@n)`，來源等權 `w@(a/n)/23`。絕對值與配對差均取線性 2.5%、97.5% 分位。來源少於二不報區間。子群用原有機會來源數重新抽，群差取共同來源。比例要每次重算分子分母，不能平均不同分母的比例。位置和事件也按來源重抽，重複隨機先在同檔平均。真值端逐一移除來源及兩兩移除，報最小剩餘平均差。匿名合併後公開重建只算敏感度。
5. **僅三個預定主比較**。R_D、R_L、R_DL 的 R0 固定榜原生 All870 VUS-PR 各對 WIDE_RX。雙側中心化 `p=(1+count(abs(Δ*−Δ)≥abs(Δ)))/10001`，使用檔均差。三項 p 由小到大乘 3、2、1，依序累積最大值並截到 1，還原臂序。缺臂 p 和調整後值均為 1。其他比較逐項列效應、區間與多重探索限制。Z 先有歷史及合成篩選，只能做開發檢驗。
6. 相對穩定要求 Holm3 <.05、兩種來源重抽差下界皆正、去一／二最小差正、Full822／New472／New248／去 UCR／去 YAHOO 皆正。U350、Distinct805、純短／純長／混合、全量 AP、Standard-F1、全相異不退，去首跳仍正，且機制控制成立。與 RES_RX、W_RX、S、U_ONLY、J14 另各列勝負。只勝 WIDE_RX 只報該差。另報未捨入原生平均及來源整群絕對下界是否各自 >.71。跨越門檻不豁免任何保護。

## 二　位置、誤報和警報

- 六榜逐檔核同 K。`K=首次命中的不同事件數+其餘真點數+正常點數`。其餘真點有可能是有價值的長覆蓋。正常段為入選且標記正常的最大連續段，和全部入選段、整框無交集的空警報分開。每千正常點誤選用 1,000×正常誤選／全部正常點。另列每百提名的正常數、正常最長段、真點移入移出。拒答臂要有自然量、共同前綴、同拒答數隨機對照。空預算不能聲稱降低誤報又保住定位。
- 事件六箱 1、2–15、16–60、61–240、241–960、≥961。每箱原中=保留+毛失，新中=保留+新增。單點精確、±1、±2 各作最大一對一配對，同一預測點不可救兩件。長案件按觸及、每件真點數與比例、下十分位、兩端各 30、內部、全覆蓋、破碎及下降件數。相鄰事件皆 ≤60、正常間隔 <240 定義密集對，回歸 30,010 對，雙中、僅一、雙失、被同框合併另列。
- 警報每個來源建立所有真事件和預測框的完整相交邊 E、空框 B、漏件 M。作者 `F1=2E/(2E+B+M)`，沿原空分母規則，先每來源後等權配對。另交最大一對一配對 F1 和逐點 TP／FP／FN 的 F1。報多框重複命中額外邊、原分峰及平滑峰。長件舊邊承接需要同件且新舊真交點有交集，以最大一對一核，不能重複借邊。
- **交付層級**。分正向證據、同額專項改善、穩定排名、可替換候選四級。R30 六榜對各母臂及 W_RX、J14 都要舊單點、其他短、長和密集雙中零毛失，每件長覆蓋不降，正常點與段不增。要聲稱降低榜內誤報還需正常點嚴減。相對 M2 的兩平滑四格逐格要求作者 F1 來源等權配對下界正，正常點嚴減、空框和正常段不增，一對一及逐點 F1 不退，原件、兩種峰命中、原長件邊、密集雙中零毛失，逐件長覆蓋不降。等框等點另交可行率。原鎖和原副本逐位完整。若主張同一系統全面改善，須有同一臂連續分、重切框與同額位置的聯合成本和逐項結果，缺一就限縮主張。
- 每條線同額列 Pareto 表。排名、位置、警報各自同協議比較。各項不差且至少一項更佳才是點估計支配，另看配對區間。提交每個未過的條件、最強反例與停線原因。舊供給不足、選錯、付不起、事後保護失敗、真正無效分列。即使所有假說都被推翻也回傳。

## 三　需回傳的公開檔案

原機建立全新的平面 STAGING，放 **20 張 CSV 和 9 個文字檔**，不放子目錄。封裝器會加 SHA256SUMS。下列指令印出每張表最低欄位。可以增加匿名欄和 scope／cell 分格。所有表至少一列，未執行要有狀態、分母及原因。

```bash
python3 -B -c 'import pack30 as p
for t,k in p.TABLE.items(): print(t+".csv", ",".join(p.BASE+k.split()))
print(sorted(p.TEXT))'
```

- UTF-8，version=30.1。唯一鍵 job、panel、arm、scope、cell、protocol 皆非空。job 用 [jobs.csv](jobs.csv) 的七種代號。protocol 只用 META、BLIND、NATIVE、FAST_ONLY、SHADOW、LABEL_DIAGNOSTIC、SYNTHETIC。expected=units+missing，同一列同一單位，OK 要全數完成。正常拒答算已處理。NA、NOT_RUN、STOP、INVALID、WITHHELD、INCOMPLETE 需 reason，未知數字留空，不用 NaN。所有條件和控制均要交列，失敗不能消失。
- ranking 與 paired 必有 All870、scope=primary、NATIVE、expected=870 的 R_D、R_L、R_DL 各一列，job=R30 或 E30，base=WIDE_RX。兩表狀態相符，配對表交 base_vus、exceed、p、holm3。缺臂仍留列，p=holm3=1。影子與消融不可用 primary，NATIVE 欄只放實際重算的曲線。配對臂的 p、holm3 及完整數值至少保留 17 位有效數字，使用程式輸出的原始浮點值。所有私有真值上限只進 LABEL_DIAGNOSTIC，禁入主表。

|檔名，均加 .csv|最低內容以外的必要分格|
|---|---|
|jobs、cache、cost、checks|每線 S0–S3、重用／新算、有效相位與欄、幾何、舊回歸、收據、技術失敗、作用量、秒數、記憶體、額度與重試。記實作與原型差異|
|overlap|P30 六箱、位碼、各臂去一、扣控制前後、控制專屬與多路聯集。只用 LABEL_DIAGNOSTIC。小格抑制後交可核邊際和範圍|
|supply|D30 各層全池和四席分開。scope=four_slots 時四席 slots=4×檔數，proposed 是實際進入審查的席數，proposed=rejected+delivered，未供給另列。重複跳過數、配不到、各席精確增失、同額前綴、谷誤併|
|segments|L30 候選、兩端、內部、不同寬支持、正常轉場、匹配長度、未觸及者、共同觸及者、合成固定表／重校準、真實失敗類別|
|actions、payment|R0／R1 鎖與變分、衝突拒絕、回滾、同動作控制。R2 各域上下界、支付、每層拒因、換入換出與正常段變化。entered=exited，normal_delta=true_out−true_in|
|zoom、gpu|歷史／共同域、同格可救、精確與近失一對一、啟動證據、各控制、兩道門檻和實際決策。原圖按正逆、相位、舊新、探針、合成分格，排程真實圖 scheduled=completed=reused+fresh，每列另附 limit。白圖補批、重試另記|
|ranking、paired、groups、density|三指標、原生收據、效應與區間、匿名來源組的檔數與未捨入總和、去一二、勝平負、五密度、最高群和去首跳|
|events、budget、alarm、guard|六榜、六箱、逐件與逐點守恆、長件下降、密集雙中與三種 F1。四格及兩幾何控制、峰、完整邊和所有歷史鎖。guard 不符列 INVALID，保留實際 mismatch|
|frontier|各用途是否過關、對應母臂、最強控制、正常代價、未達原因、適用範圍與後續可否證預測|

另外九檔如下。

1. README.md、decision.md、dictionary.md、commands.md。含計畫與原機 commit、執行順序、完整臂名對照、分母、每個關鍵結論對應表格、限制和可重播命令。
2. manifest.json 設 line="night30"、kind="cpu" 或 "gpu"、family 為 pack30.MAIN、exposed=true、deployment=false、zero_shot=true。人工檢查隱私後才填 privacy_reviewed=true。另列資料規格、GPU 門檻與實際狀態。locks.json 至少交 plan_zip、host、inputs、s0、s1、s2、s3、witness 八個小寫 64 碼 SHA-256。host 是原機實作樹清單摘要，commit 另列。記模型、renderer、原窗、抽樣與評分器集合鎖，不作自我雜湊。GPU 補包另交 cpu_zip 指向已發布 CPU ZIP 的完整 SHA-256，保留 CPU 主表原值與全部狀態，追加 GPU 新列。
3. environment.txt、tests.txt、verify_public.py。原機撰寫獨立核對器，同時接受 ZIP 和乾淨目錄。重算公開分母、P 交集、四席上限、L 覆蓋、交易、GPU 成本、匿名群、Holm3、六榜、四格與結論。測漏來源、改額度、換掉控制、漏保護、作假零損、跨檔付款、少算 GPU、偷塞檔案等都應被拒。私有端另核原圖、標記、全部位元、來源重抽、逐件毛失、求解界和真值隔離。公開無法驗證的列限制。[pack30](pack30.py) 只核傳輸與部分守恆。

只交匿名彙總與公開核對器。依歷史規則合併低頻來源，小格和差分可逆項一併抑制。不得交原序列、影像、token、模型、標記、精確位置、個別事件／檔名／雜湊、逐點分數、私有程式、絕對路徑或金鑰。每筆交易與逐件見證留原機。

## 四　完成後請打包上傳 ZIP

在計畫目錄執行。STAGING 和 DIST 分開，TRUSTED 指向原機已審核的獨立核對器。不得自動執行下載包內的程式。

```bash
set -eu
kind=cpu
python3 -B pack30.py "$STAGING" --kind "$kind" --out "$DIST"
root="night30_${kind}_v1"
archive="$DIST/$root.zip"
(cd "$DIST" && sha256sum -c "$root.zip.sha256")
python3 -B pack30.py "$archive"
python3 -B "$TRUSTED" "$archive"
clean=$(mktemp -d)
unzip -q "$archive" -d "$clean"
(cd "$clean/$root" && sha256sum -c SHA256SUMS)
python3 -B "$TRUSTED" "$clean/$root"
```

另建 Pre-release，建議 tag 為 `s12-vit-night30-<原機提交短碼>`。上傳 `night30_cpu_v1.zip` 和 `night30_cpu_v1.zip.sha256`。GPU 另補時用 kind=gpu 並上傳 `night30_gpu_v1.zip` 和 `night30_gpu_v1.zip.sha256`，不覆蓋 CPU 版。用新目錄重下載全部附件，與原機留存摘要比對，再核外部 SHA、CRC、內部清單與兩種科學驗證。PR #128 留言附連結、兩端提交、完整摘要、重驗、五線完成分母、各層獨補和實付、內部與正常代價、三主臂區間與保護、GPU 門檻、成本與待補。
