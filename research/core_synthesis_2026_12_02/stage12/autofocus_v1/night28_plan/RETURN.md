# E28、Z28｜正式評分、失敗判定與原機回傳

## 一、在同一條盲臂上分開判決

|判決|最低證據|若失敗|
|---|---|---|
|全量觀察過線|原生 NONE 870/870 未捨入逐檔等權 VUS-PR **嚴格 >.710000**|報原值、距離和可動檔。四捨五入至 .710 不算過線|
|相對 W_RX 穩定|下列配對、來源、子群、指標與機制反證全部過|列第一項和所有失敗條件，不以單一來源或最快近似判穩定|
|絕對穩定過線|同臂原生檔均的來源整群 95% 下界也 >.710000|相對差下界為正無法取代這一條|
|同曲線升級候選|以上三層、六榜、四格警報與全部保護都過|若只贏排名，維持舊警報 M2、定位 O 與原鎖，D28 另判|

這是已曝光開發面板。即使四項通過也不能宣稱未見確認。不得混用甲臂 VUS、乙臂警報、丙臂單點。不可拿真值上限、最佳子群、Bi／CAP240 或多次挑臂代替原生分。新候選不自動部署。

### E28_R　分數與歸因

1. 沿用 [前輪協議](https://github.com/kuo1234/time-series-research-discovery/blob/74e58ffa11f3343725692640e10d993f5af04461/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night27_plan/RETURN.md) 的 TSB_AD 1.5、可信端 rank 1 原窗、NONE、原生 generate_curve、opt 250。AP 用 average_precision_score，Standard-F1 用 metric_PointF1 未給 preds 的最佳閾值，不能回傳盲端。每檔完整真值，先檔後均。W_RX 主對照，另列 J14、RX、S、RES、WIDE_RX、RES_RX、U_ONLY 和各自機制控制。有相同檔、原窗、版本的原始 ViT4TS 才加對照，否則 NOT_RUN。保留主表全精度。
2. 每個新原生臂用同 42 檔禁快取重算，與 FAST 最大絕對差 ≤1e−9，先驗輸入、時間方向、正規化和同分。驗不過不混用。主臂和判決必要控制做完整原生，其他僅 FAST 的標 FAST_ONLY。缺支撐按規則回退、無動作或零成交仍算完成。技術缺件不得補基準。
3. 檢查 125／250／500／1000／全相異門檻，沿舊法列 250 取樣序號 0、1、2、24、249 五段面積與總和、最高群點數與陽點、正規化新增同分、反轉、(臂−基準)250 減 (臂−基準)全相異。報扣第一跳的差與全相異敏感度。若全相異退或只靠首跳不判機制有效。全相異成本超限時標缺，不改主判。
4. 全量距標寫為 `870×(.71−mean(W_RX))`。對新臂列各檔差的正、負、淨和與未變數，嚴格突破要求淨和大於距標。另用實際改分檔數 m 列平均所需淨升幅及該域數學餘量 `Σ(1−基準分)`，m=0 不可達。135 長檔和其餘 735 分解必須加回總差。若長檔獲益但其餘抵銷，指出來源、錯誤類別與實際退後真點。六箱有交疊不能把子群檔均相加。
5. 報 All870、Full822、U350、New472、New248、Tuning48、Distinct805、AllNoUCR642、AllNoYAHOO611、W960 573／297、135／735、純長／純短／混合、不同陽性率、事件數、可估與不可估。事件六箱固定 1、2–15、16–60、61–240、241–960、≥961。按原機舊名冊，長檔指 n≥50,000，長件指長度 ≥61。子群只作驗收。
6. 沿舊固定順序 23 來源，PCG64(16) 一次生成 10,000 組有放回同大小多項次數，所有臂對相同來源用相同權重。每次加權來源和除以加權檔數，另列來源平均等權。以線性 2.5% 和 97.5% 百分位給絕對、配對差兩種區間。`diagnostic28.paired` 傳來源分數和或同檔差總和及檔數，**p 只對差使用**。子群只抽有機會的來源，少於兩來源區間 NA。群間差限共同來源、同一權重。公開匿名合併組只能重算敏感度，與私有 23 來源結論分列。
7. 主家族只含 R28_MAP、R28_LIFT、R28_LOCAL 各對 W_RX 的原生 All870 VUS-PR。雙側中心化 `p=(1+重抽差離觀察差的絕對距離≥觀察差絕對值之次數)/10001`。缺臂 p=1。三 p 升序依次乘 3、2、1，累積最大截 1，還原臂序。其他檢定列探索。報檔及來源勝平負、去一與去二來源最小剩餘檔均差、前二正來源貢獻、最差 5% 及全來源支持數。
8. **相對穩定**須 Holm3 <.05、兩種配對下界均正、去一和任二仍正，Full822、New472、New248、去 UCR／YAHOO 各正，U350、Distinct805、純長／純短／混合及全量 AP、Standard-F1、全相異各不退。須通過 [VISION](VISION.md) 各自的控制。對更強舊臂未贏，不能稱全面優於舊法。排序有效、估長準確、取消名額有效是三個不同結論，分別給證據。

### E28_L　單點、長件、警報與誤報

- 六榜逐檔 1% 先早及先晚各 floor／ceil 四份，另先早 ceil 0.5% 及 2%。主格先早 floor 1%。各對 W_RX、J14，D28 對自身母榜。核 K、進出、排序同分。`distinct+duplicate+normal=K`，分別為每個被命中事件的第一點、其餘真點、正常點。正常段為選中且為正常點的最大連續段。列每千正常點的誤選、正常段數及最長段。
- 每檔按原事件鍵統計原中、保住、增、毛失、新中、雙未中。單點用精確位置，另列 ±1 和 ±2，不得替代。長件逐件比較觸及、覆蓋點與比例、第十百分位、兩端各 30、內部及分裂。相鄰兩件都 ≤60 且中間正常點 <240 為密集對，核雙中、僅一、雙失、誤併和原雙中毛失。位置副本從 `receipt` 起算，另補逐件及配對。六榜對 W_RX 原單、短、長、密集雙中均零毛失，每件長覆蓋不降，正常點與段不增。對 J14 有損不得稱歷史全保。
- 在**每條新曲線重新切框**。沿 NIGHT26 同版平滑、比較符、邊界及同分規則，Bi／CAP240 各固定 α=.1 與逐檔等 M2 點數，正式四格。另補各自等框等點兩格，列幾何不可行。主對照同格 M2，W_RX、J14 另列。每來源列完整相交邊 E、空框 B、漏件 M，作者 `F1=2E/(2E+B+M)`，原空分母規則，先各來源再等權配對。另列最大一對一配對與逐點 TP／FP／FN、正常點與段、重複邊、長件舊邊、原分與平滑峰。作者 F1、Standard-F1、逐點警報 F1 分表。
- 四格各須作者 F1 對 M2 的來源等權差下界正、正常點嚴格減、空框不增、逐點及一對一 F1 不退。舊單點、其他短、長件接觸與兩種峰、長件原邊、密集雙中零毛失，每件長覆蓋不降。不同切框時由原件與新框是否仍有交核接觸，原邊另按同件且新框與原框的真交集有交，用一對一承接，禁止重複借同一條邊。若與舊原機規則不同，另列兩版。O、P0、D0、PEAK、CTX、M2 原始副本位元完全不動。D28 依 [交易判決](INTERVENTIONS.md) 另驗，不抵銷新排名的損失。

## 二、Z28 匿名回傳白名單

原機以全新平面目錄備妥 **21 張 CSV 和 9 份文字檔**。檔名及最低欄名以 [pack28.py](pack28.py) 的 TABLES、BASE、TEXT 為準，下述額外分析分列或增欄。每表至少一列，未執行也保留原因。列出表頭可執行

```bash
python3 -B -c 'import pack28 as p
for t,k in p.TABLES.items(): print(t+".csv", ",".join(p.BASE+k.split()))'
```

- UTF-8，version=28.1。唯一鍵 job、panel、arm、scope、cell、protocol 均非空。job 依 [jobs.csv](jobs.csv)。cell 區分箱、控制、格、組或統計量。每列一種單位，expected=units+missing，對應應有、實有、技術缺件。盲拒答、幾何無機會仍計執行。完整為 OK。NA、NOT_RUN、STOP、INCOMPLETE、INVALID、WITHHELD 填 reason，未知數值留空，不用 NaN、Inf、零代替。
- protocol 限 META、BLIND、SYNTHETIC、NATIVE、FAST_ONLY、SHADOW、LABEL_DIAGNOSTIC。ranking.csv 必有三主臂各一列 All870 / primary / NATIVE，expected=870，job=R28，缺臂保留狀態。其他基準、控制不同 scope。不得把 P28 或 D28 送入 ranking。以下表名均加 .csv。

|表|必要證據與分母|
|---|---|
|jobs、cache、checks、cost|12 工單含 S0–S3、歷史／共用／新算與 42 重算、兩格網物理核對、可重用率、零 GPU 工單、執行秒數與 RAM／VRAM、變造測試。Z28 包內記封裝前狀態，下載證據另貼 PR|
|corrected_pairs、ceilings、quota|同引擎兩容差、可動數、未動差、舊選擇域逐層可行數及上限。混合峰對與第三距離抽查併入 checks／allocation。quota 的 selected=budget，target=hit+missed，按點和事件另格。連續干預的曲線值及 D 可行域在 ceilings 分 scope 標示是否確證上限|
|span、size_error、objects、allocation|各寬截斷、相位、可靠率、留一預測、估長誤差與未配。objects 的 proposals=accepted+rejected+merged，分組前後以種子為單位，新增拆峰另格。供給漏斗、四區公平、等曝光、各階段可見、提名與被排擠數|
|counter、gpu|CPU 刪票、合成閘門、真實換圖與殘留。候選≥嘗試≥有效，列無支持、假欄污染、兩相位及整群區間。正逆、重用、白圖、補批、重試分格，scheduled=completed=reused+new_images 指計畫內實圖，額外成本另列|
|exchange|SHADOW，原 K=最終點數，entered=removed 為實換。鎖、段數、拒答、逐件覆蓋下降、雙中毛失、自然／同額／隨機、各入口與供體、盲換對隔離上限。主模式 arm 用 free、single、pair，母榜與控制寫 scope 或 cell|
|ranking、paired、clusters、density|完整原生三指標及區間、差、去一二、來源勝負與 Holm3、匿名組同檔數及分數和、五種密度與五段面積、可動檔數、距標總差、正負總和及新分數支撐|
|events、alarm、guard|原中=保住+毛失，新中=保住+新增。六榜六格、四格判決、兩峰、原邊、逐點和一對一、密集對與正常段。All870 / O 核 4350 窗、21750 點、735 單點、637448 原鎖點、0 異動|

其餘九檔如下。

1. README.md、decision.md、commands.md、dictionary.md。記原機提交、計畫與實作差、所有執行命令、欄位與單位、四項判決、P 到 D 各結論及第一失敗點。
2. manifest.json 含 line="night28"、exposed=true、deployment=false、threshold=0.71、zero_shot=true，人工隱私審核後 privacy_reviewed=true。locks.json 記 S0–S3、計畫包、原機接線、資料集、原窗、模型、渲染、評分器、各臂、抽樣和私有見證的集合 SHA-256，避免自我雜湊。
3. environment.txt、tests.txt、verify_public.py。環境去路徑，列回歸與變造收據。由原機另實作獨立科學核對器，支援 ZIP 和全新解壓目錄。驗格數、分母、回歸、配對、Holm3、機會守恆、費用、鎖及結論一致。故意刪臂、換門檻、交換標記格和盲格、竄改摘要、漏來源、重複付款、擅改毛失、偽造通過、多放檔都應拒收。匿名合併後無法重建私有逐檔／逐件及 23 來源抽樣者，原機先獨立核對，公開可核範圍及見證。

不得上傳真值、序列、逐檔識別或雜湊、座標、私有輸出／NPZ、模型、圖像、私有偵測器程式、路徑與憑證。沿用前輪匿名合併，小格及可由交叉相減還原的格抑制。每檔人工查隱私。封裝器只查白名單、部分欄位、守恆及 SHA，不能取代科學驗收。

## 三、打包、發布與回下載

STAGING 只含 30 檔，DIST 全新，TRUSTED 為已審核且雜湊固定的本機核對程式。不要自動執行下載包中的程式。

```bash
set -eu
python3 -B pack28.py "$STAGING" --out "$DIST"
zipfile="$DIST/night28_results_v1.zip"
python3 -B pack28.py "$zipfile"
python3 -B "$TRUSTED" "$zipfile"
clean=$(mktemp -d)
unzip -q "$zipfile" -d "$clean"
(cd "$clean/night28_results_v1" && sha256sum -c SHA256SUMS)
python3 -B "$TRUSTED" "$clean/night28_results_v1"
```

**請原機完成後打包上傳 ZIP。** 另建 Pre-release，建議 tag 為 s12-vit-night28-加原機提交短碼，上傳 **night28_results_v1.zip** 和 **night28_results_v1.zip.sha256**。換新目錄下載，比對原留存 SHA、外部摘要、CRC、內部 SHA 與上述雙驗。回覆 PR #128 附提交、兩個連結、完整 SHA-256、完成／停線分母、四項判決、三主臂分數和下界、反推誤差及未配率、P28 分支差、GPU 閘門與成本、D28 淨增及毛失、下載驗收收據。無一臂過線也照交，不覆蓋 NIGHT27 或 U25。
