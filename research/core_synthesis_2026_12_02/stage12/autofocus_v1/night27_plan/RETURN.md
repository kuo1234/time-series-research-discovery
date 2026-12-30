# E27 與 Z27｜分開判決、回傳及離線驗收

## 一、先填四個獨立結論

|結論|同一主臂須滿足|未過時的回報|
|---|---|---|
|全量觀察過線|870/870 盲輸出，原生 VUS-PR 未捨入檔均嚴格 >.710000|實值、距離、相對 W_RX 差。不可用真值挑臂、最佳子群或全相異替代|
|相對 W_RX 穩定|通過下述 Holm3、兩種下界、去來源、面板、指標及機制控制|第一個失敗條件及其餘失敗項。已曝光面板只作開發判決|
|絕對穩定過線|同臂原生檔均的 95% 來源整群下界也 >.710000|另列來源等權絕對區間。相對差下界為正不足以證明這一點|
|同曲線可升級|同臂排名達標，六榜、正式四格與歷史鎖保護全部通過|若只過排名，警報和定位繼續沿用 M2、O。D27 僅驗名額交換|

### E27 排名及統計

1. 隔離端沿用 TSB_AD 1.5、NONE、rank 1 原窗、原生 generate_curve、opt 250。逐檔 AP 用 average_precision_score，Standard-F1 用 metric_PointF1 未指定 preds 的最佳門檻。不得把該門檻送回盲端。W_RX 是主對照，另給 J14、S、RES、RX、RES_RX、WIDE_RX 及各支線控制。若缺同協議 ViT4TS，填 NOT_RUN。舊臂只承認 [P27_BASE](PROTOCOL.md) 一致的收據。
2. 每個新原生臂以 S0 預定同一批 42 檔禁快取重算，FAST 與原生最大絕對差 ≤1e−9。補 125、250、500、1000、全相異及同分敏感度。沿 NIGHT26 切 250 取樣序號 0、1、2、24、249 的五段，核各段和，列最高群大小與陽點、正規化同分合併、名次反轉，報 (新−基準)250 減 (新−基準)全相異。支線控制未跑原生時標 FAST_ONLY，機制證據未齊不得宣告穩定。
3. 主表 All870。另列 Full822、U350、New472、New248、Tuning48、Distinct805、AllNoUCR642、AllNoYAHOO611、W960 支撐 573／297、135／735、真實純長／純短／混合及六箱。子群預先沿用舊名冊，135 長檔指序列長度，≥61 長件指事件長度。分組重疊勿相加。所有差在同檔同口徑下算。
4. 沿用 NIGHT26 固定順序 23 來源整群配對抽樣，PCG64(16) 多項次數，10,000 次，跨臂、同來源跨支撐群用同一份權重。每次加權來源差總和除以加權檔數，另以來源均差等權。線性 2.5／97.5 百分位，分報絕對值及差。子群只抽有機會的來源，少於兩來源不報區間。雙側中心化 p=(1+滿足 abs(重抽差−觀察差)≥abs(觀察差) 的次數)/10001。報檔、來源勝平負，去一、去二最小剩餘差，前二正貢獻、最差 5% 與來源支撐。分母為零留空註明。
5. 唯一主家族 A27、B27、R27 各對 W_RX 的 All870 原生 VUS-PR。未完成的 p=1，三個 p 由小到大依次乘 3、2、1，累積最大再截 1，回填原次序。要求 Holm3 <.05、檔均及來源等權配對下界皆正、去任一及任二仍正，Full822、New472、New248、去 UCR／YAHOO 皆正，U350、Distinct805、純長／純短／混合與全量 AP、Standard-F1、全相異均不退。另依 [A／B](RETRIEVAL.md) 與 [R](ROUTE_SWAP.md) 排除同額簡單控制、錯位、僅首跳等解釋。其他檢定列探索，缺臂不遞補。人工修復與可行上限只放 LABEL_DIAGNOSTIC，禁止進盲排名表。

### E27 事件、警報、鎖定

- 六榜為 1% 先早及先晚各 floor／ceil 四份，再加先早 ceil 0.5%、2%。每檔核 K、入榜異動與正常點最大連續段。各對 W_RX、J14，D27 另依同母榜。按單點精確、±1、±2、六箱、2–60、≥61 列事件總數、舊中、保住、新增、毛失、新中、雙未中。容忍不得代替精確。按原事件鍵核對。長件列每件覆蓋點與比例下降數、總量、事件平均及第十百分位、兩端 30 點、內部和分裂。相鄰兩件均 ≤60、正常間隔 <240 為密集對，報雙中、只中一、雙失、合併及原雙中毛失。
- 依 NIGHT26 凍結平滑、閾值比較與等額算法，在每條新曲線重切 Bi、CAP240，各固定 α=.1 和逐檔等 M2 點數，構成正式四格。另補各自等框等點兩格。每格以同格 M2 為主，W_RX、J14 另列。逐來源交相交邊 E、空框 B、漏件 M 及作者 F1=2E/(2E+B+M)，沿舊空分母規則，先算來源再等權配對。另交最大一對一配對、逐點 TP／FP／FN、正常總點與誤報點、重複邊、長件舊邊、原分峰、平滑峰。禁止合併來源後重算代替。
- 四格各須作者 F1 對 M2 差下界正、正常點嚴格減、空框不增、逐點與一對一 F1 不退。既有單點、其他短件、長件接觸與兩種峰、長件原邊、密集雙中均零毛失，每件長覆蓋不降。六榜對 W_RX 原件全保、逐件長覆蓋不降。J14 另列，若損及舊件不可稱歷史全保。O、P0、D0、PEAK、CTX 和母框原副本全鎖。D27 按 [交換判決](ROUTE_SWAP.md) 另驗，不得替排名臂抵銷毛失。

## 二、原機打包字典

只交匿名平面目錄。UTF-8，**18 張 CSV 與 9 份說明和核對檔**。每表至少一列。完整最低欄名由 [pack27.py](pack27.py) 的 BASE、TABLES 定義，以下分析欄請增列或分格，並寫入 dictionary.md。可直接印出表頭。

```bash
python3 -B -c 'import pack27 as p
for t,k in p.TABLES.items(): print(t+".csv", ",".join(p.BASE+k.split()))'
```

- 共通欄 version=27.1，唯一鍵為 job、panel、arm、scope、cell、protocol 六欄，均非空。job 依 [工單](jobs.csv)。cell 用於區分預算、對照、箱、種子、統計量或匿名組。每列 expected=units+missing，對應應有、實有、技術缺件，同一列只用一種單位。盲拒答仍算已執行。OK 須齊全，無機會 NA，其他 STOP、INCOMPLETE、NOT_RUN、WITHHELD、INVALID 均填 reason。未知數值空白，禁止 NaN、Inf 或補零。
- protocol 取 NATIVE、FAST_ONLY、LABEL_DIAGNOSTIC、SHADOW、META、SYNTHETIC、BLIND。ranking.csv 唯有 A27、B27、R27 各一列 All870 / primary / NATIVE，expected=870，缺臂照留狀態。其他基線或控制用不同 scope。下表名稱均加 .csv。

|表|至少要能查證的內容|
|---|---|
|jobs、cache、cost、checks|12 工單狀態、S0–S2、歷史／共用／新算、42 抽驗、誤差、秒數與峰值記憶體、鎖定、變造及零 GPU。Z27 包內列出包前檢查，回下載證據另貼 PR|
|cause_by_axis、rank_bins|P27_C 各群六箱 16 格、單做與 Shapley、移除、錯位、千點效率、毛失、五個原名次帶。A 的固定提案枚舉及 R 的可選域上限另列診斷格|
|projection、zoom_funnel|五種投影及衝突回退。九路原額／同寬／跨寬／同中心，target=locked+no_donor+exhausted+trimmed+paid。All870 / W30 / within 歷史單點 194→28，毛失另計|
|segment_support|按長度列全部起點→完整四視圖→至少八參照→可取三段→過門檻→入選，依序非增。附參照缺口、同額率、首觸各關及 B 榜內外可動量|
|route|選臂 × 支撐 × 事件組成，檔數與差總和、正負貢獻、上限差、錯位分派與缺證據率。四臂合計回 870|
|swap|D 線 SHADOW。k 為原名額，paid 為最終總入選數，二者相等。entered=removed 才是交換數。distinct 首個真點、duplicate 其餘真點、normal 正常點三者合計 k。附拒換、長覆蓋下降、密集毛失、隨機與同額比較|
|ranking、paired、clusters、density|原生三指標、來源整群區間、配對與校正、去一二、匿名組檔數及三指標和、五種密度與五段面積。公開匿名組敏感度與私有 23 來源檢定分列|
|events、alarm、guard|舊中=保住+毛失，新中=保住+新增。六榜六格、四格判決、兩種峰、等額、正常點段及 O 原位核對。All870 / O 為 4350 窗、21750 點、735 單點、637448 鎖點、0 異動|

其他九檔如下。

- README.md、decision.md、commands.md、dictionary.md 記錄原機提交、介面差異、計畫摘要、全部命令、列鍵及分母、四項結論、各線第一個失敗條件和下一步。
- manifest.json 含 line="night27"、exposed=true、deployment=false，人工檢查後 privacy_reviewed=true。locks.json 記 S0、S1、S2、計畫 ZIP、評分器、原窗、輸入、控制及原機私有見證的集合 SHA-256。避開自我雜湊。
- environment.txt、tests.txt、verify_public.py 提供去路徑環境、回歸和變造紀錄、可離線讀 ZIP 或乾淨解壓根目錄的科學核對器。由原機另實作，逐表驗應有格、原臂回歸、各層合計、區間及 Holm3、機會與費用守恆、鎖定及判決。故意刪臂、改分母、換門檻、挪供體、改毛失、偽造通過或多放檔均應拒收。無法以公開彙總還原的逐件、反序及來源抽樣，原機先獨立重算，公開列驗收摘要與可核界限。

禁止上傳私有 NPZ、原檔、真值、逐檔代碼或雜湊、座標、分數陣列、影像、權重、原始偵測器和路徑。沿用前輪匿名合併及小格抑制，不得藉交叉相減還原個體。公開檔案逐一人工審閱。封裝器檢查白名單、部分欄位、守恆與 SHA，無法辨認所有私密文字或證明研究成立。

## 三、Z27 交付

在計畫目錄執行。STAGING 為只含上述 27 檔的新目錄，DIST 全新，TRUSTED 指向已審核且摘要固定的本機 verify_public.py。不要執行下載包中的未知程式。

```bash
set -eu
python3 -B pack27.py "$STAGING" --out "$DIST"
zipfile="$DIST/night27_results_v1.zip"
python3 -B pack27.py "$zipfile"
python3 -B "$TRUSTED" "$zipfile"
clean=$(mktemp -d)
unzip -q "$zipfile" -d "$clean"
(cd "$clean/night27_results_v1" && sha256sum -c SHA256SUMS)
python3 -B "$TRUSTED" "$clean/night27_results_v1"
```

原機完成後另建 Pre-release，建議標籤 s12-vit-night27-加原機提交短碼，上傳 **night27_results_v1.zip** 和 **night27_results_v1.zip.sha256**。下載兩檔至另一新目錄，對原機留存摘要與外部 SHA、CRC、內部 SHA 逐一比對，再以相同核對器重做 ZIP 及乾淨目錄雙驗。回覆 PR #128 附提交、兩個下載連結、完整 SHA-256、完成／停線分母、四項判決、P27 三個答案、A／B／R 分數及下界、D 交換與毛失、第一個失敗條件及回下載收據。即使無一臂過線也要交付，不覆蓋前一輪。
