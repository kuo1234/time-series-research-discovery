# NIGHT15 判定與回傳規格

## 不可交換的判定

|問題|主要通過條件|停止或降級|
|---|---|---|
|R 排名突破|同一條 R15 曲線 350/350 原生 NONE，未捨入檔均 ≥.700000，對 J14 的配對增益為正，AP、Standard-F1 均不退|只有探索臂過線、部分面板、快算、逐檔真值擇優一律不算|
|R 保長|同一曲線重切，Bi 及 CAP240 α=.1 相對各自 M2，舊長件覆蓋與精確峰毛失 0，事件均與點加權覆蓋不降，碎片不增。再查同點數|R_SAFE 只保證固定兩種讀出的長件相交，另報兩種回退帳、最大傷害與 AP。不得拼成 R15|
|B 第一窗|CROSS 對 PEAK，命中檔增加、查閱正常點下降、首框及窗內且框內命中不退、相異短件與精確單點不退、首窗舊長件毛失 0|只有額外查閱有利、靠框外、刪除棄權檔、失去原長件或沒有可交換首位，停止升級。未勝 SAME、RANDOM、MISPAIR 時分別撤回相位、檢索或配對主張|
|B 額外窗|十選五對 CTX 同五窗同 25 枚，含漏單點的窗數與精確新單點同升、相異事件不退、正常標點與空窗不增且至少一項下降，追加長件毛失 0|K=1、3 另列，新增預算不能替代 D0。十窗可達上限仍差則查候選來源|
|實際誤報|VETO 僅影子比較，較 M2 少正常點與空框，優於兩個同撤量控制，既有長短覆蓋與精確峰無毛失，兩種事件 F1 不退|撤到 D0 所在框須揭露。保留全部 D0 與母框才是本輪正式策略，撤框有利亦不能直接套用|
|全面改善|同一排名候選同時過 R 兩關，固定與同點的兩種平滑對 M2 均少正常點與空框，作者及一對一 F1 都升，點 F1 不退，短覆蓋和精確峰毛失 0，精確單點新增。再列同框同點代價|原警報保持不動、不同方法取最好欄、只少報警或喪失單點不能宣稱全面提升|
|G|按 [G1](PLAN.md) 每個族別分開判；排序與建議降級兩帳|缺陷不以換種子補救，原 P3 不重啟，僅核對已存實檔資料|
|可推廣性|主要增益的 23 來源整群配對 95% 下限 >0，來源等權、逐刪來源同向，另列刪最大兩正貢獻|未見面板尚無時只可稱開發結果。穩定突破 .70 尚需絕對區間下限過線及獨立未見確認|

### 核帳順序

1. 驗 396 個盲鍵正反序、30 份別名各欄相同，去重後 U350 共 23 來源、18,160,361 點、16,308 件。另列 CLEAN16，告警率計真正常點，無異常之檔不補排名零分。保留原始總體及共同可用子集的分母。不得以重播、正反序、兩個極性或重複序列增加樣本數。
2. 核 M2 原生 .677520021、LOCAL .691787414、J14 .694849626。對原機未捨入值誤差 ≤1e−9。M2 Bi α=.1 有 1,902 框、942 命中、1,908,840 警報點、1,488,905 正常點，單點覆蓋 1,312、短 1,907、長 1,101。D0 5,551 中心及原小窗逐一對齊，精確單點 72、短 449、長 619。僅驗總數不夠。
3. 評分端採同一曲線逐檔 minmax 一次，常數為零，使用歷史官方 w 與釘選的 `get_metrics`。獨立核 `generate_curve(y,z,w,'opt',250)[-1]`。原生 13×350，快算、重用、重算、失敗分欄。每臂交完整套件及最差檔，AP 與官方 AUC-PR 核對；N0 只作重現，缺原始 ViT4TS 同協議結果明記 unavailable。
4. 固定警報取正反向各半 adjust=True 的 EWM，span=max(1,⌊T/100⌋)，CAP240 再限 240。母體標準差，嚴格大於 mean+Φ⁻¹(1−α)std，α=.1、.01、.001。作者 F1 以同來源全部相交邊作 TP、空框 FP、未覆事件 FN，算 2TP/(2TP+FP+FN) 再來源等權。另報最大一對一、檔均及微平均點 F1。真值逐來源挑三門檻最高者僅另表回顧。警報峰用平滑後框內最大，PEAK 閱讀錨點用原分。
5. 同點數採各檔同讀出 M2 α=.1 的點數，穩定 top-B，同分取早。同框同點依 1、.5、.25、.125、.0625、0 由各臂讀出向 M2 回退取首個同框數者。與 R_SAFE 原曲線的回退分列。按真值區間 ID 算新增及失去，單點只計原位置，±1、同欄、61 點碰到均另列。長件量完整包含、覆蓋下降件數、最大缺口、最佳 IoU、首尾誤差和碎片。
6. PEAK 整框 306/350，首個 61 點窗 296/350，錨點 254，正常點 9,138。首位原錯換對與原對換錯之差須還原新命中。無框檔保留在服務分母，另報實送額。B2 先逐檔對原 CTX 五窗與標記，K=1/3/5 的總標記 1,750/5,250/8,750，精確新單點 52/168/268。跨窗同一事件只算一次。所有臂還原原警報及 D0 摘要，另交 B3 改動明細。
7. seed 15、來源整群有放回 10,000 次，相同抽次保留各方法配對。重算檔均分母、來源宏平均及各率分母。報勝負平、最差十檔、各來源貢獻與逐刪、U279、其餘 71、去先導 320。額外多臂檢定先定族、作 Holm 校正。合成按種子整組，不拆極性。新增確認集需在看過結果前另封，來源與領域分層、跨檔去重，含正常、低盛行率、背景漂移。資料不足列 NOT_RUN。

## 公開 ZIP 最少內容

建空白公開資料夾 `night15_results_v1/`，與 WORK 分離。現有公開彙總可重用相同格式。每張表含面板、方法、對照、預算或政策、分母與狀態。未執行的表格保留欄名及未跑原因，勿製造實驗值。

|檔名|必備內容|
|---|---|
|README.md、decision.md、status.csv、manifest.json、environment.txt、tests.log|各關 PASS／FAIL／PARTIAL／NOT_RUN、結論限制、版本、原機修改、凍結及開標時間、輸入與收據 SHA、工具鏈與種子|
|preflight.csv、cost.csv、freeze_public.json|基準核對、別名與缺件、各線摘要、視圖與唯一前向、比對、耗時、記憶體、警報點、查閱點聯集及額度|
|ranking.csv、official_metrics.csv、routing.csv、oracle.csv、turnover.csv|原生與完整套件、g 分箱及交互、真值上限、回退率、固定 B 和長段內外得失|
|alarm.csv、f1_source.csv、events_paired.csv、long_tail.csv、clean.csv|門檻與兩種配平、相異事件及峰、邊界、最壞損失、拒答與無異常分母|
|priority.csv、availability.csv、reference.csv、priority_upper.csv、veto.csv|全體與可換位、棄權、換對換錯、兩側相位、錯配、成本、可達上限、撤框對照與 D0 影響|
|outside.csv、capacity.csv、dense.csv|額外 1/3/5 窗、原十窗上限、單點原位、標點去重、密集全中及正常代價|
|source_ci.csv、leave_out.csv、tail.csv、subgroups.csv|來源配對及絕對區間、分組與敏感度、集中度。匿名群號即可|
|gpu_controls.csv、gpu_cost.csv、gpu_decision.md|保留組逐族分母、可見、兩段重現、錯位、棄權、降級與失敗分析，分開工程與保留組|
|code/、verify_public.py、SHA256SUMS|實際版本及新增程式、標準庫獨立驗證器、全檔內容摘要。核所有條目、計數守恆、加權還原、停止線和未跑原因|

**留在原機**。不要直接壓縮 WORK。原始序列、標記、官方 w、視圖、權重、特徵、逐點分數、身份或時間位置、參考與目標索引、完整 book、原始 JSONL、密鑰、含私有路徑的日誌都不公開。上傳前人工去識別化。封包程式只核檔名、清單、摘要和執行驗證器，無法自動判斷內容敏感性。

## 封包與上傳

原型 [verify_public.py](verify_public.py) 只核檔案清單、雜湊、狀態格式。status.csv 最少有 test、status、reason 三欄，test 至少含 R15、R_SAFE、B1、B2、B3、G1、G2，未 PASS 要填原因。原機先補齊跨表算術、分母及各關判定，完成並審查 `verify_public.py`。manifest.json 的 `public_files` 必須是相對路徑排序清單，含 code、驗證器與所有表格，不含 manifest 本身及自動產生的 SHA256SUMS。用 ASCII 檔名，不用連結、隱藏檔或二進位檔。從公開資料夾的上一層操作，RELEASE_TAG 為原機實作 commit 對應的新 tag，LAB_COMMIT 為已推到研究分支的完整 SHA。

```bash
set -euo pipefail
python3 -IB "$PLAN/pack15.py" night15_results_v1 --reviewed
sha256sum -c night15_results_v1.zip.sha256
unzip -t night15_results_v1.zip
REPO=kuo1234/time-series-research-discovery
gh release create "${RELEASE_TAG:?new prerelease tag}" night15_results_v1.zip night15_results_v1.zip.sha256 \
  -R "$REPO" --target "${LAB_COMMIT:?implementation commit}" --prerelease \
  --title "Stage 12 · NIGHT15" --notes-file night15_results_v1/decision.md
mkdir downloaded
gh release download "$RELEASE_TAG" -R "$REPO" --dir downloaded
cmp night15_results_v1.zip downloaded/night15_results_v1.zip
cmp night15_results_v1.zip.sha256 downloaded/night15_results_v1.zip.sha256
cd downloaded
sha256sum -c night15_results_v1.zip.sha256
unzip -q night15_results_v1.zip
cd night15_results_v1
python3 -IB verify_public.py
```

最後在 PR #128 留下預測凍結與實作 commit、Pre-release 連結、ZIP SHA-256、完整／缺件數、R15 與 R_SAFE 各自 VUS-PR 和舊長件得失、CROSS 對 PEAK 及反證、兩種讀出的實際誤報、B2 額度、P3 未重啟與 G 判定、公開核驗結果。
