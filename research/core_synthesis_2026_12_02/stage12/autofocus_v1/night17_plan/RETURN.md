# NIGHT17 驗收、統計與回傳

## 1　先檢查完整性

- 原機在私有環境核對固定清單、真值雜湊、評估窗、曲線與 D0 摘要。870 個不同檔，24 臂完整，舊 17 臂的 170 組排名、原 1,900 組警報與 120 組查閱依 NIGHT16 格式重建。整數、舊遮罩、座標與曲線需完全一致，浮點彙總絕對差 ≤1e−10，原生交叉檢查 ≤1e−9。無快取抽驗另列各指標最大誤差及失敗數。
- Full822 = U350 + New472，New472 = New248 + YAHOO，New248 = Stock + UCR + WSD，All870 = Full822 + Tuning48。檔均按檔數加權，計數直接相加，F1 先重建來源分子與分母，不能對子面板 F1 直接加權。每列至少含版本、面板、方法、基準、模式、策略、n、missing、status。缺件與失敗列寫原因，不能填 0 當作失敗指標值。
- 每個 K 的付費枚數 = 5 × 實際窗數 = 正常標點 + 相異新增 + 全域重複。每個事件型態的差額 = 毛得 − 毛失。長件相交、原分峰、平滑峰、D0、框外精確與可見事件分開。K1、3、5 是三次各自的預算，不能相加。按檔驗證後再彙總。
- 主線缺鍵、錯位、看標籤、開標早於封存、篡改舊曲線、支付不等或保證被打破，該線標 INVALID，保留反例類型，先排程式問題。研究目標未達標但證據完整則標 FAIL。無收據 NOT_RUN，單一來源 CI 寫 INSUFFICIENT。GPU 支線缺件不妨礙 CPU 報表，仍列未驗事項。

## 2　統計與去來源壓力

沿用 `stats16.paired` 的來源整群重抽，種子 16、10,000 次、有放回抽來源、同次兩臂共用權重。檔均差抽到哪個來源，就連同其所有檔差值總和與檔數一起加總再相除。作者與一對一宏 F1 先在來源內合併計數，算每來源差後等權重抽。作者 F1 = 2 × 相交邊數 ÷ (2 × 相交邊數 + 空框 + 漏件)，另用一對一 TP／FP／FN 與逐點 TP／正常點／FN。零真陽依舊評分器處理。正常點同時報總量、正常點率、每檔差。單點同時報總數、每檔差及有目標檔的召回。

回傳 `cluster.csv`，以匿名來源彙總即可，無需逐檔公開。四欄為 `comparison,group,n,total`，同一比較內按原 `np.unique(source)` 順序從 0 起編連續整數，避免重抽亂序。三個主比較的名稱固定如下。

|comparison|Full822 的 total|每來源 n|總單位|
|---|---|---|---:|
|R17|該來源各檔 R17−J14 的 VUS-PR 差總和|檔數|822|
|A17|該來源 Bi 等點作者 F1 的 A17−M2|1|23|
|C17|該來源 K5 額外精確單點 C17−CTX 的檔差總和|檔數|822|

另附 Full822 與 U350 的絕對 VUS-PR、主臂對 SHIFT、R_FLOOR、R_TAPER、兩種平滑各政策宏 F1、正常點與新增／損失等統計，名稱含面板與比較。差值一律候選減基準。用 [stats17.py](stats17.py) 重建三主差及 Holm，另與私有逐檔版比對。雙側中心化重抽 p = (1 + 滿足 |重抽差−觀察差| ≥ |觀察差| 的次數) / 10001。來源很少時只描述，不推論普遍性。報 95% 百分位 CI、來源等權、逐一去來源、移除至多兩個最大正貢獻來源、最差十檔均差、勝平負。附程式的 trim 與去來源只針對「愈高愈好」的差，正常點等需另按方向計算。

## 3　事前決策表

以下是本輪建議的過關標準，與前輪封存結論分開。三項主比較均要求正差、95% 下界 >0 且 Holm3 <.05 才可稱來源重抽支持。主差之外的關卡只作保護與反證，報原值及區間，不能替補主差。先分模組，最後再決定是否有同一輸出通過全部條件。

|問題|必要觀察|未通過時|
|---|---|---|
|R17 值得繼續嗎|Full822 主差過關，R17 勝 R17_SHIFT、R_FLOOR，AP 與 Standard-F1 不低於 J14，去一、去二、New248 差不負，U350 不退|若只贏少數來源，仍是探索。看 extended 上限決定換視覺特徵或路由|
|分數達 .70 嗎|各面板用原值，另查絕對 CI 下界，結果逐面板寫|U350 或 All870 過線不能代替 Full822|
|A17 降誤報且保長嗎|固定 .1 與等點、Bi 與 CAP240 四格，對 M2 正常點與空框各不增，每種平滑至少一格正常點嚴格下降。四格舊長件相交、兩種長峰毛失皆零|任一保護承諾失敗即 INVALID。若相交保住但覆蓋下降，要報件數，不能稱完整保長|
|F1 與短件是否全面提升|四格作者宏 F1 均正差，配對 CI 下界均正，Bi 等點主差過關，一對一及逐點宏 F1 不降。單點、2–60 的相交及兩種峰各不退，逐舊件毛失另列|只改善固定門檻不能稱同額改善。任何舊件毛失都不可稱全保留|
|C17 能安全交接嗎|K5 主差過關，勝錯移，原單點、2–60、長件均零毛失，正常標點、重複不增，密集群全中不退，D0 完整不動|若只保長、短件有換手，列代價。若 keep_all 機會低，下一輪才擴窗池|
|是否能取代原作|真實同協議 ViT4TS 收據及配對對照齊全|否則只對 M2、J14 下結論|

## 4　回傳最小清單

一律為去識別彙總表。程式與環境足以重播，敏感對照表留原機。每一項若尚未完成，請仍在 `status.csv` 列出工作名、分母、缺口與原因。

|檔案|至少要有的內容|
|---|---|
|`decision.md`、`deviations.md`、`status.csv`|三主差、停止點、升級判斷、失敗例類型、原作與未見限制、未跑項目|
|`freeze_public.json`、`versions.json`、`preflight.csv`、`cost.csv`|封存與公告時間、清單／程式／預測的總摘要、環境、計分版本、各面板筆數、新算／重用／相異曲線、時間與記憶體|
|`ranking.csv`、`paired.csv`、`cluster.csv`、`cluster_check.json`、`sensitivity.csv`|24 臂十面板含三原生指標、配對與絕對 CI、Holm、來源與事件分布、跨尺度、負尾及去來源|
|`rank_change.csv`、`oracle.csv`、`oracle_check.csv`|鎖定、有效尺度、移位、錯移、舊新庫 × 五級可行數、各臂被選次數、逐檔包含檢查、上限及距盲選差|
|`alarm.csv`、`f1_source.csv`、`guard.csv`、`peak_cross.csv`、`turnover.csv`|所有讀出、來源三組 F1 計數、誤報、等框混回、四格三項證明、原峰與平滑峰交叉、長段覆蓋減少與逐類得失|
|`outside.csv`、`dense.csv`、`swap.csv`、`capacity.csv`|同窗可見／精確、額度收支、D0 聯集、舊件流失、四級一換一機會與門檻漏斗、十窗 MILP 狀態和界限|
|`ties.csv`、`gpu_controls.csv`、`gpu_cost.csv`、`gpu_decision.md`|696 案回歸、新種子、背景消融、同窗／重選、強制／拒答、雙點間距、負例、原有長件分母與得失、前向成本|
|`audit.json`、`uncached.csv`、`tests.txt`、`code/`、`verify_public.py`|正反序、432 筆無快取抽驗摘要、負測試、原機實際執行程式與修改、可離線驗收程式及執行指令|

勿上傳真實資料、姓名路徑、逐檔鍵與對照、原始點分／標記、窗位置、事件 ID、模型或憑證。對外僅提供匿名統計、程式與總摘要。產生乾淨的 `night17_results_v1/`，檢視內容後在它的父目錄執行。`verify_public.py` 請由原機補上，離線檢查清單、同額、報表回歸、叢集統計及上限不等式。

```bash
set -euo pipefail
dir=night17_results_v1
test ! -e "$dir.zip"
test ! -e "$dir.zip.sha256"
test -z "$(find "$dir" -type l -print -quit)"
python3 -B "$dir/code/stats17.py" "$dir/cluster.csv" > "$dir/cluster_check.json"
(
  cd "$dir"
  find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
  python3 -IB verify_public.py
)
zip -X -q -r "$dir.zip" "$dir"
sha256sum "$dir.zip" > "$dir.zip.sha256"
sha256sum -c "$dir.zip.sha256"
tmp=$(mktemp -d)
unzip -q "$dir.zip" -d "$tmp"
(cd "$tmp/$dir" && sha256sum -c SHA256SUMS && python3 -IB verify_public.py)
```

完成後請原機發行獨立 Pre-release，將結果 ZIP、外部 SHA-256、實作 commit、開標前公告、三主差與未完成項目貼回 PR #128。不要覆蓋 NIGHT16、ALL870 或本次計畫包。
