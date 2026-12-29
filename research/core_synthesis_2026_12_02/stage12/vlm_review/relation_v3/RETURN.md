# REL3 驗收與回傳

## 唯一主比較

D 的 Bi α=.1 全部預登記檔，以 **FULL 四圖嚴格政策相對同一 H18 純 ViT stay 的每檔相異新增短件數差**為主。先在來源內平均所有代表檔，再對來源等權。沒有候選、未送、拒答和回退均在分母。不得以相對無追加、只計改選檔或挑最好的消融代替。若 D 缺件，此主比較 NOT_RUN。

- 真值採每檔極大連續段，精確須點在段內。每檔用固定事件 ID 分單點、2–60、≥61。先扣 keep 的全檔命中，再對兩臂逐件算毛得、毛失、淨差。第一件和另一件依本框 P0 分類，跨框已中歸重複。另以同框多對多交集、長件逐框邊、覆蓋點、密集雙中、同長件雙峰誤拆、持續段邊緣單點分表。
- 分別對 keep 及等額 stay 查安全，保留每個原框及原 P0、D0、PEAK 和 CTX 的座標與帳單。即使舊 keep 完全不動，仍可能因換掉 stay 而丟事件。K=正常＋重複＋相異新事件，因此同額兩臂的相異新事件差應等於正常與重複差之和取負。另列單點與 2–60 各自差，不能把此等式只套在短件。比較每檔出過正常追加的比例與零題檔。正式警報空框、正常警報點、原作者 F1 與 VUS-PR 必須保持一致，定位成本下降不能聲稱正式誤報下降。
- 成對來源整群重抽。依匿名來源固定順序，PCG64(4218430)，有放回抽同數來源 10,000 次，同次權重綁定所有臂，線性百分位雙側 95% CI。單來源區間 NA。列來源勝平負、事件總數、檔均、逐一去來源、去最大正貢獻、去密集來源。歷史另列去 YAHOO。合成以同一母波綁定全部處置、重抽家族內母波後家族等權，圖與票不算獨立樣本。
- G、S 按 [GPU](GPU.md) 的事前判準。D 要提下一批確認，至少五個有名額來源，三個有單點機會，重驗 S 的多峰機會量。Bi 主差下界>0、逐一去來源差均正、單點增加、2–60 不減、正常差上界<0、重複不增。相對 stay 和 keep 所有既有短件、長件、逐框長件邊與密集全中零毛失。CAP240 同向保護、單點與短件不退、正常及重複不增。缺方向或樣本量不足限 LIMITED，不外推。FULL 若不勝同候選廉價規則，或遮橋後效果不降，不能歸因於上下文。D 仍是開發結果。
- 任一長件或逐框邊毛失 STOP_GUARD，未達效益 FAIL，全部回退 NO_ACTION。錯配、偷看、漏登或預算不等 INVALID，執行收據缺件 INCOMPLETE，未啟動 NOT_RUN。任何陽性結果都不能沿用舊 REL2 的驗收名義。

## 原機驗證與公開交付

補測清單包含檔案及方向交換、座標偏一、框末端、標記與時間反轉兩次、重複收據或 JSON 鍵、錯 P0、越界、K 被暗改、空題、四圖有一票反向、全拒、超時、曝光來源重用及換掉同數不同長件。把真值移離盲算資料夾後，候選摘要、渲染與決策必須重現。另用單獨驗收入口比對原分與原定位。

回傳 `vlm_rel3_results_v1.zip` 及 `vlm_rel3_results_v1.zip.sha256`，同名單一根目錄。內含逐檔 `SHA256SUMS` 排除自身。上傳至獨立 Pre-release 後於 PR #129 留 commit、連結、雜湊、通過及停止項。若只有部分完成請分版，未做列原因。

|檔案|必要內容|
|---|---|
|README.md、manifest.json、protocol.md、deviations.md、decision.md、code/、tests.txt|父版本、環境、模型、提示、封存 UTC 與摘要、程式、接線、測例、實際命令、缺件、回退和結論|
|history.csv、h18_summary.json、intersections.csv、h18_funnel.csv、h18_ceiling.csv|歷史重播分母與上下界、共同盲摘要、八格、可選兩點與純 ViT 剩餘空間、各保護層可行性及見證檢查數|
|outer.csv、rank_ceiling.csv|原額度、交換量、可見／可點增益、上限、原生收據、對照及未跑原因|
|synthetic.csv、hard.csv、invariance.csv、confusion.csv|母波配對、處置、間隔、角色、關係、實體選擇、四票一致、拒答分母、誤拆與目標交換。可附不含真實資料的合成測例|
|opportunity.csv、natural.csv、transfer.csv、safety.csv|S 與 D 隔離收據，所有預登記檔、名額、送題、改選、全類別毛增失、逐框安全、正常與重複、原分遮罩回歸|
|cluster.csv、paired.csv、cost.csv|匿名來源彙總 n、各臂總數及差，重抽參數。逐處置實付位置、邏輯視圖、不同 payload、實請求、失敗、重送、命中快取、tokens、GPU 秒、牆鐘、每淨新增一件成本，淨增≤0 時成本 NA|
|verify_public.py、verify.log|離線核對完整性、CRC、欄位、分母、支付守恆、處置次數、來源統計與主判定。明列原機私有部分無法由公開表核驗|

只公開去識別彙總和非敏感程式。真實影像、序列、分數、座標、逐題清單、原始答卷、私有題號映射、事件、路徑及權重留原機。任何缺件表仍寫狀態，不填虛構零分。

### 原機打包範例

原機先產生只含可公開成員的全新結果目錄和無網路依賴的驗收器，檢查完成後在父目錄執行。封存用 ZIP，請勿覆蓋前批資產。

```bash
set -euo pipefail
dir=vlm_rel3_results_v1
test -d "$dir"
test ! -e "$dir.zip"
test ! -e "$dir.zip.sha256"
test -z "$(find "$dir" -type l -print -quit)"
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
