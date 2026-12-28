# REL4 自主提案｜原機接線與回傳

## 接線次序

1. 解壓後進入 `rel4_proposal_followup/`。原型以相鄰的 `../relation_v4_position_review/controls.py` 為固定依賴，核對 SHA-256 後用隔離名稱載入，不使用父環境的同名模組。原機須另外接入已封存的預測與標記載入器、圖面、processor、模型、本機排程及公開驗收。計畫包無權重、原始時序、答卷或 GPU 結果。
2. 先跑下面三項。只讀舊 ZIP 時將同名 `.zip.sha256` 放在旁邊。沿用原機 Python＋NumPy，舊求解環境另需原 SciPy。保留斷言。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -IB test_pilot.py -v
python3 -IB ../relation_v4_position_review/test_controls.py -v
python3 -IB audit.py /private/rel4_position_next_cpu_v1.zip
```

3. E0a／b 在舊標記私有程序執行。模型路線先登錄 H／D 可用條件，不能取得時記 `NOT_RUN` 與具體缺件，勿用歷史上限代替模型效果。H 只用本地既有資料執行新題型，D 必須沿未見資料隔離條件。兩者擇一。不要混入 #128 的新結果。
4. H 由信任端使用以下介面。`roster` 為 `{匿名鍵字串: "Sxx"}`，沿用原 Full822 匿名鍵及來源對應。`starts` 是五個起點的整數列表，依檔索引。`receipts` 為經外層驗證的 (qid,finish_reason,text) 紀錄。排程表不得包含在傳給模型的對話中。`marker` 只用於 CAL 的左起原時間局部格號，反向圖畫在 60−marker。不得把標記值放入提示。

```python
from pilot import plan_h, replay, ctl
jobs = plan_h(roster)  # (qid, task, key, window, reverse, marker)
# Trusted host verifies every receipt and all hashes before replay.
r = replay(jobs, receipts, starts)
ranked = [r["find", key, w]["common"] for w in range(5)]
selected, attempts, state = ctl.shadow(starts[key], original, ranked, p0, length, ink, far_only=True)
```

5. 另做 D 時，以原 D 的樣本與 CAL 以外的呈現控制為準，用 `pilot.combine` 和 `ctl.shadow`，不要呼叫只供 H 的 `plan_h`。對手七臂保留原始提案順序及同額限制。驗收前先存盲結果、程式、順序與所有原始答卷摘要。失敗、無效、none、uncertain、單向、方向衝突、配額不足、無合法捐點、接縫回退與兩向同點分開。
6. 獨立評分端對 H33 的 M 作機會對照。`blocks` 按匿名鍵排序，每檔五項，含零回答、零目標。第 w 項為 `([提案格號], {該窗 M 格號})`，均用還原後的原始時間局部 0–60。嚴禁用全檔座標或只留模型觸發的窗。先逐格查收據，確認 M 的事件 ID 只出現一次、共 84 件。空目標窗仍參與置換。以 0 代表沒有交集，不把無效當正確拒答。

```python
from nulls import distribution, within_file
windows = [w for block in blocks for w in block]
actual, expected, tail, pmf = distribution(windows, "uniform")
shift_actual, shift_expected, shift_tail, shift_pmf = distribution(windows, "shift")
swap_actual, swap_expected, swap_tail = within_file(blocks)
assert actual == shift_actual == swap_actual
```

## 原機負測試

- 摘要錯、錯模型或模板、方向互換、題目鍵重複、缺檔、同答卷重用兩次、開標早於盲封應拒收。技術失敗有獨立收據，錯誤率不可因回退消失。逐圖檢查 processor 後的座標，不用渲染前畫布代替。確保 CAL 圖、提示及三角形從未混入 FIND。
- 驗全部 61 種位置正反映射、單向近一格、雙向次序不同、固定中心 30、同一峰左右各報一次、兩個獨立事件，及零額、全拒、窄接縫、跨窗與長件保護。CAL 任一向多答第二點不得算正確。重複鍵 JSON、NaN、浮點格號、布林、越界、截斷保留為失敗樣本。
- 交叉核對每檔固定 25、窗別原額、間距、實際換入、零交換、每件長邊、完整密集群、D0 聯集。E0 保留 MILP 狀態、上界、可行見證、獨立 DP 或枚舉抽查，禁止逾時當無解。再以小型整數格子逐一枚舉同 k 與循環位移檢定，驗無目標、無答與常答中心時不會通過。
- 既有機制測例只驗程式，不替代實圖推論。確保盲端無法讀取真值、既有事件分組、M、私有見證、原檔名與來源。舊資料曝光和這次先封答再開標兩個事實都要寫清楚。

## 回傳物

CPU 單獨回傳 `rel4_bridge_cpu_v1.zip`，模型另交 `rel4_autonomous_history_v1.zip` 或 `rel4_autonomous_pilot_v1.zip`。兩個包都附外部 `.zip.sha256`。若模型未跑，只交 CPU 包，內附 eligibility 及 H／D 各自狀態，不生成空模型包。

|檔案|必要欄位或內容|
|---|---|
|兩包共同 `README.md`、`protocol.md`、`commands.md`、`manifest.json`、`decision.md`、`code/`、`tests.txt`|本機實作 commit、父包、環境與模型指紋、封存公告、UTC、程序順序、偏差、變更內容、逐項判定|
|`eligibility.csv`、`fixed.csv`、`cost.csv`|資料使用範圍、重複與曝光、檔數、來源、未執行理由、J14／M2 舊分與原定位驗等、CPU／GPU／磁碟、實際請求、tokens、重試與失敗|
|CPU `bridge.csv`、`constraints.csv`、`witness_checks.csv`|逐池 S／Z／F／M、M 必選與同時可選、禁用後損失、單換／雙換、有無 61 點檢查、目標值、最優界、無解及逾時|
|模型 `sample.csv`、`views.csv`、`calibration.csv`、`responses_summary.csv`|H33／B39 或 D 分母、抽樣率、視圖數與實收格距、雙向格式、座標精度、拒答、零動作及技術原因|
|模型 `consensus.csv`、`supply.csv`、`opportunity.csv`、`null.csv`|兩向、首選／次選、間距和類別、共同／獨有、U 外、近失、M 及 Fₛ、每臂及同 k 對照，機會分布、上尾和有效分母|
|模型 `adoption.csv`、`guard.csv`、`dense.csv`、`empty.csv`|提出至實付逐步件數、實換／拒換、逐檔失敗數、原單點與短長件毛得失、長件逐窗配對、重複、空窗與正常標點|
|`source.csv`、`stress.csv`、`paired.csv`|來源總和、拆 H33／B39、去最大、逐一去來源、輸入去重、檔數與事件數。H33 只三來源，主報逐來源及逐一刪除，不以大量窗當獨立樣本|
|`verify_public.py`、`verify.log`、`SHA256SUMS`|離線由匿名總量重建各臂分母、配對、支付、可行上限與判決。標出只能在原機驗的部分。清單涵蓋除自身外所有檔案|

對機會對照附匿名充分統計量。均勻對照按 (k,m,窗數) 分組。位移對照按 61 次位移中命中 0／1／2 次的頻數向量分組。不公開私有窗座標。置換保留 10,000 個總分的次數直方圖、原始總分與種子，公開可驗上尾，重作置換仍需私有逐窗題目。公開包禁止原序列、圖片、標記、私有座標、可反識別資料、原答卷、服務資訊與權重。

**打包**　在乾淨父目錄使用單一同名根目錄，先產出並保存驗收紀錄。範例可將 name 改為上述模型包名。再拒絕越界與重名路徑，解壓後執行 `sha256sum -c SHA256SUMS` 及 `python3 -IB verify_public.py`。上傳獨立預發布後重新下載比對，PR #129 貼實作 commit、兩個連結、資料用途、實際模型請求、各面板命中與毛失、停止判定和缺件。

```bash
set -euo pipefail
name=rel4_bridge_cpu_v1
test ! -e "$name.zip"
test -z "$(find "$name" -type l -print -quit)"
(cd "$name" && find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z |
  xargs -0 sha256sum > SHA256SUMS && sha256sum -c SHA256SUMS)
zip -X -qr "$name.zip" "$name"
sha256sum "$name.zip" > "$name.zip.sha256"
sha256sum -c "$name.zip.sha256"
unzip -tq "$name.zip"
```
