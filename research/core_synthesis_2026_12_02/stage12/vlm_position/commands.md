# 離線驗收與私有重播

公開驗收需 Python 3.12.3、NumPy 1.26.4。從完整解壓目錄執行：

```bash
sha256sum -c SHA256SUMS
python3 -IB verify_public.py ../rel4_position_cpu_v1.zip
```

若沒有外部 ZIP 可省略其路徑。驗收器不連網，核對全部成員、版本、時間先後、零請求，從 `source.csv` 和 `attribution_source.csv` 重建其餘統計表並逐位元比對。`manifest.json` 記父版本、盲端、計分、查核、事後拆解及資料摘要；時間為 UTC Unix 秒。`timings.csv` 為主要步驟各自計時，未含排隊、測試、傳輸及封裝，不可相加當作整輪牆鐘。

## 表格讀法

- `index`：索引雙向往返、末窗和可延伸至全檔的窗組數。`blocked` 只看窗外 O 不動時受到影響的位置；`selectable` 允許其他窗合法配合。`seams` 是接縫兩側可能受限制的位置筆數。`fixed` 記固定收據之和，`author` 與 `vus` 除以檔數才是平均。
- `near`：V／L 流失的原精確單點。`nearest` 全檔最近、`within` 限同窗、`other` 強制查別窗；`paired` 同窗一對一、`changed` 只配換入點，`paired1/2` 另限距離。`missing` 以三組都漏的點對 O。`left1` 表示標點在真值左邊一格。`ties` 的 `positions` 統計原三圖、各中秩及混合分的窗內並列點；`forced` 逐件固定原位重解 V，分數單位為百萬分之一，`chain` 指相對 V 需改至少兩枚，`gap` 為最近相鄰真事件間正常點數。
- `supply`、`empty` 計盲提案，不等於實付標點。尾數 1／2 為前一或前兩點，V/L 是原混合分，`radius` 限原點左右兩格；`valid` 為可各自放入的點，`together` 為可同放的窗。`outside_single` 只算 U 外新單點。`empty/covered/fresh` 依序為全正常、只含已覆蓋件、含新件。`empty.csv` 內事件依窗計，不跨窗去重。
- `paid` 與 `guards` 對 O；事件依檔內連續標記分段，相鄰單點可共框。`single/short2/long` 分別長 1、2–60、61 以上。`new` 排除與母框或首窗相交的整件，`repeat` 為實付減正常及相異新件。`guards` 另涵蓋全部已付、合併 D0、逐窗長件配對和完整密集群。`O_`、`U_` 把當臂提案併入指定位置池；`whole_` 僅可整組；`guard_` 套 61 點保護，`random_` 逐窗同交換數的隨機對照。`window0` 至 `window4` 按時間排序。
- `capacity`：`O` 保原組，`OV` 聯保原組及 V。`free` 維持幾何與既得保護，`safe` 另要求同檔正常與重複點各不增，`strict` 另要求正常嚴降；`fallback` 將無解檔退回 O。`base/base_v` 限同列可行檔。`U_free1` 限每窗一枚 U 外點，`one_edit` 則限每窗合計換一枚。`outside/min,max,Z` 分別最大化 26S−Z、26S+Z、26Z+S；因每檔最多 25 點，嚴格等價於先後最佳化。分類先結算 U 內已中件，再依時間將 U 外各點分為新件、重複與正常。`remaining/remaining_files` 只用於 `gate` 指定的七列，其他列補零。`opportunity` 依表分別為可多中、實際多中或提案含 U 外精確單點的檔數。
- `witness_checks` 為主分析計數，含無解求解次數及零正常捷徑。`attribution` 為事後逐件強制入選，`U_possible` 等指各自可行，不能相加當成同時命中。`paired`、`stress` 只用 Full822，23 來源成對等機率重抽 10,000 次，共用種子，線性百分位區間。正負按原計數差，成本不反向。`concentrated` 移除 S17–S19，`largest/top3` 移除正貢獻最大的一／三來源。`gate` 用逐來源的真值上限差。

## 原機執行

完整重播另需 SciPy 1.16.3、NIGHT13–18 與 REL3、REL4 私有父封存。使用新的工作目錄，放本輪模組、規約、報告、驗收器及 `private/NEXT.md`。`REL4` 是父工作目錄，沿用其唯讀輸入搜尋環境和 `OPEN4`；`PYTHONPATH` 加入父目錄。`PY` 是原執行環境，`OFFLINE` 是可隔離載入 NumPy 的驗收環境。GPU 停用、各數值庫單執行緒，整段由 nice 19、閒置 I/O 啟動。

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export OUT=rel4_position_cpu_v1
mkdir -p private/{blind,bounds,score} "$OUT/code"
"$PY" -B test_position.py
export PIN=$("$PY" -B position.py freeze)
seq 0 1 | xargs -P2 -n1 bash -ec '"$PY" -B position.py predict "$PIN" "$1" 2' _
"$PY" -B position.py check "$PIN" 0 73
"$PY" -B position.py seal "$PIN" 0 1
# 核對並公告後，從標準輸入讀取該公告的原始 JSON
"$PY" -B join.py "$BLIND" < "$POST"
export POS_OPEN
"$PY" -B join.py
export REG
"$PY" -B test_bounds.py
seq 0 1 | xargs -P2 -n1 bash -ec '"$PY" -B bounds.py "$1" 2' _
"$PY" -B - <<'PY'
from join import ready, P, s
_,items=ready()
print(s.save(P/'bounds.json',{k:s.digest(P/'bounds'/(k+'.json')) for k in items}))
PY
"$PY" -B test_score.py
"$PY" -B score.py
"$PY" -B collect.py
"$PY" -B audit_position.py
"$PY" -B followup.py
cp verify_public.py "$OUT/"
"$OFFLINE" -IB "$OUT/verify_public.py" --export
"$PY" -B package.py "$COMMIT"
```

各階段變數填上一步印出的完整摘要，`BLIND` 是 `blind.json`，`POS_OPEN` 是 `open.json`，`REG` 是 `regression.json`。`collect.py` 之後固定本輪收據；新一輪要另存版本並使用新父摘要，不可覆蓋本輪時間及檔案。`package.py` 需各步 GNU time 的 `private/*.time`，檔名見模組。原執行初版匯出後另做歸因，最終版在獨立副本重建、逐位元核對初版各表。打包採單一根目錄，內部清單以相對路徑排序，排除 `SHA256SUMS` 自身；原機與回下載各重算一次。
