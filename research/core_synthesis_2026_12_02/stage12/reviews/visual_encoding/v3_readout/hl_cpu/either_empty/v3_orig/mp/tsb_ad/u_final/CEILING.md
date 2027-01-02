# CPU 補查　固定 N2 段，每段只能交一個位置

[工作單](RUN.md) · [進入條件](README.md) · [原機核對程式](ceiling.py) · [原機測例](test_ceiling.py) · [打包](RETURN.md)

**先執行 freeze，封存所有預測。官方 350／279 主表完成後才執行 score。** 兩步皆在原機。程式只用 Python 標準函式庫。它讀已產出的候選與事件，核對選峰空間 C。偵測器 D、權重、候選是否確由原分數產生、71 個重疊 key 的身分與最終資格，需由原機按工作單另核。

## 1　不看真值先建候選

取 N2、26011、Bi、α＝0.1 的全部最大連通半開段 `[a,b)`。警報按起點遞增，從 0 編號。每段取以下每一路的未平滑段內最高點，平手取時間最早者。不得將 N7 自己圈出的區間或 FULL 拆分後的峰移植進來。

|鍵|原機來源|
|---|---|
|N2|N2 未平滑 p，等於 d，核對封存的原峰|
|U|`nf.U(pts)`，即全條分別 Z 後的 L、G、D000 相加。與 U 測試集名稱分開|
|L、G、D000|`pts["local_P"]`、`pts["overview_P"]`、`pts["D000"]`，各自獨立取峰|
|p7|僅在事前登記、有全套未平滑 p7 時加入|
|vote|由程式對以上各路同座標投票。平手且原峰在最高票中就留原峰，其餘選最早。投票前不去重，送 VLM 前按座標去重|

每個方法均在所有段上獨立取一峰。`vote` 不需寫入輸入。下列函式交給原機的寫檔器使用，呼叫前確認每路 shape、有限性與版本。每個 key 一行 UTF-8 JSON，依官方清單排序，僅含 `key,T,alarms`，沒有警報也交 `[]`。不帶檔名、來源、重疊旗標、真值或分數。

~~~python
def candidate_record(key, pts, alarms, learned, nf, p7=None):
    d, p = learned["N2"]
    loc = dict(N2=p, U=nf.U(pts), L=pts["local_P"],
               G=pts["overview_P"], D000=pts["D000"])
    if p7 is not None:
        loc["p7"] = p7
    out = []
    for a, b, original in alarms["N2", "Bi"][0.1][1]:
        peaks = {name: int(nf.peak(x, a, b)) for name, x in loc.items()}
        if peaks["N2"] != original:
            raise ValueError("original peak mismatch")
        out.append([int(a), int(b), peaks])
    return dict(key=key, T=len(d), alarms=out)
~~~

資料格式範例只供說明，實際交 350 行。

~~~json
{"key":"u0001","T":1000,"alarms":[[40,54,{"N2":43,"U":49,"L":49,"G":43,"D000":52}]]}
~~~

**選取預算。** 預設沒有額度限制，全體至少兩個不同候選的段都可送。若事前指定最多 K 段，僅在 U350 做一次全域抽取，依 `SHA256(ASCII("key|alarm_id|26011"))` 的十六進位值升序取前 K，平手依 key 和整數段號。U279 只能沿用入選段，不能補名額。未入選與只有一點可選者的合法集合只有 N2 原峰。不能以「是否真的碰到異常」決定哪些段送審。預算只是假設未來允許呼叫的段數，這輪不產生呼叫。

~~~bash
PRIVATE="$U_WORK/private"
test ! -e "$PRIVATE/selection.json"
test ! -e "$PRIVATE/selection.sha256"
opts=()
# 若原機事前已登記完整 p7 才取消下一行註解
# opts+=(--p7)
# 若有已封存的整數段數上限，設定 CALL_CAP 後啟用。0 也有意義
if [[ -n "${CALL_CAP:-}" ]]; then opts+=(--limit "$CALL_CAP"); fi
CUDA_VISIBLE_DEVICES='' "$PY" -B "$PLAN/ceiling.py" freeze \
    "$PRIVATE/predictions.jsonl" "$PRIVATE/selection.json" "${opts[@]}" \
    > "$PRIVATE/selection.sha256"
test -s "$PRIVATE/selection.sha256"
~~~

將 `selection.sha256` 中的摘要寫入有時間戳的總封存收據，與預測、程式、名冊和重疊清單的摘要一起鎖定。若要在另一台主機計分，以該收據為準，不要在開標後重新產生摘要取代舊值。私有 `selection.json` 含全套座標和入選段，日後 VLM 只能使用這一份。核對 `sources,cap,eligible,selected` 與原登記。

## 2　接回真值並核對

評分端從相同 dropna 的標記重建連續真事件。`truth.jsonl` 同樣一檔一行、350 行、同序，`events` 是遞增最大半開段。`overlap` 用整數 0 或 1，`dataset` 沿用官方大小寫。無事件交 `[]`。下列為假設格式。

~~~json
{"key":"u0001","T":1000,"dataset":"NAB","overlap":0,"events":[[49,50],[100,107]]}
~~~

~~~bash
LOCK_SHA=$(cat "$PRIVATE/selection.sha256")
CUDA_VISIBLE_DEVICES='' "$PY" -B "$PLAN/ceiling.py" score \
    "$PRIVATE/selection.json" "$LOCK_SHA" "$PRIVATE/truth.jsonl" "$U_WORK/room"
~~~

程式拒收重複欄、順序或鍵缺漏、長度不合、空段、相鄰未合併段、峰越界、未封存的 p7 或被改動的選取。輸出目錄需尚未存在。錯誤請保存日誌，在新目錄用原設定重試。不可手改座標消除錯誤。

## 3　上限怎麼讀

每條序列、每個寬度集合，左邊放所有固定警報，右邊放所有該類真事件。每段只能連到一件，每件也只能用一次。求最大配對數，再跨檔合計。兩邊各自依時間排序且互斥，合法邊不會交叉，按警報順序取最早尚可用事件即可。候選限制只刪邊。原機測例另以窮舉一段選一點交叉核對。

|欄位|計算方式|解讀|
|---|---|---|
|N、C|真事件總數、至少一段相交的相異事件數|`N − C` 完全漏掉，換峰無法救|
|K_any|所有相交段與事件均連邊|`C − K_any` 為同段多件等容量限制|
|K_pool|任一已登記候選落在事件內才連邊，暫不限制呼叫預算|`K_any − K_pool` 表示缺合適候選|
|K_cand|只有封存可選集合內的點落入事件才連邊|`K_pool − K_cand` 是預算限制的損失。它是 C 門檻實際使用的上限|
|P_方法|對每個純 ViT 對照計實際精確標中的不同事件數，不需配對挑答案|`new_方法` 和 `lost_方法` 分別為對 N2 原峰的逐件新增和失去|
|P_best|先按同一選峰器合計整個範圍，再取最大，平手列全|禁止逐檔、逐群或分寬先各選最高再相加|
|gap、needed|`K_cand − P_best` 與 `ceil(2N/100)`|有分母且 gap ≥ needed 才通過。有限額時別的純 ViT 對照仍處理所有段，負 gap 合理|

**小例子。** 一個警報內同時有一件單點與一件 5 點異常，候選剛好各中一件。兩種寬度單算都能中 1 件，合併短事件卻最多中 1 件。若原峰已標中其中一件，另一件不能直接算成 VLM 的額外收益。另一種情況是同一長事件被兩段警報標中，事件數仍只加 1。

## 4　輸出、邊界檢查與可行性警告

- `ceiling.csv` 按 `scope,dataset,width` 列出全部上限和固定方法。`dataset=ALL` 是範圍總計。`one,two60,long,short,all` 分別為 1、2–60、>60、1–60、所有正長度。送審段數是同一批警報在不同列重複展示，不能跨寬度累加。
- `short_room.csv` 只有兩列，取各範圍 ALL 的 **short**。這兩列的 `room` 才是 C 的判斷。其餘分組分寬結果供定位問題。`N=0` 留空百分點、標 `INSUFFICIENT`。N2 固定段的 `C,P_N2,N` 必須與主表逐寬一致，且 `P_N2 ≤ K_cand ≤ K_pool ≤ K_any ≤ C ≤ N`、所有純 ViT 方法 `P ≤ K_pool`。
- **另外標出能否保住長事件。** `K_long_guard_bound = min(K_cand_short, K_cand_all − P_N2_long)`。將所有寬度在同一張圖最多能標中的件數，扣除至少要留給原有長事件的件數，得到短事件的另一個必要上限。若它連下一輪實際採用要求（350 至少 +2 個百分點、279 嚴格正增益）都達不到，標記 `LONG_CONFLICT`，明寫即使選得完美也無法滿足長事件保護與短事件增益，建議不花模型費用。此診斷不回寫原 D、C，不把上限當模型實績。上限夠大也不證明分寬、兩範圍和刪一來源能同時成立。
- [測例](test_ceiling.py)在原機執行，涵蓋首尾、單點、空集合、一段多件、同件多峰、無候選、預算與同一子集、平票、2 個百分點邊界及錯誤輸入。正式評分再核實 key 與重疊清單對應、輸入摘要、所有段與原 N2 的一致性。程式只核對群數與重疊計數，無法從匿名檔自行證明名冊身分。
