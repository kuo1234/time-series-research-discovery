# 回傳資料、實作與驗收核對

[審查結論](README.md) · [補查規格](../protocol.json) · [上傳清單](../RETURN.md) · [核對程式](verify.py)

## 證據範圍

受審的是 [PR #123 留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7939914567) 於 2026-12-22 14:25:18 UTC 更新的 CPU v1 段落，以及 [s12-m2-n0-cpu-v1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1) 的 [ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-m2-n0-cpu-v1/m2_n0_cpu_v1.zip) 和[外部校驗檔](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-m2-n0-cpu-v1/m2_n0_cpu_v1.zip.sha256)。release 指向[計畫 160ce69c](https://github.com/kuo1234/time-series-research-discovery/commit/160ce69cc8974f44d693905e8699e7a142f9a519)，實際原機程式收在 ZIP 的 `code/`。

|項目|核對結果|
|---|---|
|壓縮包|10,232,416 bytes，49 個檔案。外部摘要、GitHub 資產、留言與 ZIP 相符。`SHA256SUMS` 覆蓋其餘 48 個檔案|
|ZIP SHA-256|`35b5600118e16d45c065edee7ad1db31c488f40b22e8bac0fb86a2488c2fae7d`|
|實作摘要|`046e0045e9f78ff18f6f0fa51c20ad18968ba8876c38ab627daec335ce198185`。依程式路徑排序，串接各檔 SHA-256 十六進位字串再取 SHA-256|
|規格與階段|`protocol.json` 與計畫逐位元組相同。`freeze.json`、`pred_seal.json`、評分和事件 token、彙總程式版本相符。預測封存時間早於重播與事件計分|
|資料|350 個匿名鍵、335 個原始訊號群。標籤雜湊有 242 種，雜湊相同不代表同一條原始訊號。依既有重疊旗標切 U279，沒有重新挑檔|
|跨輪歷史表|正式 AF／新 B0 以檔名接回 key。T01 的 N0／舊 B0 取 NONE、F、Bi，T02 取 CAP240。各 700、2,100、700 格與 CPU 回傳相符|
|歷史 N0|前一輪 U 的 350 檔 × F、Bi × 三個 α，共 2,100 筆 H、mask、峰及輸入、檔案雜湊吻合。兩範圍 276 列 N0 的來源與總計警報欄位相符。舊 `segments_sha256` 含峰，新 `bounds_sha` 只含邊界，兩欄不可直接當成同一雜湊|
|矩陣與事件|5,600 個排名格、39,200 個警報格。Bi 未合併逐件表共 32,616 列，對應 16,308 件事件的固定與同點數版本，U279 取其中 16,202 件|
|判定|58 列帶區間的主判數值與原表相符，1,276 個刪一差按完整來源重新核算相符。另 4 列 FN／全漏檔數為直接觀察值。未發現需撤回原機主要判定的錯誤|

**外審做法。** 只讀公開資料，核對雜湊、原機程式、歷史表、加總、配對方向、分母、來源刪除與事件交集關係。沒有執行 ZIP 內程式，沒有重跑模型、原始訊號評分、平移實驗或 bootstrap。CI 端點取自原機，核對了抽樣程式和摘要間的一致性，未獨立生成抽樣分布。公開包依計畫沒有逐點真值、完整區間座標和 NPZ，外部無法從頭驗證每個原始峰的位置。雜湊一致支持封存版本的一致性，無法獨立證明實際執行環境與每個時間戳。

## 實作追查

1. **曲線與索引。** `base.py` 使用原機 T01 `H__N0__none` 與 Eva `AF`。兩代 B0 分開。清理後以零起算半開區間表示，原機 `replay.py` 檢查原始輸入、保留列索引、長度、標籤與評分窗 w。`u_aggregate.measure` 與舊輪同摘要，會用 `nf.count` 及轉閉區間的作者評分器交叉檢查。固定主比較 `tail_diff` 為零。此項驗證沿用的區間口徑，無法排除更早期模型本身的對齊問題。
2. **排名。** TSB-AD 版本 `2d7471eb05d94061bdb5ffbbc38741201124e9e9`。VUS-PR 重播逐檔 min-max，常數歸零，`generate_curve(...,'opt',250)`，與警報門檻分開。N0 和 M2 的 NONE 各 350 筆都附歷史與重播值，最大絕對差 3.33×10⁻¹⁶。5,600 格含歷史快取和跨度相同的複用值，不能寫成 5,600 格全部從原訊號重算。`cache=M/T01` 也可同時有重播值，辨認重播比較應看 `historical,replay,abs_diff`。
3. **警報。** `mean(H) + ndtri(1−α) × std(H,ddof=0)`，嚴格大於，原始曲線同高取較早者。未合併、合併及 K 分欄。檢查每一格的 `inside+outside=points`、`covered+FN=events`、`TP=covered+repeated`、一對一計數及每段交集數。K 的逐檔點數與 N0 一致，N0 的 K 與固定 0.1 遮罩、邊界、峰摘要也一致。用逐檔加總核對 `risk.csv`，再由每來源、每 α 的計數重建作者與一對一 F1、平手順序與宏平均。
4. **逐事件。** 以匿名事件序號與相交的警報 ID 重建二分圖，核對兩法各段交集數及一對一 TP。對短事件子圖以增廣路徑核對 K*。核對 C、P、共同覆蓋、四格轉移及失因。換峰表中的 gain、loss 是相對該組固定區間原本使用的峰，與 M2 對 N0 的逐件得失方向不同。`distance.csv` 只以共同覆蓋事件計距離，`shift.csv` 的位移均值只供診斷。
5. **配對統計。** `paired.py` 每次產生 G 個來源抽樣，成對共用權重，來源內保留全部檔案。檔案等權與事件率使用抽中後的實際分母。`aggregate.py` 先在各來源彙總計數再選 α。`finish.py` 在 `segments/10k` 轉換左右臂率，其餘主表的左右率為 0–1，差值採 pp。對照 `decision.csv` 的主張、兩側均值、配對差、區間、有效抽數及刪一極值，並按原規則判斷方向。
6. **版本限制。** 首次彙總因 `receipts.csv` 缺 `rule` 失敗，`errors.csv` 記錄修正前後程式摘要。現行程式依 α＝K 識別同點數，其他列為固定門檻。獨立核對 5,600 個 K 格及 33,600 個固定格一一對上，未見遺失或重複。舊版失敗程式只留摘要。封存分階段進行，`extra.py`、`finish.py` 等有最終摘要，並無全套評估程式開始前的同一份外部封存。判定按已曝光資料的補查解讀。

## 容易誤讀的狀態

- `checks.json` 的 `min_valid=0`、`zero_draw_rows=782` 和 `undefined_drop_rows=56` 針對 `left_method=M2,right_method=N0` 的比較集合，包含診斷。782 指至少一次重抽沒有分母的列數。56 列刪一無定義全屬 `normal_trigger`，本批無純正常檔。VUS、Bi 的 F1 主列、固定誤報兩率及短合計 C/N、P/N 均有完整 10,000 抽。單點、部分密集分層與相鄰對另看 `n_valid`，不能套用總表的抽數。
- `decision.csv` 的 `SHORT_PEAK` 回答短合計 P/N 是否高於零差。`decision.json` 的 `short_peak` 另要求單點與 2–60 點觀察值都保留，因此整體為 false。`short_cover=true` 與 `short_preserved=false` 也可同時成立。
- `no_observed_miss_cost=true` 的範圍是固定 0.1 的 FN 和全漏檔總數，無法保證每個來源、每件事件均未退步。`overall_alarm=false` 應保留。
- 表中 `source=ALL` 的 F1 是來源等權，不能用 ALL 的 TP／FP／FN 直接重建。`peak_swap.author_F1` 是合計計數下的檢核值，不能代替來源等權 F1-max。`drop_one.csv` 單一移除來源與有放回整群重抽回答不同問題。

## 重現公開表格核對

使用 Python 3 標準函式庫，在本目錄執行。預設只檢查，不寫任何結果。選用 `--export` 會把四份證據表寫到指定目錄。另有歷史封存的讀者可依[原機工作單](../RUN.md)提供已解開的 M、V、T02 和前輪公開 U 目錄。這次審查有執行跨輪核對。

```bash
python3 -B verify.py /path/to/m2_n0_cpu_v1.zip
python3 -B verify.py /path/to/m2_n0_cpu_v1.zip --export /tmp/m2_cpu_evidence \
  --history "$M" "$V" "$T02" "$U_PUBLIC"
```

|審查附件|說明|
|---|---|
|[paired.csv](evidence/paired.csv)|58 列主比較，左右臂與配對區間、刪一、有效抽數、判定及觀察值保護。原機其他對照、交互作用與次要讀出在 `direct_pairs.csv`|
|[sources.csv](evidence/sources.csv)|每來源的 Bi 作者、一對一 F1-max 與作者所選 α。後半部數量差取固定 0.1，M2 減 N0|
|[short.csv](evidence/short.csv)|短合計、單點及 2–60 點兩種預算的非空分層。`M2_unique_*` 為新增時 N0 的失因，`N0_unique_*` 為失去時 M2 的失因|
|[single.csv](evidence/single.csv)|任一方法有峰命中的單點，固定與同點數逐件列出。U279 篩 `overlap=0`。最後一欄是每個相交 M2 段碰到的全部真事件數，空白表示無交集。匿名序號只代表檔內順序|
