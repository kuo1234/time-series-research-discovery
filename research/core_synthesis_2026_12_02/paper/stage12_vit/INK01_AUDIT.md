# 審查 #6　INK01 獨立複核

[固定稿 58a20cd0](https://github.com/kuo1234/time-series-research-discovery/blob/58a20cd0fae11016f246f74fb407388c5ef97775/research/core_synthesis_2026_12_02/paper/stage12_vit/MANUSCRIPT.md) · [E6f](EVIDENCE.md) · [隨稿表](tables/ink01_ablation.csv) · [長事件保護](tables/long_protection.csv)

**意見。** 保留表 IV 及原判定。現有資料支持在固定選峰、合法位置與回退規則下，直接讀取筆畫量足以重現該次卷積解碼所命中的事件。採納位置仍可不同，合成長事件保護仍未通過。上游的凍結視覺編碼器、排序及選峰未受此對照檢驗。

## 核對層級

|步驟|本次實際核對|界線|
|---|---|---|
|封存與版本|[發行包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-ink01-c06b28c7)及其 SHA-256 與 E6f 一致。ZIP 內 15 個檔案逐一比對 [c06b28c7 目錄](https://github.com/kuo1234/time-series-research-discovery/tree/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01)對應的 Git 物件。`ablation.csv` 與隨稿表位元組相同。|公開 `replay/` 是整理後的適配版。原機執行程式摘要見 `execution.json`，不能將適配版檔案摘要代入原機收據。|
|稿件與原批|[稿件核對程式](check_ink01.py)通過 70 列、16 列共用紀錄、表 IV 與長事件保護數字核對。另用固定版 `verify.py` 從 `aggregate.json` 檢查七個面板、兩種選峰、得失、分組加總與 `margins.json`，核對 VP2 的 24 列。|兩支程式覆蓋的表不同。原批 `counts.csv` 多含 OLD、REST 對應的分組。OVER 由差額取得。這些核對確認公開數字一致，沒有重新辨認私有標記。|
|原機證據|檢查封存順序、命中集合差定義與差異欄位。U350、CHECK2、SHIFT2 共 2,270 檔，重繪 426,001 張視窗及 602 個私有欄位核對均依原機收據。|本次未重繪、未執行卷積、未重新對齊私有事件。命中集合與座標結論以封存聚合和公開演算法相符為前提。|

## 為什麼集合相同，座標仍不同？

[候選選取](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/replay/predict.py#L29-L49)保留主峰、每個種子和合法範圍。若候選負載全相同則留在原位，否則先取最大負載，再依離種子較近、時間較早的順序決定。[計分邏輯](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/replay/score.py#L23-L71)把同一檔中落入正標記連通段的峰轉為事件識別碼，去掉正常點代碼並去重。

對每一種選峰分開判讀。令 Hᵢ 為第 i 檔的命中事件集合。`event_set_diff_vs_dual` 加總每檔 |Hᵢ(讀出) △ Hᵢ(DUAL)|。每一項都是非負整數，總和為零才可推知逐檔集合相同。僅有總命中數相同仍可能換了一批事件。此推論不要求不同選峰方法互相命中相同事件。

`position_diff_vs_dual` 按相同槽位逐一比較座標。主峰與單一合法位置的槽無法移動，差異率的分母用 `movable`。不同槽可以指到同一事件內的不同時間點，也可能只是重複峰和正常峰互換。即使單點事件被兩法命中，也未必由同一槽負責。

|面板|種子|可移動槽|PIX 與 DUAL 座標不同|GAUSS 與 DUAL 座標不同|兩種比較各自的命中集合差|
|---|---|---:|---:|---:|---:|
|U350|DONLY|3,649|165|277|0|
|U350|L4|3,647|68|122|0|
|CHECK2|DONLY|3,317|7|15|0|
|CHECK2|L4|3,316|6|10|0|
|SHIFT2|DONLY|2,081|9|12|0|
|SHIFT2|L4|2,081|2|5|0|

在 U350 兩種種子下，GAUSS 均比 DUAL 多一個正常峰、少一個重複峰，總名額守恆。`margins.json` 的 U350/DONLY 像素前二負載差中位數為 0.234，PIX 與 DUAL 座標不同子集為 1.25 × 10⁻⁷。這與近乎平手時容易換點相容，無法單獨證明所有差異均由浮點精度造成。固定高斯卷積另解自己的解碼矩陣，且僅有一組隨機權重。

## 長事件保護

得失都以相同面板、相同種子的 RAW 為基準。PIX、GAUSS、DUAL 的命中集合相同，因此下表三者共用。DONLY 對應表 IV 的 A → C，L4 對應 B → D。不能在兩種種子間相加漏失事件數。

|面板|種子|原位長事件命中|新增|失去|讀出後命中|原有命中全部保留|
|---|---|---:|---:|---:|---:|---|
|CHECK2|DONLY|531|3|4|530|否|
|CHECK2|L4|530|4|4|530|否|
|SHIFT2|DONLY|266|0|2|264|否|
|SHIFT2|L4|265|0|2|263|否|

CHECK2 的 L4 最能說明為何要看逐件得失。前後同為 530 件，仍有 4 件原本命中而後來漏失。三種讀出共用相同的限制，替換末端筆畫讀出沒有挽回這批損失。無法從聚合推斷漏失是受限於種子、合法範圍、平手或事件邊界。

## 重驗與最小缺件

在論文目錄執行 `python3 -I check_ink01.py`。完整的公開核對另按 [E6f](EVIDENCE.md) 取得指定版本與 ZIP、同名 `.zip.sha256`。在固定提交的 `stage12/autofocus_v1/ink01/` 執行以下指令，無須載入模型。

```bash
python3 -I verify.py --zip /path/to/ink01_results.zip --parent ../vit_parallel2/stats/counts.csv
```

若只核實論文當前敘述，公開資料足以做上述一致性檢查。若要讓第三方重新計算私有層級的差異，最小匿名欄位如下。

- **集合與長事件得失**　互斥面板、檔鍵、種子策略、讀出、檔內事件鍵、長度類別及 RAW／讀出命中旗標。需有零事件或零命中檔的完整清單與唯一鍵檢查。
- **座標差異**　同檔的母框鍵、槽鍵、主峰旗標、可移動旗標、各讀出的同檔位置代碼與命中事件鍵或正常旗標。只核相同位置可用檔內一致的不可逆代碼。若要查越界或平手，再補相對種子的合法上下界、相對位移、前二負載差與回退原因。
- **標記正確性**　以上可檢查已匯出的對應關係。要從頭驗證座標是否真落在標記事件，仍需原機以保留列索引和事件邊界核對，對外提供按檔的比對筆數及不一致數即可。
