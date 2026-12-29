# H v1.1 原機 CPU 補查｜只讀原卷，零新增請求

[複審](README.md) · [盲重播](replay.py) · [契約測試](test_replay.py) · [跨面板核對](gate.py) · [原規約](../rel4_proposal_followup/NEXT.md)

這是 **POSTHOC / EXPOSED** 的格式敏感度分析。保留 v1 原答卷、判決、封存及發布包。限現有 H33、B39、CAL，無新圖、無 GPU、無重問、無訓練、無新提示或候選。不要對 D 或正式輸出作任何改動。若原機缺原始收據或父帳，報缺件並停止依賴該資料的重播，不用重推替代。

## 1　可直接執行的部分

使用本 PR 完整目錄，從此目錄執行。`E0_ZIP`、`H_ZIP` 為原兩份 ZIP，`H_ROOT` 是解壓的 H 根目錄。`H_PRIVATE` 指原機 `vlm_autonomous/private`，含 freeze、queue、registry、answers、receipts 和 decisions。`POS`、`NEXT`、`REL3` 均沿原 `seal_h.py` 的三個父專案根目錄。`OUT` 指另一個尚不存在的私有目錄。僅需 Python 3.10+，不使用最佳化模式。`replay.py` 無模型端點，不載入標記或評分器。

```bash
python3 -IB audit.py "$E0_ZIP" "$H_ZIP"
python3 -IB gate.py "$H_ROOT"
python3 -IB test_replay.py -v
python3 -IB replay.py "$H_PRIVATE" "$POS" "$NEXT" "$REL3" "$OUT"
sha256sum "$OUT/blind.json"
```

1. `audit.py` 與 `gate.py` 前兩行是 v1 對照，預期技術未過且無聯合升級。`test_replay.py` 以合成契約資料製造 72 檔、960 份收據，測 61 格、正反交集、兩點反序、k=0/1/2、CAL、原提交摘要被改、漏卷、跨窗衝突、跨面板安全與所有關鍵門檻。測試顯示的 seal 是測例用，不能當真實重播摘要。雲端已驗以上三行。第四行的真實輸入只存於原機。
2. `replay.py` 固定原公告五個摘要，經原 freeze 追到 queue，核對每個 .attempt、.json、.raw、題號、時間、模型、回覆 ID 及整批 raw 摘要。先用原解碼重建 **960 個 invalid 和 72 個完全相同的決策檔摘要**。任何差異直接中止。
3. 唯一改動為 `unwrap`。只有 finish=stop、整串以三個反引號加小寫 json 及 LF 起始、以 LF 加三個反引號結束、恰兩處圍欄，且內部原封不動可經舊嚴格解碼時才剝一層。其餘交還原解析器。沒有提取任意大括號、補鍵、轉型、修正格號、刪除額外文字、修截斷或嘗試多種規則取高分。v1 格式表沒有檢查結尾 LF，無法預告多少能救回。
4. 原 `pilot.replay` 和 `controls.shadow` 產生 `OUT/decisions/*.json`，含七臂、同 k、模型、遠距與允許近移、交換與整檔退回。正反向映回同一座標，主臂僅取精確交集，保留正向次序。反向 j 對應 a+60−j。CAL 只讀格，不用來校正答案。`OUT/blind.json` 含程式摘要、舊摘要、分類計數及新決策索引，以上均為私有檔。
5. 在另一乾淨目錄重播一次並比對兩份 `blind.json`、所有決策摘要。原始目錄保持唯讀。先在 PR 留下規則、腳本、舊 raw、新 blind 與新計分程式 SHA-256 及時間，再交獨立評分程序。歷史真值已開過，重新封存只能防止再挑規則。

## 2　原機計分需接的部分

提供的盲端可直接產生決策。私有事件連接、求解與打包沿原專案實作，需另建 v1.1 入口，以下是介面和回歸要求。

- 載入原 `evaluate_h.py` 所用的原機依賴，原始收據從 `replay.ledgers(H_PRIVATE)` 重新驗證。將 `OUT/blind.json` 對上公告摘要，依其中 `decisions` 逐一驗檔。保留 `evaluate_h.exposure`、`bridge.restore`、`fixed` 和原抽樣。建立 `byfile` 時只給 `measure_views` 一份副本，解碼前做下列轉換，原 `records` 不得改寫。`replay` 必須是本次腳本，避免同名模組。

```python
reg, old_answers, records = replay.ledgers(H_PRIVATE)
for q, tag, k, j, rev, dot in reg["schedule"]:
    r = records[q]
    text = replay.unwrap(r["finish"], r["text"])
    byfile[k][tag, j, rev, dot] = dict(r, text=text)
```

- `measure_views` 須逐題核對新決策的方向、類別與座標。`adoption` 在 `z.update(joint)` 前，先做 `joint["rejected_products"] = joint.pop("rejected")`。逐臂測 proposed ≥ eligible ≥ selected ≥ paid、paid = proposed − rejected、首選與次選實付和、每窗額度、每檔 25、距離 ≥3、61 區間、接縫全退及零換檔。例外統計須含實際跨窗衝突及無可捐點，不得合併成拒答。
- 重用 `opportunities`、`chance`，H33 固定匿名鍵排序，兩種機會模型各 165 窗，檔內五窗置換 10,000 次，種子 4218436。原始 receipts 摘要用原字串，衍生決策和新評分輸出另存。使用 `aggregate.py` 的同等欄位輸出匿名來源統計，檔案全部寫入新位置。新增驗收器依照新清單驗證雜湊與各表加總。分開驗原文 960 個圍欄和新格式分布，不沿用原結果常數鎖死新的 `source.csv` 或 invalid 數。
- 保持既有 CSV 欄名及分母再跑 `python3 -IB gate.py "$NEW_PUBLIC_ROOT"`。它只補跨面板決策，仍要跑新版封包、真值、逐檔安全和重算驗收。任何不合格檔都留在原分母，禁止依結果撤回個別失敗交換。

## 3　分層判定與停止

|問題|固定條件|失敗如何查|
|---|---|---|
|可用格式及讀格|H33 雙向有效 ≥157／165，B39 ≥186／195，CAL 兩向各恰一個正解且同時正確 ≥114／120|任一不足維持 TECHNICAL。列外層不符、內文非法、拒答、單向、偏一／二格、邊界及多答。零分母記 NA。|
|找到稀缺位置|H33 主分母 84，至少 2 來源精確中 M。同 k 均勻不放回、同循環間距、同檔五窗置換三個含等號上尾各 ≤.05|記正反單向、交集、第一及第二順位、次選補救、±1／2 近失。有效卻無增量就停止此版。|
|有安全空間|U＋模型安全 S >467 且 S 最優時 max_M >0|並報 O、U、O＋V、U＋V、W、one_M、one_model。拆解提案、可行、選入、實付與捐點損失。|
|背景控制|182 個真空窗有共識的最多 18 窗，H33 的 160 個含新件窗比例嚴格更高|同報 B39 內部含新件窗、重複影像降權敏感度與七臂同 k。背景控制通過仍不代表正式誤報率降低。|
|實付增益與保護|遠距主臂 H33 相對 O=410 淨增 ≥10，三來源皆正、去最大仍正、嚴格勝七個預封對手。H33 及 B39 分別逐檔原事件、長邊、完整密集群、D0 聯集零毛失，正常和重複各不增|有提案無實付時停止採納。另報同交換窗隨機期望、同 k 及允許近移。B39 只驗成本與保舊。正常點嚴格下降才稱少付。|

`gate.py` 分列提案及受保護增益，兩者皆通過才記 `all_research_checks`。任何情況 `deployment=false`。若格式仍失敗，下一次新模型測試先在獨立虛構圖面做端到端服務格式測試，驗完整 API 回覆到座標，無需本輪重跑 GPU。

## 4　回傳

請打包 `rel4_autonomous_history_replay_v1_1.zip` 與外部同名 `.sha256`，在 PR #129 附上程式提交、下載連結、新舊摘要、零新推論及驗收判決。公開包只放去識別彙總。

- `README.md`、`protocol.md`、`decision.md`、`manifest.json`、`SHA256SUMS`、`commands.md`、`code/`、`verify_public.py`、`verify.log`、`tests.txt`。保留 pilot 與 controls 相對路徑，測缺件、摘要竄改、重複題號、兩點反序、保護失敗、接縫及跨面板反例。
- `format.csv`、`responses_summary.csv`、`calibration.csv`、`consensus.csv`、`sample.csv`、`views.csv`、`fixed.csv`、`cost.csv`。原版與新解碼分檔，960 次屬歷史推論，本次新增請求和 tokens 均為 0。
- `source.csv`、`supply.csv`、`empty.csv`、`opportunity.csv`、`solver.csv`、`null_input.csv`、`null.csv`、`adoption.csv`、`paid.csv`、`guard.csv`、`dense.csv`、`paired.csv`、`stress.csv`、`gate.csv`、`joint_gate.json`。另附匿名每窗 m × k、兩順位、真共識與僅單向命中的彙總表，不公開逐題位置。
- 私有 .raw、.attempt、原圖、原文、可還原題號、父序列、私有路徑、個別決策與真值留原機。公開摘要不得包含這些內容。
