# REL7 原機交付規格

[工單](PLAN.md) · [排程檢查](gate7.py) · [回傳打包](pack_return.py)

## 一　請原機實作的接口

1. **私有重建器。** 用 REL6 的輸入、V 原提名帳、盲決策、求解及真值隔離程式。對齊時間軸、母框、原五窗優先序、O、P0、D0、兩圖、V、原 d/r、舊交換與答卷收據。盲程序不讀帶真值的表。候選無法對齊，停止該線，列缺件及對不上數。無須交出私有檔。
2. **影像和推論器。** 實作 T0-E／T1-E／ERASE、B7／C7／Z7 及條件 REAL-E 的底圖、標記與盲排程，產出 processor 後的像素對帳。主線只用 gate7.PROMPT 與 SCHEMA。保留每個預排鍵到實送、回覆、解析及拒絕原因的一對一關係。封存失敗、截斷、重用、重送、快取及批次，禁止默默省略或以答覆選重送。
3. **盲決策接線。** 送題前按 gate7.views(Edit) 生成四鍵，每張圖核來自同一裁切和唯一正確的實體位置。gate7.decide 接收 legal.File、依原 V 次序的 slots[a] 清單、z21[a] 與 z15[a] 各 61 個有限原生數、receipts[(a,零起算槽次)][(p 或 d,forward 或 reverse)]。值為 Reply(text,finish,ok)。未收到的已排請求用 Reply("", "error", False)，缺鍵、重鍵、錯圖、角色錯位或結構例外整檔回 O，記技術失敗並停止驗收。原型只檢幾何和答法，不能代替與父帳逐列核對、模型送題或真值端。原 V 的排序及換出需由原機按封存實作驗明。
4. **隔離驗收。** 依 PLAN 的 CAP7、D7 和整檔保護做獨立求解與逐份核驗。T1 封卷後才傳入 synthetic7.check_arms(visible,erased)，兩份都用 60 個相同排序鍵，各含 00、10、01、11，值為同一四鍵收據格式。另用獨立實作驗收所有結果，包括交換後的集合差、總成本、配對統計、陰性對照和停線。不得將此模組給真題盲程序做決策。
5. **匿名匯出器及核對器。** 只匯出下一節列的彙總。打包工具只驗外形及完整性，內容仍需人工查敏感資料及第二套程式查判定。公開核對器只需標準庫，離線從展開後的包內執行 `python3 -IB verify_public.py ../../vlm_rel7_review_v1.zip`。至少拒收漏表、重複列、分母不符、數字錯置、忽略損失、錯誤門檻、開標次序錯誤、越過停線或把 NOT_RUN 寫成實得 0。

## 二　資源與封存

全做最多 9,312 個新請求，生成上限 893,952 tokens，另計輸入。獨立 T0-E、B7、C7、Z7 共 3,360 次。T1-E 及擦線另 1,920 次。主線真題另 4,032 次。若容量不過，仍能以至多 5,280 次完成合成。先做同機資源預估，缺額在 F0 時整臂註明，不以半份面板宣稱完成。記錄 logical、sent、planned、skipped、reuse、fail、retry、實際輸入輸出、牆鐘、並發、延遲分位、快取、裝置觀測及 CPU 核時。不得把並發延遲直接相加當獨占 GPU 時間。

留在原機的資料含以下各項。

- 源碼快照、依賴鎖、模型服務與啟動設定、原圖與處理後張量、原始標記、事件表、每項 O、P0、D0、原 V 候選、所有送題與回覆、匿名鍵對應、盲決策和每個拒絕原因。
- 每檔全部可行解或可重建證書、同解見證、未決、個別可達、事件集合差、去來源或等量控制、重抽與置換設定、獨立驗證結果及提交前後內容摘要。修正需另封差異，禁止覆寫 F0、F1。

## 三　只公開以下 28 個檔案，再由工具加 SHA256SUMS

資料夾只放 UTF-8 平面檔。每張 CSV 都要有 version、panel、arm、scope、units、missing、status 及下列專用欄位。組合鍵必須唯一，必要時加 stratum、role、direction、state 或 contrast。未送、無機會、缺件與不適用寫明 NOT_RUN、INSUFFICIENT、WAIT_INPUT 或 NA 和 reason。用分母和 NA 表示未測，保留未送列。

|檔案|至少回傳的內容|
|---|---|
|README.md、commands.md、decision.md|版本、分母、主次線、執行與驗證命令、門檻、結論、限制、修正與下一步|
|manifest.json、locks.json|line 為 rel7，deployment 為 false，privacy_reviewed 人工確認後才填 true。父版、實作與表摘要、版本、曝光性，F0、候選、CAP、T0/T1、真題、F1、獨立重播與開標時間、公告、摘要或未執行原因|
|environment.txt、tests.txt、verify_public.py|模型與服務、渲染與 grammar、機器差異、合成反例、幾何與獨立核驗、匿名公開檢查程式|
|join.csv、flow.csv、reasons.csv|H33／B39／X48、父帳交集／缺件、零槽、提名、支持、兩端通過、採用、首因與重疊原因、拒答／無效／結構失敗|
|capacity.csv、joint.csv、opportunity.csv|每池逐層上限、最少動作、個別聯集、同解三來源、去一來源、正常／重複、見證數、gap、未決、可挑戰與實換長邊、原完整與受影響密集群、機會不足|
|overlap.csv、movement.csv、donor.csv|位置／事件／安全交換交集與獨有、來源漏斗、兩槽阻擋、因 d 否決保住與錯失的件數、是否補位、換入換出分類、短段口徑差|
|paid.csv、guard.csv、source.csv|O 與各臂全部實付、單點精確及 ±1／2、2–60 及 ≥61、毛得毛失、原長邊、D0、群、正常與兩類重複、逐檔增減數、不安全、來源增量及去一來源|
|controls.csv、matched.csv、stats.csv|同窗及同檔同換量、同推論數、置換、可替代比例、配對轉移、CI、p、Holm、方法與重抽單位，分清退化對照|
|pairs.csv、symbols.csv、synthetic.csv|E7 四態、有效與分歧、16 答全對、擦線、B7 同底圖交叉、C7 物理位置與字碼、Z7 五格與尺度、像素完整性、主門檻與停線|
|jobs.csv、cost.csv|預算和實送對帳、每臂成本、反事實估算另列、全程牆鐘及資源|

禁止公開原始時序、圖、逐題問答、逐檔鍵、路徑、檔名、座標、真值、模型權重或私有程式。小群只回匿名合計，不能復原個案。

## 四　交付步驟

在本計畫資料夾執行，替換本機目錄。公開暫存區只放上述 28 檔，輸出區須在外部。產物不覆寫。

```bash
python3 -B -m unittest -v
python3 -B gate7.py
python3 -B pack_return.py rel7 /path/to/anonymous /path/to/new-output
cd /path/to/new-output
sha256sum -c vlm_rel7_review_v1.zip.sha256
python3 -m zipfile -e vlm_rel7_review_v1.zip verify
cd verify/vlm_rel7_review_v1
sha256sum -c SHA256SUMS
python3 -IB verify_public.py ../../vlm_rel7_review_v1.zip
```

請將 **vlm_rel7_review_v1.zip 與 vlm_rel7_review_v1.zip.sha256** 一起上傳至 Pre-release，於 PR #129 回報連結、父版、實作摘要、各關 PASS／STOP／UNKNOWN、實際請求數與費用。若已開真題，另列 H33 各來源、正常點、毛失、X48 長件及密集分母與同檔同量對照。若停線，同樣上傳完整已跑部分與未送原因。
