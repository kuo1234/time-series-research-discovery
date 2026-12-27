# NIGHT15｜固定查閱預算下的首窗選擇與排名

[事前規約](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8123152428) · [封存公告](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8123600791) · [盲測設定](https://github.com/kuo1234/time-series-research-discovery/blob/02dfc4921e01f3bfc30167b87ee84aae5c7e877f/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night15/BLIND.md) · [原機重播](REPLAY.md)

**維持 J14 排名基準。** R15 原生 VUS-PR 為 .681546，低於 J14 的 .694850。R_SAFE 為 .682207；兩種固定警報的舊長件都仍有交集，代價是 250／350 檔完全退回 M2。

保留 **M2-P0 母框、首窗及 L4 + LOCK2 的 5,551 個 D0 中心與全部定位窗**。每檔先看一個 61 點窗，原峰高排序命中 296／350 檔，跨欄重現排序命中 292／350 檔。額外共窗採用 CTX 原候選順序，允許相近單點共用一窗。

[判定摘要](decision.md) · [逐關狀態](status.csv) · [排名及上限](RANK.md) · [警報](alarm/alarm_decision.md) · [查閱與撤框](review/b_review.md) · [成本](cost.csv)

## 核驗公開結果

解壓前先核外部 `night15_results_v1.zip.sha256`，解壓到空目錄。在 `night15_results_v1` 內以 Python 3.11 以上執行 `python3 -IB verify_public.py`。只需標準庫，保留 assertions。驗證器核對全檔清單與摘要、來源加權、固定預算、跨表計數及 20 項判定。Git 目錄可執行同一指令檢查彙總；完整 `SHA256SUMS` 只在 ZIP 內。

ZIP 將 54 張 CSV 放在根目錄，Git 分在本目錄及 `alarm/`、`review/`、`gpu/`。合成報告在 ZIP 為 `gpu_decision.md`，在 Git 為 `gpu/gpu_decision.md`。`manifest.json` 記錄 Git 對應位置與加入清單前的實作 commit；發版標籤另指向含清單的 commit。原型文件保留原始相對連結，查閱其他輪次的文件請使用 Git。

## 怎麼讀這份結果

- **R 原分排名**：對同一檔的每個位置排序。以 J14 為主要對照；.700000 門檻只驗 350 檔未捨入的官方 VUS-PR 平均。Standard-F1 使用同一套件；固定警報另驗點 F1、作者定義及一對一事件 F1。
- **R 重切警報**：以 M2 同模式為對照。比較兩種平滑、三個固定門檻及逐檔配平。R_SAFE 使用兩種讀出共用的一個回退權重。它的長件保護結果獨立列報，詳見[事件流失](MECHANISM.md)。
- **B 查閱**：只改查看次序，固定框與錨點。額外查閱另收費，影子撤框另算。詳見[跨欄及同額反證](RETRIEVAL.md)。
- **G 合成**：固定視覺查詢測試，正反序為重播，兩個極性成對。既有 P3 的合成否決失敗後，維持停止真實換圖與新增前向。

## 資料範圍與時間

全部推論使用凍結的 OpenCLIP ViT-B-16-plus-240 視覺證據，逐檔處理，沒有訓練、強化學習、跨檔配額或原始數值偵測器。VP2 的舊 W60 欄向量來自 350 個實檔共 302,821 張視圖。CLEAN16 缺原版欄向量，維持原序；這 16 檔只驗警報及回退，不能推論跨欄可降低正常誤報。

|2026-12-27 UTC|完成事項|
|---|---|
|14:59:24–15:00:26|R 凍結、396 份預測及逆序比對|
|15:11:02|合成保留組預鎖，摘要見 `gpu/gpu_lock.md`|
|15:11:50–15:16:40|B 與補件凍結及逆序，核補件重建主帳一致|
|15:17:03|寫入[公開摘要](freeze_public.json)|
|15:17:53|PR #128 公告，封存 commit `02dfc492`|
|15:18:07|獨立開標，核 30 份別名，保留 U350 與 CLEAN16|
|16:41:28–16:41:54|原生隊列結束、輸出 13 × 350 筆排名彙總|

U350 合計 23 來源、18,160,361 點、16,308 件。檔案與來源曾在先前研究曝光。重抽與開標前封存只能約束這一輪的比較，仍缺獨立未見、低盛行率與背景漂移確認。

`status.csv` 的 PASS／FAIL 指該項研究判定。其他表的 OK 或 PASS 可僅表示計算及核對完成。`cost.csv` 的 PARTIAL 是第一次中斷的匯出；其 7 個完整檔已逐一核對，正式匯出涵蓋全部 350 檔。缺件與策略停止用 NOT_RUN 列明。`gpu_cost.csv` 記錄實際編碼及逐組去重的視圖數；`b_cost.csv` 計實際欄比對數；`priority.csv` 與 `outside.csv` 各自列查閱聯集和正常點。不同試驗共用視圖與警報，不宜直接相加。
