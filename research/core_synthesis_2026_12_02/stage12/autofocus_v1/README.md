# Stage 12｜ViT 審查入口

追蹤 #126 · VLM 需求 #127 · 歷史紀錄 #123。此為審查快照，不是可直接部署的完整環境。早期結果及封存另見歷史索引。最新判定與下一步看 Issue，不以最後一次檔案更新時間推斷。

[2026-12-24 全線複審與核對程式](review_20261224/README.md)　涵蓋公開封存至 M3-38、四輪判定重算及 M3-39 單次交換上限。

## NIGHT40 原機接手

[唯一工單](night40_plan/README.md) · [26 項平行派工](night40_plan/jobs.csv)

保留 RES_RX。沿用 N39 的 CLIP 特徵，分開驗證候選搜尋與情境判決、逐欄反事實交互和同額跨檔分配。真實 U350 共 221 席，每檔 0–2 席。由原機實作，已授權依問題追加研究。

## NIGHT37、39 已結案

[N37 原工單](night37_plan/README.md) · [29 項派工](night37_plan/jobs.csv) · [N37 結果](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8304302768) · [N39 自主研究](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8304671597) · [Dot 複審](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8305159825)

N37 的 B′ 主臂未通過反轉門檻。N39 的情境提示在同一批 221 席得 8 件，RES 選格得 15 件。兩輪均未擴到 R520，保留原主榜和警報。

## NIGHT35、36 已結案

[N35 原工單](night35_plan/README.md) · [21 項派工](night35_plan/jobs.csv) · [N35 結果](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8298965091) · [N36 原機自主研究](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8300131095)

N35 三項融合止於 U350。N36 的 TAIL、BRIDGE 進入 All870，均未通過跨來源驗收。兩輪維持原系統，新增圖片 0。

## NIGHT34 已結案

[本地工單](night34_plan/README.md) · [34 項派工](night34_plan/jobs.csv) · [歷史查重與方法](night34_plan/METHODS.md) · [分支放行與自主研究](night34_plan/RETURN.md) · [計畫 ZIP](night34_plan.zip) · [SHA-256](night34_plan.zip.sha256)

保留 RES_RX 和原警報，首批八線並行。固定 35 檔追查訊號損失，U350 分別驗 PULSE 同量提名、長短分離的額外提示，並清點進出條件下可比的狀態段。只為已通過的分支補其餘 520 檔，W90 另按每千張 CLIP 輸入的淨收益放行。[U350 正式結果](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8296782186) 未通過擴量，新增圖片 0。

## NIGHT33 已結案

[唯一工單](night33_plan/README.md) · [33 項派工](night33_plan/jobs.csv) · [歷史核對與長短共存](night33_plan/NEST.md) · [圖數及放行](night33_plan/RETURN.md) · [計畫 ZIP](night33_plan.zip) · [SHA-256](night33_plan.zip.sha256) · [NIGHT32 正式結果與更正](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8282554122)

[U350 正式結果](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8286734287) · [Dot 複審](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8287046258)。RES_RX .717791，MIX .159882，NEST .161727。所有擴量條件均未通過，未補其餘 520 檔。保留原工單供追溯。

## ViT 並行研究

- [第二批完整結果](vit_parallel2/README.md) · [詳細外審](vit_parallel2_review_20261225/README.md) · [封存核對程式](vit_parallel2_review_20261225/audit.py)。維持 M2-P0。W2_L4 的 U350 原生 VUS-PR 為 .682104，對 M2 的來源配對區間仍跨零。
- [INK01｜第二批 LOCK2 讀出對照](ink01/README.md) · [70 列彙總](ink01/ablation.csv)。固定上游後，三種筆畫讀出命中相同事件，但部分座標不同。原長事件保護判定不變。
- [第三批並行計畫](vit_parallel3_plan_20261225/README.md) · [工作表](vit_parallel3_plan_20261225/jobs.csv) · [驗收與回傳](vit_parallel3_plan_20261225/RETURN.md)。優先檢驗原生排名，另測有限移峰和全圖視覺方法。

**[第一批 REAL F1 修正附錄](vit_parallel1_f1_20261225/README.md)**：以此取代先行版的 REAL F1 區間及穩定性。保留原表，96 項已重算。

- [第一批先行包](vit_parallel1/README.md) · [外審、計數核對與 F1 重抽修正](vit_parallel1_review_20261225/README.md)。V6_FULL 停止，保留 M2-P0。[第一批原生排名終版](vit_parallel1_final_20261225/README.md) 已發布。
- [第二批計畫](vit_parallel2_plan_20261225/README.md) · [工作表](vit_parallel2_plan_20261225/jobs.csv) · [驗收與 ZIP](vit_parallel2_plan_20261225/RETURN.md)。主驗附加峰的有限精修，第四層、拒報及框外候選獨立測試。

### 第一批事前規格

[ViT 多峰定位、密集拆分、降低誤報與分數重排](parallel_plan_20261224/README.md) · [並行工作表](parallel_plan_20261224/jobs.csv) · [共同評分](parallel_plan_20261224/PROTOCOL.md) · [回傳 ZIP](parallel_plan_20261224/RETURN.md)

## 歷史追溯起點

1. [M3-34 預先規則](m3_34/PLAN.md) → [結果與事後上限](m3_34/README.md)。[選格](m3_34/code/cells.py) 與 [封存](m3_34/code/predict.py) 不讀標籤；[評分](m3_34/code/score.py) 和 [上限](m3_34/code/ceiling.py) 才能讀取真值。比對 [各面板](m3_34/panels.csv) 與 [名額上限](m3_34/bounds.csv)。
2. 比較「每檔相同框外格數」和「16 格全投框外」，分清獨立覆蓋與每格一名額。M3-34 對照草案而非後續 `cells6.py` 的逐格重播；核對長框取樣、尾端、可用參考與預算優先序，避免不同母體的格數直接相減。
3. [完整歷史摘要與封存連結](HISTORY.md) 包含 M2 → M3-34；歷史段落的「下一步」以當時為準。現行基準 M2-P0，未平滑 M2 U350 0.677520。數字都來自已曝光資料，非獨立確認。

## 追溯順序

|階段|要核的決策|原始審查|
|---|---|---|
|M2|官方 350 檔、相同圖片預算、分來源穩定性|[期中](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7940663467) · [最終](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7953082600)|
|[N0／P0](m2_n0_cpu_v1/README.md)|逐點分數、平滑及區間不能混報|[CPU 複審](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7954965337)|
|[SPTR02](m2_sptr_v2/README.md)|五點候選、每個母段的名額及框外漏報|[P0–P3 與段外審查](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7962747959)|
|[VEC 870](vec870/README.md)|不要把 870 檔平均替換 U350；增益是否集中|[原封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-vec870-v1-c440fbc6)|
|M3|視覺證據、分數排序、區間覆蓋與可用候選的差別|[LINK](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m3-14b-fc58d5c7) · [UNION](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m3-16-572699f7) · [SHARE](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m3-33-1c5d435d)|

## 檔案來源與界線

- 研究分支 `99eefa6c` 的 `clip_context_v1`、原審查分支 `15b85000` 下 `tsb_ad/{autofocus_dev,clip_context_v1}` 保留原路徑與內容。早期跨題型、共用引擎及時間結構研究仍在 #123。
- 此目錄的 `m2_n0_cpu_v1`、`m2_sptr_v2`、`vec870`、`m3_34` 只摘錄已公開 ZIP 的說明、Python 原檔及指定彙總表，來源與 SHA 見 [SOURCES.md](SOURCES.md)。完整執行腳本、逐檔表與缺失的依賴請回到原封存及原研究環境；切勿將這份快照當作可直接重跑的套件。
- [交接 v2.0](https://github.com/kuo1234/time-series-research-discovery/blob/6a26be9c/research/core_synthesis_2026_12_02/stage12/vit_vlm/HANDOFF_v2.0-draft.md) 由 VLM 線保留單一版本。ViT 線只處理分數、候選、名額、幾何上限與交接資料，不處理模型提示或推論。
