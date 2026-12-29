# REL3 v1｜ViT 有兩個合法位置時，VLM 能多找到一件嗎？

[CPU 與機會上限](CPU.md) · [共同題庫](H18.md) · [合成與自然圖](GPU.md) · [判定及回傳](RETURN.md) · [排程](jobs.csv) · [NIGHT17 後的研究方向](https://github.com/kuo1234/time-series-research-discovery/blob/538eaa3d245d48032a8fb56e107233c36a83141b/research/core_synthesis_2026_12_02/stage12/vlm_review/VLM_AFTER_NIGHT17.md)

**主問題**　程式先保留既有決策。面對一個不確定的追加名額，讓 VLM 看固定主峰、兩個候選、中間經過與參考圖，判斷哪一個更像獨立變化。若沒有足夠證據就回到同額純 ViT。模型不改座標、不刪框、不重排正式分數。

|可同步開跑|檢驗的限制|下一步|
|---|---|---|
|C0 歷史重播和 C1 新盲池，CPU|扣掉已命中、幾何與預算後，還有多少值得送的題？|區分沒供給、沒入選、純 ViT 已到頂、尚可改選|
|G1 新合成同峰異中段，GPU|兩邊峰形完全相同，只改中間是否回復。模型能否跟著換答案？|過關再跑另一批硬負例 G2，不以合成替代真實成績|
|C2 框外選窗與 C3 排名，CPU|給模型更早的選擇權是否有足夠空間？|僅求上限，不呼叫歷史真實資料推論|
|D 新自然資料，條件式 GPU|在真實分布、同額純 ViT 之上，能否增加獨有短件且降低正常及重複點？|需新來源、完整通道標記、機制與獨立機會稽核。缺件填 NOT_RUN|

[REL2 審查證據](https://github.com/kuo1234/time-series-research-discovery/tree/538eaa3d245d48032a8fb56e107233c36a83141b/research/core_synthesis_2026_12_02/stage12/vlm_review/relation_v2_review) 中 35 件有 32 件補本框第一件，嚴格 L61 共剩 4 件且已到舊池上限。整框負判雖碰到 57/60 空框仍丟 7 件。真實 DEV1 無可評估第二件的機會。REL2 的 G1/G2、MICRO4 與 DEV2 未完成，舊規約仍獨立，本批代號均冠 REL3。五點定位只做控制。維持原分、母框與全部舊定位，舊 U350、DEV1 或其他已曝光資料不新增問圖。

原機負責接線、測試、推論、計分、打包。內含 Python 原型與測例，尚無 REL3 成績。不必等 NIGHT18 排名線，兩邊可用同一批舊紀錄盲建 H18。
