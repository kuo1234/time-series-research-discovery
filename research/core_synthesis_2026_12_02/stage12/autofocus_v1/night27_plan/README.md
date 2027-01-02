# NIGHT27 v1｜找回整件、補齊內部、盲選排名與保留原定位

請原機執行研究計算。使用已曝光的 TSB-AD-U 全量 **870 檔**，主對照 W_RX .705250350，主目標為原生 NONE、rank 1 原窗、opt 250 的逐檔等權 VUS-PR **嚴格大於 .710000**。排名、警報和定位各自驗收。沿用 Frozen CLIP、同檔 zero-shot，不訓練、不微調、不呼叫 VLM、不新增原始時序數值偵測支線。本輪 CPU 優先，既有快取為唯一輸入，不安排新增 GPU。

[上輪審查與收據](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8219847757) · [方向稿 55a3e58](https://github.com/kuo1234/time-series-research-discovery/blob/55a3e58a7184915d3d68edce6b3c1db854c15f04/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night26_review/NEXT.md) · [NIGHT26 原機發行包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-night26-13a84879)

## 這次優先驗哪個瓶頸

依 NIGHT26 封存結果，若其餘 735 檔完全不變，135 長檔均值須增加超過約 .030609 才足以推升全量過線。這批長檔中僅 6 件單點，前 1% 全漏的 1,908 件卻有 1,723 件長度在 61–960 點。因此排名資源先給 B27 的 241–960 點內部排序、A27 的 61–240 點首觸，兩條同時做。R27 能直接重用分位，先低成本檢查整檔選臂是否值得。D27 專攻同額精確定位。上述分層只供評估，五線都要在全量原軸完成各自工作。

## 執行順序

|工單|原機問題|輸入與輸出|先讀|
|---|---|---|---|
|P27_BASE|舊曲線、原窗、支撐與候選是否一致|舊私有收據 → 可用性、快取、成本|[執行與 P27](PROTOCOL.md)|
|P27_C／P／Z|135 長檔缺首觸還是內部？榜單投影損失多少？194 個單點如何變成 28？|舊遊戲格、五個投影版本、九路放大答案 → 三份診斷|[執行與 P27](PROTOCOL.md)|
|V27 → A27、B27|找不到相似視覺片段，能否幫助發現新區域或擴大真實覆蓋|L4 欄與 W_RX → 共用四區、兩條獨立曲線|[片段檢索與重排](RETRIEVAL.md)|
|R27|利用影像持續性選擇既有讀出，能否過 .71|分位、欄號、舊曲線 → 每檔盲選一條|[分派與交換](ROUTE_SWAP.md)|
|D27_R／Z|同名額下能否救單點且不丟原件|四榜首峰或 W30 → 獨立名單副本|[分派與交換](ROUTE_SWAP.md)|
|E27 → Z27|原生、穩定性、六榜、六格及交付|匿名表、核對器、結果 ZIP|[驗收及回傳](RETURN.md)|

1. S0 一次封存規約、程式、輸入摘要及控制組。[jobs.csv](jobs.csv) 是依賴表。先回報 P27_BASE。P27_C 在隔離端做，P27_P、P27_Z、V27、R27、D27_R 同步。D27_Z 先核舊交換，A27／B27 可共用檢索後分別評分。各支線正序 S1、獨立反序 S2 成功後才可開該線分數，盲端不得看到 P27_C 或其他開標結果再改方法。
2. 資源緊先交 **P27、R27、D27**。缺 L4 原欄只影響 V27／A27／B27。私有快取是否沿用由原機核定。技術缺件只停受影響支線，寫明缺什麼，禁止偷換特徵。原機可分批續跑。
3. 正式排名家族固定 A27、B27、R27 各對 W_RX，缺臂 p=1。主臂各自完成全量，不能擇優組裝。D27 只交付位置。保持 J14、M2 Bi／CAP240 原母框及 O、P0、D0、PEAK、CTX 原輸出不變。
4. 原機完成後請另發 **night27_results_v1.zip** 及 **night27_results_v1.zip.sha256**，回下載雙驗並在 PR #128 留言。計畫 ZIP 不含結果。未過線、沒有動作或支線停止仍需交其判決。

## 解壓後起步

建議沿用 Python 3.12、NumPy 1.26.4。命令在 night27_plan 內執行。測例只用手寫陣列與臨時檔案。研究資料、封存、模型和評分均在原機。

```bash
sha256sum -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python3 -B -m unittest -v test27
python3 -B run27.py --help
python3 -B run27.py R27 "$PRIVATE/r27-input.npz" "$PRIVATE/r27-output.npz"
```

最後一行是單檔接線示例，需先在原機備齊 [輸入欄位](PROTOCOL.md)。可直接由原機記憶體呼叫 [run27.execute](run27.py) 減少讀寫。單機輸出是私有 NPZ，嚴禁直接上傳。原機需實作快取轉接與對齊、舊規約回歸、盲封、全量排程、原生評分、補充消融、匿名彙總及獨立科學驗收器。程式提供參考決策、控制、診斷和打包函式，尚無 NIGHT27 新分數。

**預期決策**。若 A27 只能接觸事件而無法提升排名，保留其候選。B27 若只改善榜外次序並鎖住六榜中的四榜，仍須驗作者 F1。R27 若只勝人為錯位、未勝 W_RX，終止整檔分派。D27 若無安全付費，只留候選，不增圖。
