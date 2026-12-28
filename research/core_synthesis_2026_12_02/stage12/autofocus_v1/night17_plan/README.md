# ViT NIGHT17　原機平行實驗與 NIGHT16 審查

**先跑原機 T0，再同時啟動 R、C、G0。** R 包含 A17 保護曲線，C 固定 CTX 舊窗，G0 只讀舊合成答卷。GPU 可同時進行 G1，先封存再開 G2。CPU 主測不依賴新 GPU。全部研究計算在原機完成。此目錄提供實驗設計與原型，未包含 NIGHT17 實測分數。

|閱讀順序|用途|
|---|---|
|[審查報告](REVIEW.md)|兩份封存 ZIP 的核對、來源依賴、排名、誤報、精確定位與上限勘誤|
|[實驗規約](PLAN.md)|24 臂排名、同分布重排、警報保護、同窗交換與合成視覺探針|
|[執行接線](RUN.md) · [工作表](jobs.csv)|原機私有快取、執行命令、需要原機補寫的入口與測例|
|[驗收與回傳](RETURN.md)|停損、三主比較、匿名統計、ZIP 與公告方式|

**現行決策**　J14 作排名基準，保留 M2-P0 母框、原始分數及 D0、PEAK、CTX。排名 VUS-PR、平滑警報 F1、固定名額定位分開驗。Full822 與官方 U350 分開報。新提案不覆寫任何既有輸出。

- [公開驗證器](check16.py) 與[本次核對輸出](checked16.txt) 僅用於 NIGHT16。
- [盲封](seal17.py) 讀取 [排名與警報](rank17.py) 及 [定位](locate17.py)。[測例](test17.py) 請先在原機跑。
- [事件證明](attest17.py)、[開標上限](post17.py)、[匿名重抽](stats17.py) 僅供開標端。原機仍需接入原生計分與報表。
- [合成資料及 Frozen CLIP 探針](probe17.py) 獨立執行，不開真實 P3。

[計畫包與 SHA-256](https://github.com/kuo1234/time-series-research-discovery/tree/review/stage12-vit/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night17_plan_bundle) · [PR #128](https://github.com/kuo1234/time-series-research-discovery/pull/128)
