# ViT 第一批勘誤｜REAL F1 來源重抽 · 2026-12-25

`vp1-e110fb592f9b` · [外審 §1.1](../vit_parallel1_review_20261225/README.md) · [舊表（留存，不再採用 REAL F1 的區間及 stable）](../vit_parallel1/interim/paired.csv) · [修正 REAL 警報全表 512 列](paired_corrected.csv) · [新舊逐列比較](f1_changes.csv)

**第一批 V6_FULL 仍為 STOP_UNSAFE，保留 M2-P0。** 本次只修正已開標的真實資料統計，不涉及重新推論、重選方法、合成重抽或原生排名。真實完整排名仍待收件。先行 ZIP 是歷史快照，閱讀時請以此附錄取代其 REAL F1 區間、stable 與 risk。

## 影響

U350、Bi，差值為 V6_FULL − M2_P0。`fixed` 是 α=.1，`max` 在每來源、每臂各自於 .1/.01/.001 擇優。括號是修正後 95% 百分位區間。

|F1|差值|原區間（撤回）|修正區間|
|---|---:|---|---|
|作者 max|−0.019165|[−0.032857, −0.004096]|[−0.039267, −0.001585]|
|作者 fixed|−0.025768|[−0.043074, −0.007181]|[−0.050069, −0.003452]|
|一對一 max|+0.004697|[−0.019482, +0.029142]|[−0.026284, +0.035527]|
|一對一 fixed|−0.006140|[−0.032449, +0.019880]|[−0.038596, +0.027563]|

8 面板共 96 項 F1 對比，88 項區間改變。8 項由 stable=True 改為 False，全部是 CAP240 對 N0 的保護項，新增 `RISK_UNCERTAIN`。它們的規則看觀察值是否不退，並非要求穩定提升；故 96 項 verdict 均未變。逐項核對點估計、所有逐一去來源差值與極值，誤差 ≤1e−12。其他 416 項 REAL 警報對比未改動。New248 僅 3 來源，New472 僅 4 來源，重抽次數不能補足獨立來源。

## 原因與重播

原讀取器在算 F1 前將同來源的 TP、FP、FN 乘上相同抽中次數，比例約掉該次數，最後只看來源有無入樣。若抽到 A、A、B 且來源差為 1、0，原值 1/2，正確是 2/3。修法先算每來源 F1，再依抽中次數加權。每面板按來源 UTF-8 排序重設 PCG64 4218402，配對重抽 10,000 次，合成仍在各族內抽母波。

- [counts.csv](counts.csv) 僅含這 8 面板、三個 α、相關臂的逐來源 TP/FP/FN 與檔數。`python3 -I check.py`（Python 3.10+、NumPy）可獨立重算 96 項，無須原始資料。`external48.csv` 是 [外審程式](../vit_parallel1_review_20261225/real_f1.py) 在完整來源表上的 48 項輸出，僅將 CRLF 統一為 LF。
- 舊快照 60 檔、37 凍結程式與 6,213 列彙總已用外審 audit.py 重驗。為保留快照，不更動該目錄。`fix.py` 對原 `paired.py` 和 `paired_rank.py` 先核 SHA，再另建兩份修正程式；不覆寫任何收據。原機 [recheck.py](recheck.py) 以逐檔計數重建兩個讀取器的每次重抽，與逐來源獨立算法及外審 48 項比對。`check.py` 則僅用公開資料。
- 私有原機重現：在第一批原工作根的全新目錄 `OUT` 先放勘誤程式及外審的 `real_f1.py`。執行 `python fix.py post OUT`、`python OUT/real_f1.py export1/summary/source.csv OUT/external48.csv post/REAL_alarm/paired.csv`、`python recheck.py OUT`。來源表 SHA-256 `22ae63e5a0efe9a55339fe389d7abd70ebf0e6f55fc2d1014c7b6138f4b6fef5`，原 REAL 警報配對表 `e18ccb8983bc8000085ba79beac3a8beff5ada9dd1dc224ff60684e07a63571e`，修正表 `edf4b48d314b72fbffbbfa64e8631c6eb160a4cc68d89d4dd4dc00246a87536d`。
