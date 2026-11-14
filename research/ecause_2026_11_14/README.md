# E-CAUSE（2026-11-14）：ViT4TS/OEWK 點異常改善的因子歸因

獨立分支 `research/ecause-factor-attribution-2026-11-14`，基底 `main`；不堆疊在 PR #76／#77 之上，不合併 main。

* 先讀 [`ECAUSE_REPORT.md`](ECAUSE_REPORT.md)：獨立審計、受控實驗與失敗紀錄、因果解釋與未排除混淆、新穎性、GO／NO-GO、新來源確認建議。
* 預先封存的協定：[`ecause/ECAUSE_PROTOCOL.md`](ecause/ECAUSE_PROTOCOL.md)（提交 `92a1b3c`）；凍結紀錄：[`ecause/ECAUSE_FREEZE.md`](ecause/ECAUSE_FREEZE.md)（提交 `a5c75cd`）。
* 結論：在受控合成 fixture 上，點異常改善的主因是 patch 的有效時間跨度；像素密度與窗口縮短不是；候選臂標記為 `NOVELTY_INSUFFICIENT`。

重現（GPU，約 40 分鐘／組）：

```
python cf_render.py <clip_root> <out> DEV      # 或 CONFIRM
python cf_score.py  <clip_root> <out> DEV
python cf_baselines.py <out> DEV
python cf_chronos.py   <out> DEV                # 需要 chronos 環境
python cf_metrics.py   <out> DEV
python cf_stats.py    <out>/cf_metrics_DEV.csv <out>/DEV --candidate "B|B6|OEWK|P|V4"
python cf_addendum.py <out>/cf_metrics_DEV.csv <out>/DEV --candidate "B|B6|OEWK|P|V4"
```

只重算統計（CPU，數秒）：解壓 `results/*/cf_metrics_*.csv.gz` 後執行最後兩行。
