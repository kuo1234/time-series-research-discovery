# Stage 3 目錄索引（ViT4TS 自主創新與研究突破）

主報告：[`STAGE3_REPORT.md`](STAGE3_REPORT.md)｜共用規則：[`STAGE3_BRIEF.md`](STAGE3_BRIEF.md)｜預先登記：[`PREREG_S3_CONF3.md`](PREREG_S3_CONF3.md)、[`FREEZE_S3.json`](FREEZE_S3.json)｜偏差：[`CONF3_DEVIATIONS.md`](CONF3_DEVIATIONS.md)｜審查：[`reviews/`](reviews/)

| 目錄 | 內容 |
|---|---|
| `harness/` | 共同評估 harness（與 Stage 2 逐位 parity）、凍結候選 `s3_method.py`（OAEF-1.0）、encoder（CONF2 重 encode／確認資料 encode，含凍結檢查）、確認評估 `run_conf3_eval.py`、測試 |
| `agents/S3_MAIN/` | 主模型開發期探索（DEV6、CONF2，已曝光，事後）與 CONF3 事後分析 |
| `agents/S3_DIAG/` | Stage 2 失效診斷（因子／Shapley、matched-FP、遮罩、弱事件增量拆解、逐 view 結構） |
| `agents/S3_THEO/` | 盲測理論與 toy 模擬 |
| `agents/S3_INNOV/` | 盲測方法發明（8 類想法與負結果） |
| `agents/S3_LIT/` | 文獻與新穎性（兩輪） |
| `agents/S3_DATA/` | 封存確認資料（Seagate、UCR）生成程式、manifest 與報告 |
| `results/conf3_semi/`、`results/conf3_ucr/` | 凍結確認的逐條件指標、摘要、paired、判準、matched-FP、manifest；`results/smoke_conf2/` 為評估程式在已曝光 CONF2 上的 smoke test（非證據） |
| `ledger/stage3_ledger.jsonl` | 每批 21 view 的 forward 紀錄（9,975） |
| `cache/`（git 忽略） | 本機輕量快取（由遠端 `pack_cache.py` 產生） |

大型檔案在遠端 `~/core2612/S3_MAIN/`（CONF2／CONF3 每條件 raw、影像、layer 3/6/9/12 token、OEWK 距離格、逐 view 向量）、`~/core2612/S3_DATA/`、`~/core2612/S3_DIAG/`。
