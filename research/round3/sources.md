# Round 3：本輪核對的來源

查核日期：2026-10-22。核對深度標記：
- `[FT]`：讀過全文的相關段落。
- `[CODE]`：讀過官方程式碼的關鍵檔案，並註明 commit。
- `[ABS]`：只讀過摘要。

| 項目 | 書目 | 連結 / 版本 | 深度 | 本輪用途 |
|---|---|---|---|---|
| DUET | Qiu, Wu, Lin, Guo, Hu, Yang, KDD 2025 | arXiv 2412.10859v3；https://github.com/decisionintelligence/DUET @ `dcc6e67`（MIT） | `[FT]` 式 1–4、15–21；`[CODE]` `duet_model.py`、`masked_attention.py`、`linear_extractor_cluster.py`、`distributional_router_encoder.py`、136 組官方腳本設定 | D1–D3 實作與論文不一致 |
| MS-FLOW | Zhang, Fan, Wang（Round 2 記錄為 ICML 2026） | arXiv 2605.08289；https://github.com/Cola-Fsm/MS-FLOW @ `36b4687`（Apache-2.0） | `[CODE]` `models/MS-FLOW.py` 與檔案清單 | 選項 B；Top-K 梯度路徑；repo 成熟度 |
| CvLoss | Ding, Hu, Wang, Xue，arXiv 註記為 NeurIPS 2026 | arXiv 2608.05742v3；https://github.com/Day333/CvLoss @ `c380831`（無 LICENSE 檔） | `[FT]` 3.2、4.1、Limitations、附錄 D；`[CODE]` `TimeFilter/exp/exp_long_term_forecasting.py` 的 `fcv`、`stcv`、`scv`、`corr` | 選項 A |
| xCPD | Li, Zheng, Xu, Bian, Jiang，ICLR 2026 | arXiv 2603.13702；https://github.com/Clearloveyuan/xCPD | `[ABS]` | R2-2 與選項 B 的直接競品 |
| CoRe | Lin, Duan, Liu, Wu, Lin, Lu，ICONIP 2026 | arXiv 2609.19670 | `[ABS]` | 選項 A 最接近的競品 |
| Chameleon | Channel-Dependent SSM（MIT / NTU） | arXiv 2609.36453v2；程式碼連結為匿名佔位網址 | `[ABS]`，並搜尋過全文中的連結 | 排除理由 |
| CRAFT | Channel-wise retrieval（LG AI Research） | arXiv 2604.05543v2 | `[ABS]` | 排除理由 |
| Rethinking Cross-Channel Importance | Choi, Park, Cho，2026 | arXiv 2609.32187 | `[ABS]`（Round 2 已讀全文部分段落） | R2-7 的負面證據 |
| MixBench-TS | Abdelmalak et al.，2026 預印本 | arXiv 2609.32656；匿名 repo `mixbench-ts-B027` | `[FT]`（G0 時已讀）；`[CODE]` `data_loader.py`、`datasets_config.json` | 資料集選擇；標準資料集耦合弱的證據 |
| CausalRivers | Stein et al.，ICLR 2025 | https://github.com/CausalRivers/causalrivers（First_release） | `[CODE]`（G0） | Bavaria 資料與圖 |
| G0 結果 | 本 repo，Draft PR #2 | 分支 `experiments/r2-duet-g0` @ `9d1c451`；協定凍結 `39038c9` | — | 第 1–2 節的教訓 |

文獻探索使用了 alphaXiv 的兩次主題查詢，主題是「per-sample 稀疏通道路由與動態圖」以及「2026 年的 channel-mixing 方法」，**不是完整的 SOTA 或查重搜尋**。
