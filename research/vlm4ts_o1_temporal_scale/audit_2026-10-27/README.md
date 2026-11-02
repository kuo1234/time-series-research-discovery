# 獨立技術與研究路線審查（2026-10-27）

| 檔案 | 內容 |
|---|---|
| [ViT4TS_Independent_Research_Audit.md](ViT4TS_Independent_Research_Audit.md) | 主報告（Part 1–9）；開頭有 E-ALIGN 後的更正 |
| [O1_decision_layer_retrospective_audit.md](O1_decision_layer_retrospective_audit.md) | G2/H3/H4/H5/S1/S2 決策層回顧（子審查） |
| [vit4ts_ts_side_literature_audit.md](vit4ts_ts_side_literature_audit.md) | 時序側文獻、Matrix Profile 對照、TSB-AD 衍生重算（子審查） |
| [image_ad_literature_audit.md](image_ad_literature_audit.md) | 影像 AD 側文獻、WinCLIP 程式碼血統與 off-by-one 來源（子審查） |
| [checks/](checks/) | CPU 合成檢查：用 ast 抽取未修改的上游函式，輸入為合成 token，不載入權重、不讀資料；另有 GX 重算表 |

**重跑 checks**：腳本預期在工作目錄下有 `audit/vlm4ts_0be0fc5/`，即 `ZLHe0/VLM4TS@0be0fc5` 的 checkout，並需要 torch（CPU 即可）。`gx_*` 兩個 CSV 由 `gx_geometry/runtime_adapter/evidence/PILOT_ATTEMPT01/result.json` 重算而得。

**限制**：合成檢查只能生成假說；真實分數上的量級以 [../e_align/](../e_align/) 為準。子審查各自的閱讀深度與限制，寫在該報告的末節。
