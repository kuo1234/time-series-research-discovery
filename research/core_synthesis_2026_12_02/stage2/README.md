# Stage 2｜PR #104 Reviewer 授權後的自主研究（進行中）

日期：2026-12-03 起｜分支：`research/core-synthesis-2026-12-02`（PR #104，Draft，不 merge）｜#99／#101／#103 未修改

本目錄是第一階段（`../README.md` §0–§11）之後的追加研究。授權與限制見 [`REVIEW_PR104_2026-12-03.md`](REVIEW_PR104_2026-12-03.md)（Reviewer 原文，逐字保存）；子代理共用規則見 [`STAGE2_BRIEF.md`](STAGE2_BRIEF.md)。

- 工作代理：`openai/gpt-6-luna`（variant `xhigh`）；獨立審查：`openai/gpt-6.2-sol`（variant `high`，Owner 2026-12-03 追加同意）。主模型負責分工、整合與判決，不以多數決。
- 所有已曝光 DEV／H1–H3／Stage A 結果都是**探索性**；CONFIRM 未生成、未讀取、未解封（但 `i94_fixture.py` 中的保留 seed 宣告曾被看過，見勘誤 E10）。

## 目錄

| 檔案／目錄 | 內容 |
|---|---|
| [`ERRATA_STAGE1.md`](ERRATA_STAGE1.md) | 第一階段 13 條勘誤（Reviewer 意見＋主模型自審） |
| [`PREREG_V1P_DRAFT.md`](PREREG_V1P_DRAFT.md) | Encode pilot 預先登記（凍結後為 `PREREG_V1P.md`＋sha256） |
| [`reviews/`](reviews/) | Sol 獨立審查 R1–R3 及其檢查程式 |
| [`ledger/`](ledger/) | 計算 ledger（canonical ledger 鏡像、用量查詢） |
| `agents/S2B_routing/` | 共同評估 harness（統一 label-free routing、outer-LOBO）、0-encode 候選、followup1（尺度／融合）、followup2（元件拆解＋24-base 預先指定重現）、pilot_d（Block D 評分與判定） |
| `agents/S2C_forkenc/` | raw／render parity、forward-fork encoder、canonical ledger、pilot manifests 與 runner、Block M 分析器 |
| `agents/S2D_lit/` | 全文＋官方程式層級的先例查核 |
| `agents/S2E_state/` | 時間序列側候選（change-point 狀態、預測創新、告警／定位分離）——負結果 |
| `agents/S2F_repr/` | 表徵側候選（token router、LOBO c̃ 修正器）——負結果 |
| `agents/S2H_confirm/` | 新生成機制（fixture v2）與凍結確認管線（尚未生成確認資料） |

## 目前狀態（主模型維護）

1. Round 1（0 encode）：完成。S2E、S2F 負結果；S2B 發現 `ZFUSE_NUM`（LMP＋NUM）是很強的簡單對照，並以 0-encode 路由取得大部分 oracle-assisted headroom。
2. 24-base 預先指定重現（0 encode）：`STITCHED_PRESERVE_DET_TRIM_NUM` 22/22 判準通過（合成 DEV、已曝光於 #97，非確認）。
3. Encode pilot（Block M 機制、Block D 修補 vs 路由）：預先登記 v3 待 Sol R3 後凍結。
4. 新資料凍結確認：待 pilot 判讀後另立預先登記。
5. 最終整合報告：待完成。
