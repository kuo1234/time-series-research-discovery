# Owner 休息期間的自主推進計畫（主模型，2026-12-18 03:10）

Owner 授權：主模型自行推進；完成後由 Astra 或 Opus 審查、由 luna 修復。原則不變：不為了好看而調參或挑結果；所有數字照實報告；預登記、主比較與既定判讀規則不改。

## A　收件（進行中）
1. **Part V 開標評估**（kuo，PID 3372825，新版評估器 `0cab3bf7`）。完成後：
   - 確認 `summary.json` 的 `review_required`、`eventful_mismatches`、`part_L.match`；有異常先釐清，不解讀結果。
   - 依 `EVAL.md` 讀出唯一主要讀數（B0＋W6 平均 − B0 的 1% 事件召回）與 V 標籤，以及 AP、VUS-PR、負擔、七個系統與各配對。
   - 小檔取回 repo（`S12_FUSE/V/results/`），寫 `S12_FUSE/V/RESULTS.md`，記入 `STAGE12_LOG.md`。
   - 從此 E0 標籤已曝光；之後任何用到 E0 的分析都只能算事後探索。
2. **Astra WHITEN**（第七次 §2）完成後收件、重跑核對、記日誌。

## B　內部審查（A 全部完成後）
- 由 **Opus**（`claude-agent/opus#high`）獨立審查：第七次審查的全部交付（EVAL、ONLINE7、ERRATA、P1b、WHITEN）與 Part V 結果報告。產出 `reviews/INTERNAL_REVIEW8.md`，問題按優先度排序，每項附可重現的核對方式。審查者不修改被審檔案。

## C　luna 修復
- 依 `INTERNAL_REVIEW8.md` 分派 **luna**（`openai/gpt-6-luna#xhigh`）修正；多個 luna 時按目錄劃分、互不重疊，用獨立 worktree。
- 修完由原審查者做一次短複核，確認每項已解決或寫明為何不解決。

## D　研究推進（只在證據支持時）
- 若 WHITEN 找到可控的原因（例如 donor 庫組成或中心化），另寫計畫，在 E1 上做純 ViT 的修正實驗；先提交計畫再算數字。
- Part V 的結論照實寫：V_GAIN／V_NO_GAIN／V_LOSS 與各次要系統。不因結果不如預期而改主比較或增臂。
- 目前沒有未曝光的驗證資料；任何新主張（例如 W6 或 C10/max 的第一窗）只能寫成需要新資料的預登記草案。

## E　整合交付
- 同步 PR #123 快照，寫交付總覽與 PR 留言，給 Owner 一份精簡的中文結果摘要（含做錯的地方）。

## 維運
- 每小時一次的自動心跳會叫醒主模型：檢查上列工作是否還在進行、背景等待是否因伺服器重啟遺失；遺失就重新掛上。沒有變化只回一行。
