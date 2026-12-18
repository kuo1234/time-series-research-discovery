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

## C　Astra 修復（Owner 12-18 10:58 更正：不用 luna，只用 Astra medium）
- 依 `INTERNAL_REVIEW8.md` 分派 **Astra**（`openai/gpt-6.3-astra#medium`）修正；多個代理時按目錄劃分、互不重疊，用獨立 worktree。
- 修完由審查者做一次短複核，確認每項已解決或寫明為何不解決。之後所有新代理一律用 Astra medium（進行中的 Opus REVIEW8 依先前指示做完）。

## D　研究推進（只在證據支持時）
- **資料政策（Owner 12-18 10:58）**：已曝光的舊資料可以使用。E1 與 E0（Part V 開標後）合併的 559 條可作為後續研究的開發與驗證資料；所有結果標明「已曝光資料上的探索」，以留組交叉驗證（按來源組）降低過擬合，並保留按輸入 SHA 去重的版本。Part V 的 V_NO_GAIN 結論不因後續分析改寫。
- 研究方向依 `INTERNAL_REVIEW8.md` 的「研究方向」一節與證據決定；每個方向先提交計畫再算數字。
- WHITEN 的結論是設計約束（白化擬合資料與參考庫必須一致），不是改進路線。

## E　整合交付
- 同步 PR #123 快照，寫交付總覽與 PR 留言，給 Owner 一份精簡的中文結果摘要（含做錯的地方）。

## 維運
- 每小時一次的自動心跳會叫醒主模型：檢查上列工作是否還在進行、背景等待是否因伺服器重啟遺失；遺失就重新掛上。沒有變化只回一行。
