# 第八輪代理的共同規則（主模型，2026-12-18）

`AGENT_RULES_REVIEW5.md`、`AGENT_RULES_REVIEW6.md` 繼續適用；本檔只列新增或改變的部分。先讀 `INTERNAL_REVIEW8.md` 全文與你負責的項目。

## 代理與 Git
- 本輪所有代理都是 Astra medium。
- 每個代理在自己的 worktree 工作（做法同 `AGENT_RULES_REVIEW6.md`）：`/Users/kuo/Desktop/code/tsrd-wt/<代號>`，從 `origin/research/core-synthesis-2026-12-02` 開 detached worktree；推送前 `git fetch` + `git rebase`；只推研究分支，不推 `research/stage4-2026-12-06`。
- 只改自己負責的目錄或檔案。不要編輯 `PREREG_*` 和 `STAGE12_LOG.md`（只有主模型可以改）。

## 資料（Owner 2026-12-18 更新）
- 已曝光的舊資料可以使用。**E1（109 ID、9 組）＋E0（Part V 的 450 條、217 組）＝ 559 條、226 個來源組**，可作為開發與驗證資料。所有結果標明「已曝光資料上的探索」。
- 研究實驗一律報：按來源組留組交叉驗證（LOGO）；凡有選擇的步驟（比例、專家、門檻、特徵）都在內層 LOGO 決定。區間用按組重抽 10,000 次。
- 每個研究結果都報五種版本：ID 加權、按輸入 SHA 去重（E1 對照表 `reviews/pr123_review6_aliases.csv`）、組等權、**只看 E0 450 條**、去掉 g2；另報三個分層（`evaluation_metadata.csv` 的 `stratum`）。
- 窗分數用逐窗 float64 直接平均；保留缺值遮罩；同分時報同分範圍。
- 永遠不碰 EDB、CONFIRM 和任何封存資料。

## 研究紀律
- `PLAN.md` 先提交推送，再算任何新數字。PLAN 寫明：唯一主讀數、判讀規則、停損條件、全部臂。算出結果後不追加臂、不改主讀數。
- Owner 規定：單一負面結果不是永久 NO-GO。停損條件觸發時寫「此方向降為低優先，原因是…」，並寫明什麼證據會讓它重新值得做。
- 沒有臂數上限，但每個臂都要事先寫進 PLAN。

## 主機
- kuo：Part V 已完成。`S12_FUSE/V/out/full/` 只能唯讀複製；不要在 kuo 上做大量計算。kuo 上的 GPU 程序每個 ≤ 0.25、總和 ≤ 0.95。
- lab／lab2：沒有 GPU／RAM 限制，直接跑，但不碰別人的程序。
- 長工作用 `nohup setsid` 在主機上跑；本機等待用會自動重連的迴圈（伺服器會重啟，等待會中斷）。遠端查程序避免自我匹配（腳本寫成檔案再 `bash file`，或用方括號樣式）。

## 交付
- `PLAN.md` → `REPORT.md`（開頭寫偏離與限制）→ 可重跑程式 → `tables.py --check`（不得覆寫任何檔案）→ `SELF_REVIEW.md`（逐項對照 `INTERNAL_REVIEW8.md` 對應項目或 PLAN）。
- 大於 5 MB 的檔案留在主機，repo 只放路徑與 SHA。
- PR #123 留言開頭寫「Astra <代號>｜」。回報主模型 6 行以內。
