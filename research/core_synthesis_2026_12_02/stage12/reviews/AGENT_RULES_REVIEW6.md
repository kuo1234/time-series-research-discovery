# 第六次審查代理的共同規則（主模型，2026-12-17）

`AGENT_RULES_REVIEW5.md` 全部繼續適用；本檔只列第六次審查新增或改變的部分。先讀 `CODEX_STAGE12_REVIEW6.md` 全文與你負責的小節。

## Git（取代第五次的做法）
- 多個代理共用 `/Users/kuo/Desktop/code/tsrd-core`，曾發生一個代理的提交把另一個代理暫存的檔案一起帶走（`b464837e`）。
- **新開的代理**：在自己的 worktree 工作，不要用共用 worktree：
  ```sh
  cd /Users/kuo/Desktop/code/tsrd-core && git fetch -q origin
  git worktree add --detach /Users/kuo/Desktop/code/tsrd-wt/<代號> origin/research/core-synthesis-2026-12-02
  # 推送
  git fetch -q origin && git rebase -q origin/research/core-synthesis-2026-12-02 && git push -q origin HEAD:research/core-synthesis-2026-12-02
  ```
  不要推 `research/stage4-2026-12-06`（主模型同步）。完成後保留 worktree，主模型收件後再移除。
- **已在共用 worktree 的代理**：提交一律用 `git commit -m "<msg>" -- <你的具體路徑>`（只提交這些路徑，不帶走別人暫存的內容）；不要 `git add -A`、`git add .`、`git commit -a`。

## 資料
- **109 個 E1 ID 只有 78 份不同輸入**（31 對同訊號、不同切點）。對照表：`reviews/pr123_review6_aliases.csv`。凡報命中、補救、流失或「只有某臂能救」的件數，都要**另報按輸入 SHA 去重**的版本；凡扣先導樣本，按 SHA 扣（11 個先導 ID 加 4 個同輸入別名）。#048 與 #364 是同一份訊號。
- 「只有換層能救」之類的說法，要對同一輸入的**所有已觀察切點**都成立才算；只在單一切點成立的寫成「切點特定」。

## 計算
- 窗分數用**逐窗 float64 直接平均**（同 `../stage7/agents/S7_P1/s7_p1.py` L1552–1559），不要用兩個前綴和相減；保留逐窗缺值遮罩。凡有同分，報同分範圍（取早、取晚、最不利）。
- 不再調「B0 或固定平均」的閘門或融合權重（第六次 §2.3）。W6 單支與 B0max 保留為低成本對照。
- 週期路由、長記憶維持暫停。渲染之後的讀出只看 ViT 輸出；原始數值只用於繪圖、合成資料生成及既定評估。

## 主機
- kuo：Part V 仍在算（不要碰 `S12_FUSE/V/` 下的執行中檔案與 `out/full/`）；SHORT 已完成。kuo 上只做唯讀複製或輕量 CPU；需要大量計算時把檔案複製到 lab／lab2 再算。
- lab／lab2：不受 GPU／RAM 限制，直接跑，不碰別人的程序。

## 交付
- 同第五次：`PLAN.md` 先提交推送，再算新數字；`REPORT.md`、可重跑程式、`tables.py --check`（`--check` 不得覆寫任何檔案）、`SELF_REVIEW.md`（逐項對照第六次審查對應小節）。PR #123 留言開頭寫代號。回報主模型 6 行以內。
