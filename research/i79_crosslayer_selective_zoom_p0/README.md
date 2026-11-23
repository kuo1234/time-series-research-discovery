# Issue #79 P0 — 跨層分歧引導選擇性 Zoom：可行性／新穎性獨立審查

日期：2026-11-16。分支 `research/i79-crosslayer-zoom-p0`，基底 `main` @ `ce7dcf7`，**不堆疊在 PR #76–#78 上**，不改 main、不改任何封存檔。Draft，不合併。

**本輪沒有新 encode、沒有 GPU、沒有讀任何新標籤、沒有開新來源。** 所有數字都來自已提交的 CSV（PR #77 E-READ、PR #78 E-CAUSE、discovery 分支 PXD-1）重新彙整；那些 CSV 本身是用已讀標籤算出的，所以本目錄的所有數值結論都是 **EXPLORATORY / POST-HOC**。

## 判定（細節見 [GO_NO_GO.md](GO_NO_GO.md)）

| 層級 | 判定 |
|---|---|
| 「選擇性 Zoom」作為方法（候選→ROI 重繪→重編碼→融合，預算化） | **`P0_PRIOR_ART_SUBSUMED`**：骨架被外部先例（ViCrop、QueryDet、VLM4TS Stage 2、Lu & Zhang 2026）與本 repo 已停止的 G2-D0/P1、H4/H5、S2 佔據；Zoom 的效益幾乎由資料族決定；可省的 encode 在絕對值上很小。 |
| 「跨層分歧」作為 router 訊號 | **`ROUTING_SIGNAL_UNTESTED`（敘述，不是第五個標籤）**：本 repo 與本次檢索均未見 location 層級測試；新穎性只剩這一點，屬弱主張；series 層級只有中等的必要條件共變。 |
| 機制問題（多深度訊號能否預測局部再編碼的實際可救回性） | 最便宜的否證試驗是 [CANDIDATE_RESCUE_PROTOCOL.md](CANDIDATE_RESCUE_PROTOCOL.md) 的 **F0**（零 encode、CPU、已讀資料、探索性）。**本輪未執行，需 owner 另行授權**；即使通過也不構成方法 GO。 |

## 檔案

| 檔案 | 內容 |
|---|---|
| [GO_NO_GO.md](GO_NO_GO.md) | 判定、證據鏈、反例、為何不選其他三個標籤、owner 決策點 |
| [PRIOR_ART_COLLISION.md](PRIOR_ART_COLLISION.md) | 外部與 repo 內部先例碰撞矩陣（摘要；完整矩陣見 `audits/`） |
| [ROUTER_SIGNAL_AUDIT.md](ROUTER_SIGNAL_AUDIT.md) | 可部署分數定義、層別校準、資料可用時間、oracle 禁區；series 層級證據；結構障礙 |
| [CANDIDATE_RESCUE_PROTOCOL.md](CANDIDATE_RESCUE_PROTOCOL.md) | 最小可否證實驗 F0（零 encode）與條件式 F1（受控合成），臂、主指標、STOP、混淆、成本 |
| `p0_evidence/p0_evidence.py` | 產生本目錄所有表格的唯一腳本（CPU，約 10 秒，只讀已提交 CSV） |
| `p0_evidence/out/T1–T5*` | 輸出表 |
| `audits/REPO_CONTRACT_AUDIT.md` | 子代理唯讀原始碼／契約稽核（含 file:line） |
| `audits/PRIOR_ART_TS_SIDE.md`、`audits/PRIOR_ART_VISION_SIDE.md` | 子代理文獻碰撞矩陣（TS 側、視覺側） |
| `audits/arxiv_id_verification.json` | 引用的 20 個 arXiv id 經 arXiv API 核對的標題／首次提交日 |
| `audits/RED_TEAM_REVIEW.md` | 對本目錄草稿的獨立反方審查（處理紀錄見 GO_NO_GO §7） |

## 重跑

```
python p0_evidence/p0_evidence.py \
  research/independent_review_2026_11_14   # 需 PR #77 分支 ef74fb0 的檔案
  research/discovery_2026-11-10            # 需 research/discovery-2026-11-10 @ 173c4e6
  research/ecause_2026_11_14               # 需 PR #78 分支 3a68735
  p0_evidence/out
```
`T1b`、`T2b` 是依紅隊審查新增的控制表。腳本內含兩個 parity 斷言：INC 在 E-READ 主表與 Addendum B 中逐序列完全相同；E-CAUSE `zoom(FINAL tile V4) − incumbent`（R_PT，AP，CONFIRM）= +0.332，與 `ECAUSE_REPORT.md` §3.5 一致。

## 子代理使用與限制
四個子代理分別做 TS 側文獻、視覺側文獻、repo 唯讀契約稽核，以及對草稿的紅隊審查。它們的宣告偏離照錄於各報告與 [GO_NO_GO.md](GO_NO_GO.md) §6：文獻側多篇僅摘要層級、沒用引用圖檢索；AWAD、TunCLIP 只有摘要，Qiu et al. 沒取到；repo 稽核沒連 kuo，遠端檔案是否仍在未驗證。子代理的共識**不**代替驗證：凡被我採用的 repo 數字，我都在本地原始碼或 CSV 上複核過（見各文件的出處欄）。
