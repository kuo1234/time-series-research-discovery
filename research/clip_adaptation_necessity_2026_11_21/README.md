# Is CLIP Representation Adaptation Necessary? — ViT4TS 獨立審查（2026-11-21）

**判定：Training Necessity = 事前 `INSUFFICIENT_EVIDENCE` → 依任務書 Gate 1 規則 `TRAINING_NOT_JUSTIFIED`；Experimental = `RECOMMEND_PIVOT`。**
層內 adapter／LoRA 機制 `PRIOR_ART_SUBSUMED`；三個訓練目標全部未通過 Gate 3；不執行訓練 pilot。
建議的下一步：在 paper-11 非 Yahoo 族群上，以同一 transductive 記憶契約比較 OEWK 與數值子序列 kNN（0 CLIP、CPU；需 Owner 授權），它同時是 ViT4TS 主線的停止檢驗。

| 文件 | 內容 |
|---|---|
| `01_TRAINING_NECESSITY_AUDIT.md` | Gate 0 證據表；Gate 1 的 H1–H4 瓶頸定位（TN-1）；「改權重能解除什麼」的回答 |
| `02_PRIOR_ART_AND_NOVELTY.md` | 2024–2026 文獻矩陣（約 55 篇）、(i)/(ii)/(iii) 分類、新穎性判定、更正 |
| `03_TRAINING_OBJECTIVE_CANDIDATES.md` | 三個訓練目標（時間局部性、渲染一致性、局部–情境相容）的公式、資料、失敗條件與判定 |
| `04_MINIMAL_PILOT_PROTOCOL.md` | 不建議執行；若 Owner 推翻，唯一可接受的最小設計（未封存） |
| `05_ADVERSARIAL_REVIEW.md` | 十個問題、對 TN-1 本身的攻擊、洩漏與公平性清單 |
| `06_RESEARCH_DECISION.md` | 最終判定、八個問題、排序、需 Owner 決定的事 |
| `tn1/` | TN-1 協定、SEAL、Amendment 1、Addendum A、程式、結果與記錄 |
| `appendix/` | 兩份文獻子代理報告（逐篇 12 欄表） |

## 紀律

* 0 次 CLIP 訓練、0 次 GPU、0 個真實資料標籤、0 個保留種子；main 未動；不合併。
* TN-1：封存 `6fe589c` → TECH_STOP（生成器邊界錯誤，未算任何 AUROC）→ Amendment 1 `7d3a95e` → 主結果＋Addendum A 宣告 `7301863` → Addendum A 結果。
* 已揭露的缺陷：TN-1 主分析負例含邊框 token（AUROC 下限約 0.75），由事後 Addendum A 修正；線性探針不是低階特徵的資訊上限。
* 文獻：多數為關鍵章節直讀加關鍵字檢索；AWAD、TunCLIP、AULoRA 只讀到摘要；「SPIRAL」未能核實。

## TN-1 重現

```
python tn1/code/tn1_run.py <VLM4TS/src @0be0fc5> <vit_b_16_plus_240-laion400m_e31-8fb26589.pt> <OUT> FULL    # 約 19 分鐘 CPU
python tn1/code/tn1_addA.py <同上> <同上> <OUT_A> FULL                                                         # 約 21 分鐘 CPU
```
環境：torch 2.14.1、open_clip 3.3.0、matplotlib 3.11.2、scikit-learn 1.9.1、NumPy 2.4.6。
