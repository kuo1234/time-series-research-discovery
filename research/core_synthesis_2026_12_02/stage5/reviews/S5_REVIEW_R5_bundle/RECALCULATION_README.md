# PR #104 獨立審查：重算附件

唯一審查版本：`0b152cfddc3fbf884ba24d8c2f5c9cfd86290e92`  
Repo：https://github.com/kuo1234/time-series-research-discovery  
日期：2026-12-08（Asia/Taipei）

## 範圍

本附件獨立讀取 repo 已提交的逐序列指標 CSV，先在來源組內平均，再組等權重算差值及 10,000 次 paired bootstrap。這是統計重彙整，並非從原始訊號、點分數、標籤與 checkpoint 重跑模型。沒有讀取或解封 INCART-S/P 標籤。

兩支腳本均檢查 repo HEAD 為指定完整 SHA；僅讀 repo，輸出寫到另指定的檔案或目錄。

## 執行

依賴：Python 3、NumPy、pandas；本次版本 NumPy 2.3.5、pandas 2.2.3。
準備指定 commit 的獨立 checkout，將以下 `/path/to/repo` 換成其絕對路徑。

```bash
python recompute_review.py /path/to/repo ./review_outputs_recomputed
python recompute_stage4.py --repo /path/to/repo --out ./stage4_recomputed_again.csv
```

Bootstrap seed 與迭代次序沿用各已提交分析契約，程式沒有呼叫原分析腳本的統計函式。數值容許最後位元浮點差；不同套件版本可能改變最後數位。

## 輸出

| 檔案 | 內容 |
|---|---|
| `review_outputs/recomputed_contrasts.csv` | P1/P2/P3 共 236 筆組級對比、95% CI、樣本數與正負組數 |
| `review_outputs/published_vs_recomputed.csv` | 每筆重算值減已提交值；最大絕對差 2.22e-16 |
| `review_outputs/D1_recomputed.csv` | 四個 novelty expert 經 P2 轉換後，相對 lab readout 的分層組等權差 |
| `review_outputs/devb_sensitivity_descriptive.json` | 組與序列權重差、勝負組數、刪一組描述性敏感度、跨分層來源組 |
| `review_outputs/input_sha256.json` | Stage 5 輸入 CSV SHA-256 |
| `review_outputs/reproduction_metadata.json` | Stage 5 版本、範圍、輸出 SHA-256 |
| `stage4_recomputed.csv` | 12 筆 E20 對比及 638 筆外部確認匯出項；630 筆有效確認、8 筆預期空項 |
| `stage4_recomputed.json` | Stage 4 版本、輸入／輸出 SHA-256、重算範圍與誤差 |

E20 最大差 1.11e-16；Stage 4 有效外部確認最大差 8.88e-16。

DEV-B 刪一組分析只描述結果穩定性，不能用來排除不利來源、改 P3 FAIL 或重定義原有檢驗。E22 repo 未交付完整逐序列 12 臂資料，本附件沒有假稱重算其相關係數。

完整審查見 `PR104_independent_review_zh_TW.md`。
