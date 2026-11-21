# Frozen CLIP 跨層表示轉換：Research Discovery + Independent Review（2026-11-21）

研究題目：*Can Cross-Layer Representation Transformation Extract Useful Anomaly Evidence from Frozen CLIP ViT Features?*

**決策：`RECOMMEND_PIVOT`。** A（跨層條件殘差）、B（Shared/Private）＝`PRIOR_ART_SUBSUMED`；A 在 CLP-0 另為 `MECHANISM_NOT_IDENTIFIABLE`（1–4 點事件、合成）；
C（KAN）、D（CfC/LNN）＝`NO_GO`。保留分析型問題「跨層可解碼性 ≠ 異常可分性」。
**CLP-1（Owner 授權後執行，封存 `d58ad76`）：`CROSSLAYER_RESIDUAL_CLOSED`**——真實資料上殘差與零訓練的置中 Final 無差異（非 Yahoo +0.0053 [−0.035, +0.049]），Yahoo 輸給原始 B6；見 `clp1/CLP1_RESULT.md`。

| 文件 | 內容 |
|---|---|
| `01_EXISTING_EVIDENCE_AUDIT.md` | 架構事實、已確認／未驗證／已否決／可延續的帳目，不可重複清單 |
| `02_LITERATURE_NOVELTY_MATRIX.md` | 2024–2026 先例核實與各候選最近三篇；核實深度限制 |
| `03_CROSS_LAYER_CANDIDATES.md` | RQ1–RQ3 理論與分辨實驗；候選 A–D 的完整分析與判定 |
| `04_ADVERSARIAL_REVIEW.md` | Q1–Q10 自我反駁、邏輯漏洞、洩漏、不公平比較、對 CLP-0 的自我攻擊 |
| `05_RESEARCH_DECISION.md` | 最終判定、七個問題的回答、CLP-1 設計草案、需 Owner 決定的事 |
| `clp1/` | CLP-1 封存協定、程式、SEAL、一次執行結果（`run/`）與 `CLP1_RESULT.md` |
| `clp0/` | CLP-0 事前協定（含 Amendment 1 與 sha256）、程式、結果 JSON、`CLP0_RESULT.md` |
| `appendix/` | 兩份子代理文獻報告（逐篇 12 欄表與核實來源） |

## 範圍與紀律

* 0 次 GPU、0 個真實資料標籤、0 個保留種子（G2 7201–7220、F1 8301–8410 未動）；沒有修改任何封存檔；不合併。
* CLP-0 只用 PR #76 已提交的合成 waveform 影像（seeds 3001–3020）與新產生的同族正常影像（seeds 4001–4200）。
* kuo SSH 於 2026-11-21 逾時，CLP-0 在本機 CPU 執行；技術閘門確認重繪逐像素一致、response map 與 GB10 差 ≤ 3.4e-4。
* 附錄 T3（kuo 恢復後補做）：本機 token 與 GB10 原始 token 相對 L2 ≤ 1.94e-5；以 GB10 token 重跑分析，所有量最大差 1.03e-5，判定不變。
* AWAD、TunCLIP 只讀到摘要；所有「未找到先例」為有界搜尋。

## CLP-0 重現

```
git clone https://github.com/ZLHe0/VLM4TS.git VLM4TS && git -C VLM4TS checkout 0be0fc57112debc488b646202884547465d4a0fa
mkdir -p probe weights   # probe/ ← PR #76 waveform_probe/generator.py 與 results/waveform_probe_v1/{inputs,response_maps}.npz
curl -L -o weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt \
  https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt
python clp0/clp0_encode.py    # 約 30 s CPU；寫 tokens_eval.npz / tokens_fit.npz（sha256 見 clp0/LOCAL_TENSOR_HASHES.sha256）
python clp0/clp0_analyze.py   # 約 100 s CPU；寫 clp0_results.json
```
環境：torch 2.14.1、open_clip 3.3.0、matplotlib 3.11.2、scikit-learn 1.9.1、NumPy 2.4.6（encode 環境）。
