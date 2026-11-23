# Cross-Paradigm TSAD Discovery Lab

> **SHARED DRAFT / EXPLORATORY / NOT A METHOD CLAIM**
>
> Owner task: [Issue #89](https://github.com/kuo1234/time-series-research-discovery/issues/89). Base: `main` after merging PR #76/#77/#78/#80/#81/#82/#83/#85.
>
> 本目錄是共用的研究工作區，不代表任何候選已具備論文原創性、經外部確認或可部署。

## Objective

從時序、訊號處理、Few-Shot／FSOD、連續時間模型、因果/不變性、wavelet/time-frequency 等跨範式研究中，辨識 TSAD 的**尚未解決失效機制**與可測試的新資訊。研究問題、候選模型與驗證路線允許依閱讀/反例調整，不預設要保留 ViT4TS。

## Existing evidence is a constraint, not a universal stop

- PR #76/#77/#78/#80/#81/#82/#83/#85 的原始紀錄現位於 `main` 的獨立 `research/` 目錄。請回溯原始協定、分數與限制，避免只複述結論。
- [#88](https://github.com/kuo1234/time-series-research-discovery/issues/88) / [Draft PR #87](https://github.com/kuo1234/time-series-research-discovery/pull/87) 做證據勘誤與論文素材稽核；**它們不在本分支修改**。
- 局部異常資訊讀出、渲染/patch 時間尺度、簡單 numeric baseline、標籤與評估器敏感性、Domain/generalization 是高價值已知缺口，但不是完整的候選範圍。

## Start here

1. **Literature index**：先匯入可存取的公開論文與 repo 既有引用。Owner 的本地 PDF 書庫**尚未連接或提供路徑**，請標記 `LOCAL_LIBRARY_NOT_YET_ACCESSIBLE`，取得路徑後再做批量索引/去重。請勿提交整份有著作權的 PDF。
2. **Failure-mode × mechanism matrix**：記錄既有問題、為何目前方法無法解決、其他領域哪種機制可能提供新的歸納偏置、反例、匹配的簡單基線。
3. **Candidate notes**：每個候選獨立提供 title、problem, mechanism, sources, closest prior art, falsifiable prediction, controls, expected domain, novelty risk, decision status；不要只把方法名相加。
4. **Smallest useful test**：針對高信號候選選擇 read-only artifact check、數學反例、合成資料、小 pilot；實驗前固定最重要比較規則，避免反覆使用同一批已曝光標籤聲稱獨立確認。
5. **Adversarial review**：新發現與負面結果都保存；依實驗範圍更新 hypothesis status，留下 owner 的 GO/NO-GO 決策點。

## Recommended working layout (extend when justified)

- `literature/` — indexed papers, reading depth, source provenance, prior-art collision.
- `hypotheses/` — failure-mode × mechanism map and separate candidate cards.
- `experiments/` — scoped protocols, scripts, manifests, results, reproducibility notes.
- `reviews/` — independent challenge, decision log, boundary-of-claim notes.

These directories are optional; do not create empty filler artifacts.

## Shared-PR collaboration contract

- All agents contribute to **this one shared Draft PR**; avoid PR proliferation.
- Fetch latest remote HEAD before every round; work in distinct paths where possible and integrate serially if touching this README.
- Append-only for sealed protocols, raw results, data hashes and historical negative results; never force-push or overwrite someone else's changes.
- Separate **SUPPORTED / EXPLORATORY / HYPOTHESIS / UNREAD / NOT_VERIFIED** explicitly.
- Do not adopt "stop all method work" as an Owner decision: analysis-only thesis is a fallback, not a mandatory pivot.
- Update Issue #89 with links, HEAD and actionable findings after each completed discovery round.

## Current checkpoint — 2026-11-23

- `STATE: SCAFFOLD_ONLY`
- New study performed in this PR: **none**.
- Local paper library: `LOCAL_LIBRARY_NOT_YET_ACCESSIBLE`.
- Candidate selection and actual experiments: **pending future contributions on this shared branch**.
