# I102｜重放步驟

CPU only、0 encode。在 `kuo` 上，用 `~/vlm4ts_phase_r/venv`（torch 2.13、numpy、pandas、scipy、matplotlib）執行。上游 VLM4TS 原始碼路徑預設為 `~/vlm4ts_repo/src`，可用 `TEA_VLM4TS_SRC` 覆寫；只匯入 `multi_scale_aggregation`／`patch_scale`／`harmonic_aggregation`，不載入權重。

```sh
cd research/i102_temporal_evidence_attribution_2026_12_01/code
# 1. per-window factorial（6 base，2 個行程各 9 threads，約 13 分鐘）
python tea_run.py ~/i96_r1/p1/run <out>/factorial --bases AR2_202612010001 SEAS_202612010001 RWS_202612010001
python tea_run.py ~/i96_r1/p1/run <out>/factorial --bases AR2_202612010002 SEAS_202612010002 RWS_202612010002
# 2. Phase 1（數秒）
python tea_attr.py <out>/factorial ~/i96_r1/p1/scoring_final/meta <out>/phase1
python tea_summary.py <out>/phase1/rows.csv.gz <out>/phase1
# 3. Phase 2（約 1 分鐘）
python tea_eval.py <out>/factorial ~/i96_r1/p1/scoring_final/meta ~/i96_r1/numeric/scores <out>/phase2
python tea_budget.py <out>/phase2 ~/i96_r1/p1/scoring_final/meta
python tea_paired.py <out>/phase2
python tea_figure.py <results>
# 測試（parity 需 cache；無 cache 時跳過 2 項）
TEA_P1_RUN=~/i96_r1/p1/run python -m pytest -q ../tests      # 6 passed
```

- 步驟 1 的輸出已提交在 `results/factorial/`（雜湊見各 `log_*.json`），所以步驟 2–3 可以直接從 repo 重跑，不需 12 GB token cache。
- Phase 2 另外需要 `~/i96_r1/numeric/scores/<base>.npz`（`NUM_diff1`）；6 個檔案的 SHA-256 列在 [MANIFEST.sha256](MANIFEST.sha256) 的註解中。
- `tea_core.py` 透過相對路徑匯入 `../i96_r1_temporal_refinement_2026_11_27/code`（main `3d2465b`），可用 `TEA_I96_CODE` 覆寫。

## I1（固定 renderer 介入，Owner 授權；需 GPU）

```sh
W=$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt
python tea_i1_encode.py ~/i96_r1/p1/run "$W" <out>/i1                  # 2,289 張；已完成條件不重編；ledger.jsonl 記帳
python tea_i1_run.py ~/i96_r1/p1/run <out>/i1 <out>/i1fact              # CPU，約 2 分鐘
python tea_i1_attr.py <out>/factorial <out>/i1fact ~/i96_r1/p1/scoring_final/meta <out>/i1attr
```

`results/i1/factorial/` 已提交（15 MB，雜湊見 `log_*.json`），所以 `tea_i1_attr.py` 可直接從 repo 重跑。token 檔（1.8 GB）留在 `kuo:~/i102/out/i1/tokens`，逐檔雜湊見 `results/i1/ledger.jsonl`。
