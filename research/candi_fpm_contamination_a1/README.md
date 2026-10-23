# research/candi_fpm_contamination_a1 — Issue #5（Research Candidate A1）

問題：官方 CANDI 的 False Positive Mining（FPM）把真異常選進 SANA 更新資料後，相對於 clean-selection 反事實，是否造成**可歸因且有實質幅度**的偵測退化？本輪只做 Stage 0–2；Stage 3 需要另開 issue。

- Stage 0：`PRIOR_ART_MATRIX.md`
- 官方版本與執行環境：`OFFICIAL_REPRODUCTION_AUDIT.md`
- 凍結的協定與門檻：`PROTOCOL_AND_FREEZE.md`、`config.json`
- ledger 格式：`MUTATION_LEDGER_SCHEMA.md`
- 程式：`src/harness.py`（官方 operator、可替換的選取 policy）、`src/run_grid.py`、`src/evaluate.py`；`tests/test_evaluator.py`
- Backend 修改：`PROTOCOL_AMENDMENT_1.md`（CPU → kuo GB10，其餘不變）
- 結果與 final gate：`RESULTS_AND_FAILURE_CASES.md`、`FINAL_GATE.md`；**verdict `CONTAMINATION_BUT_NO_MATERIAL_HARM`（STOP）**
- 結果檔：`results/gate.json`、`results/rows.json`、`results/ledger_manifest.json`、`results/data_manifest.json`

重現：
```
git clone https://github.com/kimanki/CANDI && (cd CANDI && git checkout 28c9679e503832f59e351208cde63657fcb51cad)
pip install torch(cpu) yacs scikit-learn scipy tqdm reformer_pytorch==1.4.4
CANDI_ROOT=$PWD/CANDI python tests/test_evaluator.py
A1_DEVICE=cuda python src/run_grid.py --candi-root CANDI --runs runs --jobs 3   # GB10；CPU 則不設 A1_DEVICE
python src/evaluate.py --candi-root CANDI --runs runs --out results
```
第三方程式碼與資料不入庫；hash 記錄在 `results/data_manifest.json`。
