# I96 P1｜重放與保存

執行主機 `kuo`；工作目錄 `~/i96_r1/p1`，原資料／版本位於 `~/i96_r1/{stageA,code_v5}`。本次已封存的 `run/` 可直接重放 scoring 和 eval。`run/tokens/*.npz` 是本批 float32 inference tokens；逐條 hash 同 [cache manifest](results/cache_manifest.json)。`scoring_final/grids/` 保存 token-grid 和 eligibility-masked gaps；`scoring_final/scores/` 保存 8 臂 stitched scores。兩者都留在主機，Git 只放 manifest 和表格。

```sh
# 從 Git 複製 reviews/p1/code/ 和 PROTOCOL.md 至工作目錄後：
source ~/vlm4ts_phase_r/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=$HOME/i96_r1
cd "$R/p1"
I96_CODE="$R/code_v5" python -m pytest -q code/test_p1_match.py
python code/p1_eval.py --self-test --code-dir "$R/code_v5"
python code/p1_score.py "$R/stageA" run scoring_replay
python code/p1_eval.py scoring_replay tables_replay --code-dir "$R/code_v5"
python code/p1_audit.py run scoring_replay tables_replay
```

在**另有重編授權且現存 cache 不可用**時，可從 scratch 重建。同一 `run/` 不重編已送出的條件；`attempts.jsonl` 在每次送出及完成後記錄 105 張，首筆同時是 smoke。重放不需執行下列兩行：

```sh
W=$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt
python code/p1_cache.py freeze "$R/stageA" "$W" PROTOCOL.md run
python code/p1_cache.py encode "$R/stageA" "$W" PROTOCOL.md run
```

真實標籤的原 annotation ID 切片重放見 [LABEL_FOLLOWUP.md](label_followup/LABEL_FOLLOWUP.md)。原主研究的 `MANIFEST.sha256` 對應歷史提交 `94d6475`；P0 檔案對應 `539aa75`。目前的 [P0/P1 SHA-256 清單](../REVIEW_MANIFEST.sha256) 從 study 目錄使用 `shasum -a 256 -c reviews/REVIEW_MANIFEST.sha256` 檢查。
