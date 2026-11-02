#!/usr/bin/env bash
# E-EXPAND continuation after Amendment 3 (performance-only cached median). Reuses the data, renders and the P scores
# of job 0490af2e (uncached upstream path). Gates: PARITY (cached) vs Phase R <= 1e-4, EQUIV (cached vs saved
# uncached P scores, 5 series, max|d| <= 1e-6). Then X scoring, baselines, TSFMs, metrics. One-shot (own claim file).
set -euo pipefail
RUN=${RUN:?}; EXS=${EXS:?}; E=$RUN/e_expand; OUT=$E/out; CO=$E/VLM4TS; LOG=$E/logs
test ! -e "$RUN/e_expand.continue.claim" || { echo "EX_CONTINUE_ALREADY_RUN"; exit 2; }
date -u +%FT%TZ > "$RUN/e_expand.continue.claim"
unset EX_LIMIT EX_GROUPS; export EX_TSFM_CAP_S=21600 EX_CACHED_MEDIAN=1
START=$(date +%s); source "$RUN/venv/bin/activate"
test "$(ls $OUT/scores/P | wc -l)" = "247" || { echo "EX_TECH_FAIL P scores incomplete"; exit 7; }
test ! -e "$OUT/scores/X" || test "$(ls $OUT/scores/X | wc -l)" = "0" || { echo "unexpected X scores"; exit 7; }
python "$EXS/ex_score.py" "$RUN" "$CO" "$E/parity_cached" PARITY > "$LOG/score_PARITY_cached.log" 2>&1 || { echo "EX_TECH_FAIL parity cached"; exit 7; }
python "$EXS/ex_score.py" "$RUN" "$CO" "$E/equiv" EQUIV > "$LOG/score_EQUIV.log" 2>&1 || { echo "EX_TECH_FAIL equiv"; tail -8 "$LOG/score_EQUIV.log"; exit 7; }
python "$EXS/ex_score.py" "$RUN" "$CO" "$OUT" X > "$LOG/score_X.log" 2>&1 || { echo "EX_TECH_FAIL score X"; tail -3 "$LOG/score_X.log"; exit 7; }
for G in P X; do python "$EXS/ex_baselines.py" "$RUN" "$OUT" "$G" > "$LOG/baselines_$G.log" 2>&1; done
source "$RUN/venv_chronos/bin/activate"
for G in P X; do python "$EXS/ex_tsfm.py" "$RUN" "$OUT" "$G" CHRONOS > "$LOG/chronos_$G.log" 2>&1 || echo "CHRONOS_FAILED $G"; done
source "$RUN/venv_timesfm/bin/activate"
for G in P X; do python "$EXS/ex_tsfm.py" "$RUN" "$OUT" "$G" TIMESFM > "$LOG/timesfm_$G.log" 2>&1 || echo "TIMESFM_FAILED $G"; done
source "$RUN/venv/bin/activate"
python "$EXS/ex_metrics.py" "$RUN" "$OUT" > "$LOG/metrics.log" 2>&1
END=$(date +%s); echo "{\"wall_s_continue\": $((END-START))}" > "$OUT/wall.json"
tail -20 "$LOG/metrics.log"
