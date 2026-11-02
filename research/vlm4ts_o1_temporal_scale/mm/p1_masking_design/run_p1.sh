#!/usr/bin/env bash
# P1 one-shot GPU run on ssh:kuo (owner grant 2026-11-02 "都跑 上kuo"). Encode cap 45,000. 0 API, no new data.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); E=$WD/p1e; OUT=$WD/out; mkdir -p "$E/VLM4TS/data" "$OUT"
source "$RUN/venv/bin/activate"
sha256sum mm_common.py mm_score.py mmx_score.py p1_gen.py p1_prepare.py p1_raw.py p1_metrics.py P1_DESIGN.md > "$OUT/SHA256SUMS"
python test_p1_gen.py > "$OUT/test.log"
python p1_prepare.py "$E" > "$OUT/prepare.log"
cp -r "$RUN/VLM4TS/src" "$E/VLM4TS/src"; cp -r "$E/data/raw" "$E/VLM4TS/data/raw"
pids=(); for D in SYNP1_TT SYNP1_RG SYNP1_OU; do (cd "$E/VLM4TS/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$OUT/pre_$D.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
python - "$E" <<'PY'
import sys, pathlib, numpy as np
n = sum(np.load(p, mmap_mode="r").shape[0] for p in pathlib.Path(sys.argv[1], "VLM4TS", "results").glob("*/*/*_line_img.npy"))
print("windows", n); sys.exit(0 if n == 42195 else 4)
PY
python mmx_score.py "$RUN" "$E/VLM4TS/results" "$E/jobs.json" "$OUT" 45000 p1_masking > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python p1_raw.py "$E" "$OUT" > "$OUT/raw.log" 2>&1 || { tail -20 "$OUT/raw.log"; exit 8; }
python p1_metrics.py "$RUN" "$E" "$OUT" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 9; }
cp "$E/gen/manifest.json" "$OUT/p1_manifest.json"
tar czf p1_out.tgz -C "$WD" --exclude='out/scores' --exclude='out/raw' out; ls -lh p1_out.tgz
mkdir -p "$RUN/p1_masking"; cp -r "$OUT/scores" "$OUT/raw" "$RUN/p1_masking/"; rm -rf "$E/VLM4TS/results"
cat "$OUT/metrics.log" | tail -12
