#!/bin/bash
# Speed and answer agreement of server settings on 500 already answered requests. Starts after the running batch has ended.
set -uo pipefail
W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a; export PORT=8013; cd "$W/p1"
until grep -q P1_EXIT "$W/logs/p1dev.log"; do sleep 10; done; sleep 20
docker ps --format '{{.Names}}' | grep -q vlm && { echo "another server is running"; echo BENCH_DONE; exit 7; }
trap 'bash "$W/serve5.sh" stop; echo BENCH_DONE' EXIT
for c in ${CONFIGS:-"16,4096,16" "16,16384,16" "32,16384,32" "64,32768,64"}; do set -- ${c//,/ }; n=b$1_$2; rm -rf "$W/private/$n"; mkdir "$W/private/$n"; cp -r "$W/private/x500/png" "$W/private/x500/requests.json" "$W/private/$n/"
  MAX_SEQS=$1 MAX_BATCHED=$2 UTIL=${UTIL:-0.60} bash "$W/serve5.sh" start | grep -E "READY|EXITED" && { echo "seqs $1 batched $2 workers $3"; nice "$PY" -B send1.py "$W/private/$n" 8013 "$3"; nvidia-smi --query-compute-apps=used_memory --format=csv,noheader; free -g | sed -n 2p; }
done
"$PY" -B - <<PY
import json,itertools
A={n:{r["body"]:r["answer"] for r in map(json.loads,open(f"$W/private/{n}/answers.jsonl"))} for n in ("b16_4096","b16_16384","b32_16384","b64_32768") if __import__("os").path.exists(f"$W/private/{n}/answers.jsonl")}
for a,b in itertools.combinations(A,2): print("agree",a,b,sum(A[a][k]==A[b].get(k) for k in A[a]),len(A[a]))
PY
