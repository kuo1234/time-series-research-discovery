#!/bin/bash
# U350 official scoring launcher for clip_context_v1 (adapted copy of the previous round's start_scoring.sh
# and start_hostB.sh). Run detached on the original machine AFTER `evaluate_u.py bundles` wrote READY:
#   cd "$WORK/code"; setsid nohup ./start_scoring_ctx.sh > "$WORK/logs/start_scoring.out" 2>&1 < /dev/null &
# Single host:  REMOTES unset or empty.
# Three hosts:  REMOTES="SSH_ALIAS_A:hostA:24 SSH_ALIAS_B:hostB:3" ORIG_SSH=<alias the remotes use to reach
#               this machine>. Remote layout reuses $HOME/s12-tsb-env/{venv,upstream}; this round's files go to
#               $HOME/s12-tsb-env/ctx1/{spec,bundles/U350,scores} so earlier bundles are never mixed in.
# Host ids written into outputs are neutral (orig, hostA, hostB). No real host names live in this file.
set -u
: "${WORK:?set WORK}"
set -a; . "$WORK/env.sh"; set +a
C="$WORK"/code
PRIV="$WORK"/private
E="$PRIV"/eval/U
B="$E"/bundles/U350
S="$E"/scores/U350
LOGS="$WORK"/logs
PROCS_ORIG=${PROCS_ORIG:-12}
REMOTES=${REMOTES:-}
RROOT='s12-tsb-env'
mkdir -p "$S/parts" "$LOGS"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOGS/scoring.log"; }
until [ -f "$B/READY" ]; do sleep 30; done
log "bundles READY $(head -1 "$B/READY")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

start_remote() {  # ssh_alias id procs
  local h=$1 id=$2 n=$3
  local R="$RROOT/ctx1"
  ssh -n -o BatchMode=yes "$h" "mkdir -p ~/$R/bundles/U350 ~/$R/scores ~/$R/spec" || return 1
  rsync -a "$C/tsb_score_ctx.py" "$C/tsb_protocol_ctx.json" "$TSB_SPEC/upstream.sha256" "$h:$R/spec/" &&
  rsync -a "$C/tsb_worker_ctx.py" "$h:$R/" &&
  rsync -a --exclude READY "$B/" "$h:$R/bundles/U350/" &&
  rsync -a "$B/READY" "$h:$R/bundles/U350/" || return 1
  # pinned upstream evaluator files must match upstream.sha256 on the remote too
  ssh -n -o BatchMode=yes "$h" "cd ~/$RROOT/upstream; sha256sum --quiet -c ~/$R/spec/upstream.sha256" \
    || { log "$id upstream digest mismatch"; return 1; }
  local want got
  want=$(ls "$B"/*.npz | wc -l)
  got=$(ssh -n -o BatchMode=yes "$h" "ls ~/$R/bundles/U350/*.npz | wc -l" | tail -1)
  [ "$want" = "$got" ] || { log "$id sync count $got != $want"; return 1; }
  mkdir -p "$E/synced/$id"; touch "$E/synced/$id/U350"
  local CL="ssh -o BatchMode=yes -o ConnectTimeout=20 $ORIG_SSH python3 $C/claim_u_ctx.py"
  ssh -n -o BatchMode=yes "$h" "cd ~/$R; PYTHONPATH=\$HOME/$RROOT/upstream:\$HOME/$R/spec setsid nohup nice -n 19 \
    ../venv/bin/python -B tsb_worker_ctx.py --host $id --procs $n --bundles \$HOME/$R/bundles/U350 \
    --out \$HOME/$R/scores --claim '$CL' --push '$ORIG_SSH:$S' > worker.out 2>&1 < /dev/null &"
  log "$id started procs=$n"
}

cd "$C"
PYTHONPATH="$TSB_SRC:$C" setsid nohup nice -n 5 "$PY" -B tsb_worker_ctx.py --host orig --procs "$PROCS_ORIG" \
  --bundles "$B" --out "$S" --claim "python3 $C/claim_u_ctx.py" > "$LOGS/worker_orig.out" 2>&1 < /dev/null &
log "orig started procs=$PROCS_ORIG"
for spec in $REMOTES; do
  IFS=: read -r alias id n <<< "$spec"
  : "${ORIG_SSH:?set ORIG_SSH when REMOTES is used}"
  ( start_remote "$alias" "$id" "$n" || log "$id not started" ) &
done
total=$(( $(ls "$B"/*.npz | wc -l) * ($(wc -l < "$B/settings.csv") - 1) ))
last=-1; still=0
while :; do
  n=$(ls "$S/parts" | grep -c '\.csv\.gz$')
  [ "$n" -ge "$total" ] && break
  if [ "$n" = "$last" ]; then still=$((still + 1)); else still=0; last=$n; fi
  [ $still -ge 45 ] && { log "STALLED parts=$n/$total"; break; }
  sleep 60
done
log "parts=$n/$total"
"$PY" -B "$C/merge_u_ctx.py" "$WORK" >> "$LOGS/scoring.log" 2>&1
for spec in $REMOTES; do
  IFS=: read -r alias id n <<< "$spec"
  mkdir -p "$E/hostlogs/$id"
  rsync -a "$alias:$RROOT/ctx1/scores/env_$id.json" "$alias:$RROOT/ctx1/scores/worker_$id.jsonl" \
    "$E/hostlogs/$id/" 2>>"$LOGS/scoring.log"
done
log "SCORING_END"
