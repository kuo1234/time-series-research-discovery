#!/bin/bash
# Invoke once after registration: bash p1/run_u.sh SHA256_OF_U_SUMS
set -euo pipefail
umask 077
W=$(cat ~/.vlm5_work)
cd "$W/p1"
set -a
. "$W/env.sh"
set +a
export PORT=8013 PYTHONPATH="$W/p1:$W/code:$TSB_SRC" PYTHONDONTWRITEBYTECODE=1
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cpu() { CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B "$@"; }
verify() {
  [[ "$1" =~ ^[a-f0-9]{64}$ ]]
  echo "$1  U_SUMS" | sha256sum -c -
  sha256sum -c U_SUMS
  cpu freeze1.py verify
  test "$(git -C "$TSB_SRC" rev-parse HEAD)" = 2d7471eb05d94061bdb5ffbbc38741201124e9e9
  git -C "$TSB_SRC" diff --quiet HEAD -- TSB_AD
}
id=
stop_ours() {
  if [[ -n "$id" ]]; then
    docker rm -f "$id" >/dev/null
    id=
  fi
}
trap 'c=$?; stop_ours; echo "U_EXIT $c $(date -u +%FT%TZ)"' EXIT
verify "$1"
if [[ "${2:-}" == verify ]]; then exit 0; fi
exec 9>"$W/logs/p1u.lock"
flock -n 9
check_server() {
  local active reserved
  active=$(docker ps --format '{{.Names}}')
  reserved=$(docker ps -a --filter 'name=^/vlm5-qwen4$' --format '{{.Names}}')
  [[ "$active" != *vlm* && -z "$reserved" ]] || { echo "Active VLM or reserved container name; stop here"; exit 7; }
}
check_server
cpu score_u.py begin
set -a
. ./serve.env
set +a
cpu flow.py plan u
check_server
bash "$W/serve5.sh" start
id=$(docker inspect --format '{{.Id}}' vlm5-qwen4)
cpu flow.py ask u q1
for s in retry center first micro; do
  cpu flow.py next u "$s"
  cpu flow.py ask u "$s"
done
stop_ours
verify "$1"
cpu score_u.py seal
verify "$1"
cpu score_u.py score
cpu summary_u.py
