#!/bin/bash
set -euo pipefail
umask 077
exec 9>private/server.lock
flock -n 9
test ! -e private/answers.json
"$PY" -B ask_h.py "$1"
mapfile -t args < private/args
test "${args[0]}" = "$IMAGE"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -z "$(docker ps --filter name=vlm -q)"
lo=$(printf '%d.%d.%d.%d' 127 0 0 1)
id=
cleanup() {
  if [[ -n "$id" ]]; then
    docker logs --tail 80 "$id" > private/service.log 2>&1 || true
    docker rm -f "$id" >/dev/null
  fi
  date -u +%s > private/gpu_end
}
trap cleanup EXIT
date -u +%s > private/gpu_start
id=$(docker run -d --gpus all --shm-size=8g --name vlm-rel4-private-h -p "$lo::8000" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_MODULES_CACHE=/work/modules \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -e VLLM_NO_USAGE_STATS=1 \
  -e DO_NOT_TRACK=1 -e OMP_NUM_THREADS=1 --entrypoint nice "$IMAGE" -n 19 vllm serve "${args[@]:1}")
port=$(docker port "$id" 8000/tcp | cut -d: -f2)
"$PY" -B ask_h.py ready "$id" "$port"
echo 'ready: model metadata checked'
"$PY" -B ask_h.py send "$1" "$port"
