#!/bin/bash
# From isolated DEV root. One dedicated offline container; never remove another run.
set -euo pipefail
umask 077
exec 9>private/model.lock
flock -n 9
: "${PY:?}" "${VWORK:?}" "${QUEUE_PIN:?}"
test -f "$VWORK/GPU_OK"
test ! -e private/predictions.json
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum private/args | cut -d' ' -f1)" = 0a51fcedbcc6216eb2f915fa93ef81e4713932161a8fc49f036e1e5860a0b6f2
mapfile -t args < private/args
port=18036
addr=$(printf '%d.%d.%d.%d' 127 0 0 1)
mkdir -p dev2
date -u -Iseconds
id=$(docker run -d --pull=never --name rel1-dev-local --gpus all --ipc=host -p "$addr:$port:8000" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 "${args[@]}")
cleanup() {
  docker logs --tail 60 "$id" > "private/server-$(date +%s).log" 2>&1 || true
  docker rm -f "$id" >/dev/null
  date -u -Iseconds
}
trap cleanup EXIT
"$PY" -B code/ready.py "$id" "$port"
"$PY" -B code/rel1_send.py send "$QUEUE_PIN" "$port"
