#!/bin/bash
# DEV2 only. In an isolated workspace; no writes to the baseline or ViT workspaces.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VWORK="${VWORK:?missing first batch root}"
export MPLCONFIGDIR="$PWD/mpl" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PORT=8013 UTIL=.72 MAX_SEQS=64 MAX_BATCHED=32768 WORKERS=64
exec 9>dev2/dev.lock
flock -n 9
test -f dev2/M2/seal.json
test -f dev2/N0/seal.json
bash code/run.sh dev_views plan
if [[ "${1:-}" == plan ]]; then exit 0; fi
test "${1:-}" = send
test -f "$VWORK/GPU_OK"
test ! -e dev2/complete.json
active=$(docker ps --format '{{.Names}}')
gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ "$active" != *vlm* && -z "$gpu" ]]
image=vllm/vllm-openai:qwen4
revision=4d35041fcd017a5608bd83bb65388757919d029c
image_id=$(docker image inspect --format '{{.Id}}' "$image")
[[ "$image_id" == sha256:b20a53a612d5* ]]
lo=$(printf '%d.%d.%d.%d' 127 0 0 1)
args=(Qwen/Qwen4-35B-A3B-FP8 --revision "$revision" --served-model-name qwen4-35b-a3b-fp8
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 16384
  --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8
  --gpu-memory-utilization "$UTIL" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$MAX_BATCHED"
  --reasoning-parser qwen4 --limit-mm-per-prompt '{"image":1}' --seed 26011)
printf '%s\n' "$image_id" "${args[@]}" > dev2/server_args.txt
id=
cleanup() {
  status=$?
  if [[ -n "$id" ]]; then
    docker logs --tail 80 "$id" > dev2/server_tail.log 2>&1 || true
    docker rm -f "$id" >/dev/null
  fi
  echo "DEV2_EXIT $status $(date -u +%FT%TZ)"
}
trap cleanup EXIT
id=$(docker run -d --name vlm-local2-dev --gpus all --ipc=host -p "$lo:$PORT:8000" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 "$image_id" "${args[@]}")
curl --fail --silent --show-error --retry 360 --retry-connrefused --retry-delay 5 --retry-max-time 1800 \
  --noproxy '*' --max-redirs 0 "http://$lo:$PORT/v1/models" >dev2/models.json
test "$(docker inspect --format '{{.State.Running}}' "$id")" = true
bash code/run.sh dev_views send
bash code/run.sh dev_evaluate
