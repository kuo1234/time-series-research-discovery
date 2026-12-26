#!/bin/bash
# Whole confirmation in one detached process: run_confirm.sh. Safe to call again after an interruption.
set -euo pipefail
umask 077
: "${VWORK:?}" "${M2_ROOT:?}" "${PRIOR:?}" "${FREEZE_SHA256:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/mpl" PORT=8013 UTIL=.72 MAX_SEQS=64 MAX_BATCHED=32768 WORKERS=64
exec 9>launcher.lock
flock -n 9
id=
cleanup() {
  status=$?
  if [[ -n "$id" ]]; then
    docker logs --tail 80 "$id" > "server_tail.$(date +%s).log" 2>&1 || true
    docker rm -f "$id" >/dev/null
  fi
  echo "CONFIRM_EXIT $status $(date -u +%FT%TZ)"
}
trap cleanup EXIT
idle() {
  test -f "$VWORK/GPU_OK"
  [[ "$(docker ps --format '{{.Names}}')" != *vlm* && -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
}
echo "CONFIRM_START $(date -u +%FT%TZ)"
bash code/run.sh confirm verify
bash code/run.sh confirm generate
idle
(
  set -a
  . "$VWORK/env.sh"
  set +a
  export PYTHONPATH="$PWD/code:$VWORK/p1:$VWORK/code:$TSB_SRC" GPU_FRAC=.08 HF_HUB_OFFLINE=1
  export TORCH_HOME="$PWD/torch" CUDA_CACHE_PATH="$PWD/cuda"
  exec nice -n 19 "$PY" -B code/confirm.py encode
)
if [[ "${1:-}" == encode ]]; then exit 0; fi
idle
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
printf '%s\n' "$image_id" "${args[@]}" > server_args.txt
id=$(docker run -d --name vlm-local2-confirm --gpus all --ipc=host -p "$lo:$PORT:8000" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 "$image_id" "${args[@]}")
mkdir -p dev2
bash code/run.sh ready "$id" "$PORT"
bash code/run.sh confirm send
docker rm -f "$id" >/dev/null
id=
bash code/run.sh confirm score
