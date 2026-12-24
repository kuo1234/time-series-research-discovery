#!/bin/bash
# Local vLLM server for the VLM line (vlm_parallel_v1).  Copied from the previous round's vlm_serve.sh:
# same image and pinned model snapshot, offline hub, published on the IPv4 loopback only, one image per prompt, seed 26011,
# no speculative decoding (no --speculative-config).  Thinking is switched off per request
# (chat_template_kwargs.enable_thinking=false) by ask_local.py.
#   serve.sh start   -> starts container vlm1-qwen4, writes $VWORK/logs/serve_args.txt, waits for /v1/models
#   serve.sh stop    -> removes the container
# Refuses to start unless $VWORK/GPU_OK exists.
set -euo pipefail
: "${VWORK:?source env.sh first}"
NAME=vlm1-qwen4
IMG=vllm/vllm-openai:qwen4
IMG_ID=b20a53a612d5
REV=4d35041fcd017a5608bd83bb65388757919d029c
PORT=${PORT:-8000}
LO=$(printf '%d.%d.%d.%d' 127 0 0 1)      # IPv4 loopback, composed (no address literal in the source)
UTIL=${UTIL:-0.75}
MAX_SEQS=${MAX_SEQS:-16}
MAX_BATCHED=${MAX_BATCHED:-4096}
LOG=$VWORK/logs
mkdir -p "$LOG"
case "${1:-}" in
stop)
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  echo "STOPPED $NAME"; exit 0 ;;
start) ;;
*) echo "usage: serve.sh start|stop" >&2; exit 2 ;;
esac
[ -e "$VWORK/GPU_OK" ] || { echo "NO_GPU_OK: refusing to start vLLM" >&2; exit 3; }
got=$(docker image inspect --format '{{.Id}}' "$IMG")
case "$got" in sha256:$IMG_ID*) ;; *) echo "IMAGE_MISMATCH $got" >&2; exit 4 ;; esac
docker rm -f "$NAME" >/dev/null 2>&1 || true
args=(Qwen/Qwen4-35B-A3B-FP8 --revision "$REV" --served-model-name qwen4-35b-a3b-fp8
      --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 16384
      --disable-flashinfer-autotune --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8
      --gpu-memory-utilization "$UTIL" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$MAX_BATCHED"
      --reasoning-parser qwen4 --limit-mm-per-prompt '{"image":1}' --seed 26011)
docker run -d --name "$NAME" --gpus all --ipc=host -p "$LO:$PORT:8000" \
  -v "$HOME/.cache/huggingface:~V1~sroot/.cache/huggingface" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  "$IMG" "${args[@]}" >/dev/null
printf '%s\n' "$got" "$IMG" "$REV" "UTIL=$UTIL" "SPEC_DEC=0" "MAX_SEQS=$MAX_SEQS" "MAX_BATCHED=$MAX_BATCHED" \
  "${args[@]}" > "$LOG/serve_args.txt"
echo "STARTED $NAME; waiting for http://\$LO:$PORT/v1/models"
for i in $(seq 1 360); do
  if curl -sf --noproxy '*' --max-redirs 0 "http://$LO:$PORT/v1/models" > "$LOG/serve_models.json" 2>/dev/null; then
    curl -sf --noproxy '*' --max-redirs 0 "http://$LO:$PORT/version" > "$LOG/vllm_version.json" || true
    echo "READY after $((i * 10)) s"; cat "$LOG/vllm_version.json"; echo; exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    docker logs --tail 50 "$NAME" > "$LOG/serve_fail.log" 2>&1 || true
    echo "CONTAINER_EXITED (see logs/serve_fail.log)" >&2; exit 5
  fi
  sleep 10
done
echo "NOT_READY after 3600 s" >&2; exit 6
