#!/bin/bash
# Second server: same image list digest, weights, arguments and seed. N-gram table on disk because host memory is small and shared; hard memory limit.
set -euo pipefail
D=$HOME/vlm-p1; IMG=docker.io/vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286; REV=4d35041fcd017a5608bd83bb65388757919d029c
podman rm -f vlm5-b >/dev/null 2>&1 || true; [ "${1:-start}" = stop ] && exit 0
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 7; }
podman run -d --name vlm5-b --device nvidia.com/gpu=all --security-opt label=disable --shm-size 4g --memory 14g --memory-swap 14g --cpus 6 -p 127.0.0.1:8013:8000 -v "$D/hub:/root/.cache/huggingface/hub" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 "$IMG" \
  Qwen/Qwen4-35B-A3B-FP8 --revision $REV --served-model-name qwen4-35b-a3b-fp8 --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 16384 --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --gpu-memory-utilization 0.93 --max-num-seqs 16 --max-num-batched-tokens 4096 --reasoning-parser qwen4 --limit-mm-per-prompt '{"image":1}' --seed 26011 \
  --engram-config '{"cpu_offload":false,"disk_offload":true}' >/dev/null
for i in $(seq 1 180); do
  curl -sf --noproxy '*' http://127.0.0.1:8013/v1/models >/dev/null 2>&1 && { echo "READY after $((i*10)) s"; curl -s --noproxy '*' http://127.0.0.1:8013/version; echo; exit 0; }
  podman ps --format '{{.Names}}' | grep -qx vlm5-b || { podman logs --tail 40 vlm5-b 2>&1 | cut -c1-300; echo CONTAINER_EXITED; exit 5; }; sleep 10
done; echo NOT_READY; exit 6
