#!/usr/bin/env bash
# Run from the trusted night14 directory, sharing the historical GPU and VP4 locks.
set -eo pipefail
umask 077
cd ../vit_parallel4
source code/env.sh
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_CACHE_DISABLE=1
export ENGINE="$M/code"
weights=("$HOME"/.cache/huggingface/hub/models--timm--vit_base_patch16_plus_clip_240.laion400m_e31/snapshots/*/open_clip_model.safetensors)
test "${#weights[@]}" = 1
export WEIGHTS="${weights[0]}"
exec python3 -I post/budget.py 1 12 ionice -c3 nice -n18 \
    flock -n ../night16_all870/gpu.lock "$PY" -PBu ../night21/"$@"
