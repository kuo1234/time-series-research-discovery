set -eo pipefail
cd "$HOME/vit_parallel2"
source code/env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/release2:$PWD/analysis:$PYTHONPATH" MALLOC_ARENA_MAX=2
exec ionice -c 3 nice -n 17 "$PY" -B -P -u "release2/$1.py" "${@:2}"
