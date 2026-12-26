set -eo pipefail
cd "$HOME/vit_parallel1"
source code/env.sh
export CUDA_VISIBLE_DEVICES=''
exec nice -n 12 "$PY" -u code/"$1".py "${@:2}"
