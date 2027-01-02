set -euo pipefail
cd "$HOME/vit_parallel3"
source code/env.sh
export CUDA_VISIBLE_DEVICES=''
exec nice -n 13 "$PY" -u "code/$1.py" "${@:2}"
