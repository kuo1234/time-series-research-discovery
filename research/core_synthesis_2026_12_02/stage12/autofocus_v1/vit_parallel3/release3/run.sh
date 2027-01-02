set -eo pipefail
umask 077
source code/env.sh
export PYTHONPATH="$PWD/release3:$PWD/extra:$PWD/post:$PYTHONPATH" CUDA_VISIBLE_DEVICES=''
nice -n 15 "$PY" -B -P post/budget.py "$1" 8 "$PY" -u -B -P "release3/$2.py" "${@:3}"
