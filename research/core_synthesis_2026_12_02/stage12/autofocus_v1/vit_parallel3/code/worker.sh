set -euo pipefail
umask 077
cd "$HOME/vit_parallel3"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore PYTHONPATH="$PWD/code:$HOME/s12-tsb-env/upstream"
exec nice -n 16 "$HOME/s12-tsb-env/venv/bin/python" -u "code/$1.py" "${@:2}"
