set -eo pipefail
umask 077
cd "$HOME/vit_parallel1"
set -a
source "$N0_CONFIG"
set +a
export PYTHONPATH="$VWORK/code:$TRI" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
exec 9>private/n0.lock;flock 9
for stage in "$@";do
 until test -s "out/${stage}_input.json";do sleep 30;done
 echo WAIT_GPU "$stage"
 until test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader || echo busy)" && test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 20000000;do sleep 45;done
 nice -n 15 "$PY" -u code/frozen_n0.py "$stage"
done
