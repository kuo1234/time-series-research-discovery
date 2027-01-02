set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/cache" NUMBA_CACHE_DIR="$PWD/cache"
p="$PWD/../S12_PERIOD"
code="$PWD/../S7_SRC_RERUN/code"
agents="$code/stage7/agents"
export PYTHONPATH="$PWD/deps:$p:$p/pinned:$p/deps:$code/stage4/harness:$agents/S7_P1:$agents/S7_P2:$agents/S7_P3"
py="$PWD/../S7_SRC_RERUN/venv/bin/python"
awk '/MemAvailable:/{exit ($2 < 6291456)}' /proc/meminfo
