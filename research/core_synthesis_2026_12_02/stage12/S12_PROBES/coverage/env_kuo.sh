# source from S12_PROBES_COV/S12_PROBES on kuo (GB10). Mirrors ../env.sh with the kuo venv.
set -eu
root="$(cd .. && pwd)"
p="$root/S12_PERIOD"
code="$root/S7_SRC_RERUN/code"
agents="$code/stage7/agents"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/cache"
export PYTHONPATH="$PWD:$p:$p/pinned:$code/stage4/harness:$agents/S7_P1:$agents/S7_P2:$agents/S7_P3"
py="$HOME/vlm4ts_repo/.venv_a0/bin/python"
awk '/MemAvailable:/{exit ($2 < 6291456)}' /proc/meminfo
