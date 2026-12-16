# S12-X environment on kuo (source from S12_X/).
TAX="$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY"
export PYTHONPATH="$PWD/A:$TAX/pinned:$PWD/lib:$HOME/core2612/S7/code"
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" TMPDIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/cache_xdg"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$HOME/vlm4ts_repo/.venv_a0/bin/python"
