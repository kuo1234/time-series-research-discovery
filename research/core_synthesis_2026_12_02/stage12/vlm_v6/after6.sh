W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=; cd "$W/code"
until grep -q EXPLORE_EXIT "$W/logs/explore6.log"; do sleep 10; done
$PY -B fixed6.py
nice -n 19 $PY -B compose6.py mix far; nice -n 19 $PY -B compose6.py mix outbox; nice -n 19 $PY -B compose6.py long far
nice -n 19 $PY -B compose6.py mix far grid; nice -n 19 $PY -B compose6.py mix far overlay; echo AFTER_DONE
