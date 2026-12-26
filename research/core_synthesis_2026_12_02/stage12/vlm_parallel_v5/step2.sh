W=$(cat ~/.vlm5_work); cd $W; set -a; . ./env.sh; set +a; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1; cd code
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo BUSY; exit 7; }
CUDA_VISIBLE_DEVICES= $PY -B long_split.py && $PY -B -c "import argparse,n0; n0.run(argparse.Namespace(stage='long'))" | tail -2
bash dev5.sh long align-loc far-loc; bash dev5.sh dev far-loc
export CUDA_VISIBLE_DEVICES=
for v in align-loc far-loc; do for s in long dev; do nice -n 19 $PY -B arms5.py $s $v 1 .5; done; done; echo STEP2_DONE
