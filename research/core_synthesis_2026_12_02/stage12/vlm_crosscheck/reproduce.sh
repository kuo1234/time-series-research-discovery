set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-python3}
sha256sum --quiet -c SHA256SUMS
"$py" -B test_rules.py
"$py" -B verify.py
sha256sum --quiet -c SHA256SUMS
