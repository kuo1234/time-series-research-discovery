#!/bin/bash
# CPU only. Run from S12_PROBES on the kuo copy after the GPU controller exits.
source coverage/env_kuo.sh
export CUDA_VISIBLE_DEVICES=""
exec 9>coverage/analysis.lock
flock -n 9
trap 'echo "exit=$? $(date -Is)" >coverage/analysis.status' EXIT
grep -q '^exit=0 ' coverage/exit.status
(cd coverage && sha256sum --quiet -c gpu.sha256)
"$py" coverage/analyze.py
"$py" coverage/report.py
(cd coverage && sha256sum copies.csv common.csv repro.csv coverage.json REPORT_TABLES.md >outputs.sha256)
