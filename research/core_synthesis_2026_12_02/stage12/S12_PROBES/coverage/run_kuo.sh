#!/bin/bash
# kuo: cd ~/explore_2612/S12_PROBES_COV/S12_PROBES && nohup setsid bash coverage/run_kuo.sh >coverage/run.log 2>&1 </dev/null &
source coverage/env_kuo.sh
exec 9>coverage/run.lock
flock -n 9
trap 'echo "exit=$? $(date -Is)" >coverage/exit.status' EXIT
"$py" -c 'import matplotlib, open_clip; assert matplotlib.__version__ == "3.10.7" and open_clip.__version__ == "3.2.0"'
"$py" "$p/test_visual.py"
"$py" coverage/test_cov.py
for tag in SP S60; do
    "$py" coverage/cov.py "$tag"
done
(cd coverage && sha256sum gpu_SP/*.npz gpu_S60/*.npz >gpu.sha256)
echo "GPU_DONE $(date -Is)"
