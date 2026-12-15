#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
"$py" test_probes.py
"$py" probes.py decide
sha256sum design.json decisions.json ranges/*.npy >decisions.sha256
"$py" probes.py cpu
sha256sum cpu/*.npz >cpu.sha256
echo CPU_DONE
