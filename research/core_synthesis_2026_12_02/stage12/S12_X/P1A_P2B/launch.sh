#!/bin/bash
set -eu
cd "$(dirname "$0")"
trap 'echo $? >exit.status' EXIT
until [[ $(stat -c%s S12_PERIOD/model.pt 2>/dev/null || true) == 833559975 ]]; do sleep 15; done
s=$PWD/S7_SRC_RERUN
ln -sfn "$s/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12" "$s/venv/bin/python"
sed -i "s|^home = .*|home = $s/python/cpython-3.12.16-linux-x86_64-gnu/bin|" "$s/venv/pyvenv.cfg"
bash run.sh
