set -eu
umask 077
mkdir -p private
if [ ! -e private/key ]; then head -c32 /dev/urandom >private/key; fi
trap 'touch FAILED' ERR
rm -f FAILED DONE
pids=()
for i in 0 1 2 3 4; do
    RANK=$i bash run.sh generate.py >"$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
RANK=-1 bash run.sh generate.py
touch DONE
