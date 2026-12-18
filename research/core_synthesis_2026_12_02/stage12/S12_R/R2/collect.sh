#!/bin/bash
# On lab: nohup setsid bash collect.sh </dev/null >collect.log 2>&1 &
set -euo pipefail
cd "$HOME/explore_2612/S12_R2"
exec 9>collect.lock
flock -n 9 || exit 75
echo "$$" >collect.pid
echo RUNNING >collect.status
current=
finish() {
    rc=$?
    if [[ -n $current ]]; then echo "$rc" >"$current.status"; fi
    echo "$rc" >collect.status
    date -Is
    echo "exit=$rc step=${current:-complete}"
}
trap finish EXIT
trap 'exit 143' TERM
step() {
    current=$1
    shift
    echo "$(date -Is) $current"
    echo RUNNING >"$current.status"
    "$@" >"$current.log" 2>&1
    echo 0 >"$current.status"
    current=
}
remote() {
    ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 \
        -o ServerAliveCountMax=3 lab2 "cd ~/explore_2612/S12_R2 && $1"
}
wait_both() {
    local arm=$1
    while [[ ! -f "$arm.done" ]]; do
        if [[ -f shard.status ]] || ! kill -0 671080 2>/dev/null; then
            tail -15 shard.log
            return 3
        fi
        sleep 45
    done
    grep -qx ok "$arm.done"
    echo "$(date -Is) lab $arm ready"
    remote "while [ ! -f $arm.done ]; do
        if [ -f shard.status ] || ! kill -0 2981267 2>/dev/null; then tail -15 shard.log; exit 3; fi
        sleep 45
    done; grep -qx ok $arm.done"
    echo "$(date -Is) lab2 $arm ready"
}
pull() {
    local arm=$1
    sed -e 's@S4_BENCH/data/series/@full/points/@' -e "s@\\.npz@/$arm.npz@" lab2_files.txt >"$arm.files"
    [[ $(wc -l <"$arm.files") == 193 ]]
    remote 'tar cf - -T -' <"$arm.files" | tar xvf -
    [[ $(find full/points -name "$arm.npz" -type f | wc -l) == 450 ]]
}
step preflight bash run.sh test_identity.py
for arm in G120 G60; do
    step "wait_$arm" wait_both "$arm"
    step "pull_$arm" pull "$arm"
    step "verify_$arm" bash run.sh verify_shard.py "$arm"
    if [[ $arm == G120 ]]; then
        step primary bash run.sh primary.py
    else
        step evaluate bash run.sh evaluate.py
        step package bash run.sh package.py
    fi
done
