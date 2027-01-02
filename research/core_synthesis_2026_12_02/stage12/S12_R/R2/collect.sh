#!/bin/bash
# Run locally from R2 after launching the two detached shards.
set -euo pipefail
remote=explore_2612/S12_R2
connect() {
    ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 "$@" 2>/dev/null
}
wait_for() {
    local rc
    while true; do
        if connect "$1" "cd $remote && while [ ! -f '$2' ]; do
          if [ -f shard.status ] && ! grep -qx 0 shard.status; then tail -15 shard.log; exit 3; fi
          sleep 45
        done"; then return; else rc=$?; fi
        if [[ $rc != 255 ]]; then return "$rc"; fi
        sleep 20
    done
}
arm=${1:?G120 or G60}
case $arm in
    G120) job=primary ;;
    G60) job=evaluate ;;
    *) exit 2 ;;
esac
wait_for lab2 "$arm.done"
until sed -e 's@S4_BENCH/data/series/@full/points/@' -e "s@\\.npz@/$arm.npz@" lab2_files.txt |
    connect lab2 "cd $remote && tar cf - -T -" |
    connect lab "cd $remote && tar xf -"; do sleep 20; done
wait_for lab "$arm.done"
connect lab "cd $remote && (nohup setsid bash -c 'bash run.sh $job.py; echo \$? > $job.status' </dev/null >$job.log 2>&1 &)"
wait_for lab "$job.status"
connect lab "cd $remote && tail -12 $job.log && grep -qx 0 $job.status"
