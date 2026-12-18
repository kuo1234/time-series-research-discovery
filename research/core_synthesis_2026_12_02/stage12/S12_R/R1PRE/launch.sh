#!/bin/bash
set -eu
cd "$(dirname "$0")"
host=$1
run=$2
[[ $host =~ ^(lab|kuo|lab2)$ && $run =~ ^stress[0-9]+$ ]]
opts=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 -o ServerAliveCountMax=3)
dir=explore_2612/S12_R1PRE
if [[ -n ${3:-} ]]; then
    [[ $3 =~ ^stress[0-9]+$ ]]
    until ssh "${opts[@]}" "$host" "timeout 3600 bash -c 'until test -s $dir/$3/status; do sleep 10; done'"; do
        sleep 15
    done
fi
ssh "${opts[@]}" "$host" "test ! -e $dir/$run"
scp "${opts[@]}" stress.{sh,py} score_new.py windows.py ../../S12_FUSE/V/{run_part_v,cost_trial}.py \
    ../../S12_X/{A/xlib,A/a_eval,A/evalx,B/b_run}.py \
    ../../../stage7/agents/S7_P1/{encode_s7_tokens,token_cache_format}.py "$host:$dir/"
ssh "${opts[@]}" "$host" "nohup setsid bash $dir/stress.sh $host $run >$dir/$run.log 2>&1 </dev/null &"
until ssh "${opts[@]}" "$host" "timeout 3600 bash -c 'until test -s $dir/$run/status; do sleep 10; done'"; do
    sleep 15
done
ssh "${opts[@]}" "$host" "cat $dir/$run/status $dir/$run.log; exit \$(cat $dir/$run/status)"
