#!/bin/bash
# Call only after launch.sh reports success. Destination is outside git.
set -eu
host=$1
run=$2
dest=$3/$host
[[ $host =~ ^(lab|kuo|lab2)$ && $run =~ ^stress[0-9]+$ ]]
dir=explore_2612/S12_R1PRE
mkdir -p "$dest/output"
opts=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 -o ServerAliveCountMax=3)
scp "${opts[@]}" "$host:$dir/$run/"{hardware,resources,time,status} "$dest/"
test "$(cat "$dest/status")" = 0
scp "${opts[@]}" "$host:$dir/$run.log" "$dest/log"
scp "${opts[@]}" "$host:$dir/$run/output/"{2.npz,manifest.json} "$dest/output/"
