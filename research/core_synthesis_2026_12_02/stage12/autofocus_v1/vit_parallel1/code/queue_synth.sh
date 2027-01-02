set -euo pipefail
umask 077
cd "$HOME/vit_parallel1"
stage=$1
[[ "$stage" == DEV || "$stage" == CHECK || "$stage" == SHIFT ]]
step=maps
trap 'echo "FAILED $stage $step $(date -u +%FT%TZ)"' ERR
if [[ "$stage" != DEV ]]; then
 until [[ -s private/gpu/$stage.json ]]; do sleep 30;done
 bash code/run.sh receive "$stage"
fi
step=n0
until [[ -s private/$stage/n0/seal.json ]];do
 if ! tmux has-session -t vp1n0 2>/dev/null && [[ ! -s private/$stage/n0/seal.json ]];then echo "BLOCKED N0 $stage";exit 1;fi
 sleep 30
done
step=predict
bash code/run.sh synth_batch "$stage" predict
step=open
bash code/run.sh synth_batch "$stage" open
step=scoring
export SYN_WORKERS=4
bash code/run.sh synth_batch "$stage" rank_eval >"logs/${stage}_rank" 2>&1 & rank=$!
bash code/run.sh synth_batch "$stage" alarms >"logs/${stage}_alarms" 2>&1 & alarm=$!
a=0;r=0;wait "$alarm" || a=$?;wait "$rank" || r=$?
if ((a+r));then echo "FAILED $stage alarm=$a rank=$r";exit 1;fi
echo "DONE $stage $(date -u +%FT%TZ)"
