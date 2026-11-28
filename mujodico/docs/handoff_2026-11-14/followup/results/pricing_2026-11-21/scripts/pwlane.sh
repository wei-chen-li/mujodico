#!/bin/bash
# usage: pwlane.sh <cpus> <Task> <seeds> <label> [keys...]   priced plans -> runs/plans, rows -> runs/pw_all.jsonl
SP=$(dirname $(readlink -f $0)); C=$1; T=$2; S=$3; L=$4; shift 4
SHOW=0 SAVE_DIR=$SP/runs/plans $SP/pwrun.sh $C $T $S $L $SP/runs/pw_all.jsonl verbose=1 "$@" > $SP/runs/pwlog_${L}_${T}.txt 2>&1
echo "DONE $L $T" >> $SP/runs/pw_done.txt
